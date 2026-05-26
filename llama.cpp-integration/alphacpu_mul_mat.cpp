#include "alphacpu_kernels.hpp"
#include "ggml.h"
#include "ggml-cpu-impl.h"

#include <cstring>
#include <cstdlib>
#include <unordered_map>

#ifdef __AVX512F__

// ============================================================================
// B_packed cache — keyed by src0->data pointer.
// Weights are immutable during inference, so the pointer uniquely and stably
// identifies each weight matrix. A single-entry cache covers token generation
// where the same weights are reused across consecutive forward passes.
// ============================================================================
// Multi-entry cache: key = src0->data pointer, value = packed B buffer.
// Populated lazily on first encounter of each weight tensor.
// Read-only after the first forward pass — no mutex needed.
static std::unordered_map<const void*, float*> g_B_packed;

// ============================================================================
// Shape check
// ============================================================================
extern "C" int alphacpu_can_handle(const struct ggml_tensor * src0, const struct ggml_tensor * src1) {
    if (src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32)
        return 0;
    if (src1->type != GGML_TYPE_F32)
        return 0;
    if (src0->ne[0] % 128 != 0 || src0->ne[1] % 128 != 0)
        return 0;
    if (src0->nb[0] != ggml_type_size(src0->type))
        return 0;
    if (src1->nb[0] != ggml_type_size(src1->type))
        return 0;
    return 1;
}

// ============================================================================
// Pack a single 128×128 weight block F16/F32 → FP32 transposed.
// B_dst[r][c] = weight[nj*LB + c][kk*LB + r]  (transpose)
// ============================================================================
static inline void pack_B_block(
        const char * weight_data, size_t nb01, size_t nb00,
        int nj, int kk, int LB, bool is_f16,
        float * B_dst)
{
    for (int wr = 0; wr < LB; ++wr) {
        const int64_t weight_row = (int64_t)nj * LB + wr;
        const char * row_data = weight_data +
                weight_row * nb01 + (int64_t)kk * LB * nb00;

        if (is_f16) {
            const uint16_t * f16_row = (const uint16_t *)row_data;
            float tmp[LB];
            for (int c = 0; c < LB; c += 16) {
                __m256i f16 = _mm256_loadu_si256((const __m256i *)&f16_row[c]);
                _mm512_storeu_ps(&tmp[c], _mm512_cvtph_ps(f16));
            }
            for (int wc = 0; wc < LB; ++wc) {
                B_dst[wc * LB + wr] = tmp[wc];
            }
        } else {
            const float * f32_row = (const float *)row_data;
            for (int wc = 0; wc < LB; ++wc) {
                B_dst[wc * LB + wr] = f32_row[wc];
            }
        }
    }
}

// ============================================================================
// Fast path: AlphaTensor 49-multiplication GEMM for mul_mat
// ============================================================================
extern "C" void alphacpu_mul_mat_fast_path(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst)
{
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    const int ith = params->ith;
    const int nth = params->nth;

    // src0 (weights):  ne[0]=K (reduction), ne[1]=N (output features)
    // src1 (activations): ne[0]=K (reduction), ne[1]=M (tokens)
    // dst:             ne[0]=N, ne[1]=M
    // Computation: dst[M][N] += activation[M][K] × weight[N][K]^T
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];

    static constexpr int LB = ALPHACPU_LARGE_BLOCK_ROWS;   // 128

    const int N_blocks = (int)(N / LB);
    const int K_blocks = (int)(K / LB);
    const int M_blocks_full = (int)(M / LB);
    const int M_tail_rows  = (int)(M % LB);
    const int M_blocks_total = M_blocks_full + (M_tail_rows > 0 ? 1 : 0);
    const int total_chunks = M_blocks_total * N_blocks;

    // ========================================================================
    // Setup phase (thread 0 only): ensure B_packed entries exist in cache
    // ========================================================================
    if (ith == 0) {
        const void * cache_key = src0->data;

        auto it = g_B_packed.find(cache_key);
        if (it == g_B_packed.end()) {
            // Cache miss — first time seeing this weight tensor
            const bool   src0_is_f16 = (src0->type == GGML_TYPE_F16);
            const size_t nb01        = src0->nb[1];
            const size_t nb00        = src0->nb[0];
            const size_t total_bytes = (size_t)K_blocks * N_blocks * LB * LB * sizeof(float);

            float * B_new = (float *)aligned_alloc(64, total_bytes);
            if (!B_new) {
                ggml_abort(__FILE__, __LINE__, "AlphaCPU: B_packed alloc failed");
            }

            for (int kk = 0; kk < K_blocks; ++kk) {
                for (int nj = 0; nj < N_blocks; ++nj) {
                    float * B_dst = B_new +
                            ((size_t)kk * N_blocks + nj) * LB * LB;
                    pack_B_block((const char *)src0->data, nb01, nb00,
                                 nj, kk, LB, src0_is_f16, B_dst);
                }
            }

            g_B_packed[cache_key] = B_new;
        }

        ggml_threadpool_chunk_set(params->threadpool, nth);
    }

    ggml_barrier(params->threadpool);

    // Barrier ensures thread 0's map insertions are visible to all threads.
    // Each thread independently looks up the cached pointer from the global map.
    auto bp_it = g_B_packed.find(src0->data);
    if (bp_it == g_B_packed.end()) {
        ggml_abort(__FILE__, __LINE__, "AlphaCPU: B_packed not found in cache after barrier");
    }
    const float * B_packed = bp_it->second;

    // ========================================================================
    // Thread-local workspaces
    // ========================================================================
    static __thread float A_packed alignas(64)[LB * LB];
    static __thread float C_accum  alignas(64)[LB * LB];

    const size_t nb1 = dst->nb[1];

    // ========================================================================
    // Compute phase (all threads): atomic chunk dispatch
    // ========================================================================
    int current_chunk = ith;

    while (current_chunk < total_chunks) {
        const int mi = current_chunk / N_blocks;
        const int nj = current_chunk % N_blocks;
        const bool is_tail = (mi == M_blocks_full && M_tail_rows > 0);
        const int M_block_rows = is_tail ? M_tail_rows : LB;

        memset(C_accum, 0, LB * LB * sizeof(float));

        for (int kk = 0; kk < K_blocks; ++kk) {
            // Pack A block from activations
            if (is_tail) {
                memset(A_packed, 0, LB * LB * sizeof(float));
                for (int r = 0; r < M_tail_rows; ++r) {
                    const float * src = (const float *)(
                            (const char *)src1->data +
                            ((int64_t)mi * LB + r) * src1->nb[1] +
                            (int64_t)kk * LB * sizeof(float));
                    memcpy(&A_packed[r * LB], src, LB * sizeof(float));
                }
            } else {
                for (int r = 0; r < LB; ++r) {
                    const float * src = (const float *)(
                            (const char *)src1->data +
                            ((int64_t)mi * LB + r) * src1->nb[1] +
                            (int64_t)kk * LB * sizeof(float));
                    memcpy(&A_packed[r * LB], src, LB * sizeof(float));
                }
            }

            const float * B_block = B_packed +
                    ((size_t)kk * N_blocks + nj) * LB * LB;

            // C_accum += A_packed × B_block  (= A_packed × W_block^T)
            alphacpu_fast_large_block_multiply(A_packed, B_block, C_accum);
        }

        // Scatter C_accum into output
        for (int r = 0; r < M_block_rows; ++r) {
            float * dst_ptr = (float *)((char *)dst->data +
                    ((int64_t)mi * LB + r) * nb1 +
                    (int64_t)nj * LB * sizeof(float));
            memcpy(dst_ptr, &C_accum[r * LB], LB * sizeof(float));
        }

        if (nth >= total_chunks)
            break;
        current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
    }

    // All threads must finish compute before thread 0 touches cache metadata
    ggml_barrier(params->threadpool);

    // B_packed buffers persist for process lifetime (lazily populated, never freed)
}

#endif // __AVX512F__
