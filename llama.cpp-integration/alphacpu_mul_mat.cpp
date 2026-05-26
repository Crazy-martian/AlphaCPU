#include "alphacpu_kernels.hpp"
#include "ggml.h"
#include "ggml-cpu-impl.h"

#include <cstring>
#include <cstdlib>

#ifdef __AVX512F__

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
// Fast path: AlphaTensor 49-multiplication GEMM for mul_mat
//
// No B-packing. A and B blocks are extracted on-the-fly in row-major layout
// into thread-local workspaces, matching the standalone optimized code.
// F16 weights are converted to FP32 during extraction via AVX-512.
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

    const bool   src0_is_f16 = (src0->type == GGML_TYPE_F16);
    const size_t nb01        = src0->nb[1];  // weight row stride
    const size_t nb00        = src0->nb[0];  // element size
    const size_t nb11        = src1->nb[1];  // activation row stride
    const size_t nb_out      = dst->nb[1];   // output row stride

    // ========================================================================
    // Setup phase (thread 0 only)
    // ========================================================================
    if (ith == 0) {
        ggml_threadpool_chunk_set(params->threadpool, nth);
    }

    ggml_barrier(params->threadpool);

    // ========================================================================
    // Thread-local workspaces
    // ========================================================================
    static __thread float A_flat alignas(64)[LB * LB];
    static __thread float B_flat alignas(64)[LB * LB];
    static __thread float C_accum alignas(64)[LB * LB];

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

        // Hoist is_tail branch outside kk loop — removes inner-loop branch
        if (is_tail) {
            for (int kk = 0; kk < K_blocks; ++kk) {
                // Extract A block (tail: zero-pad)
                memset(A_flat, 0, LB * LB * sizeof(float));
                for (int r = 0; r < M_tail_rows; ++r) {
                    const float * src = (const float *)(
                            (const char *)src1->data +
                            ((int64_t)mi * LB + r) * nb11 +
                            (int64_t)kk * LB * sizeof(float));
                    memcpy(&A_flat[r * LB], src, LB * sizeof(float));
                }
                // Extract B block on-the-fly (row-major, F16→FP32)
                if (src0_is_f16) {
                    for (int r = 0; r < LB; ++r) {
                        const char * row_src = (const char *)src0->data +
                                ((int64_t)nj * LB + r) * nb01 +
                                (int64_t)kk * LB * nb00;
                        const uint16_t * f16_row = (const uint16_t *)row_src;
                        float * dst = &B_flat[r * LB];
                        for (int c = 0; c < LB; c += 16) {
                            __m256i f16 = _mm256_loadu_si256((const __m256i *)&f16_row[c]);
                            _mm512_storeu_ps(&dst[c], _mm512_cvtph_ps(f16));
                        }
                    }
                } else {
                    for (int r = 0; r < LB; ++r) {
                        const float * src = (const float *)(
                                (const char *)src0->data +
                                ((int64_t)nj * LB + r) * nb01 +
                                (int64_t)kk * LB * nb00);
                        memcpy(&B_flat[r * LB], src, LB * sizeof(float));
                    }
                }
                alphacpu_fast_large_block_multiply(A_flat, B_flat, C_accum);
            }
        } else {
            for (int kk = 0; kk < K_blocks; ++kk) {
                // Extract A block (full 128 rows)
                for (int r = 0; r < LB; ++r) {
                    const float * src = (const float *)(
                            (const char *)src1->data +
                            ((int64_t)mi * LB + r) * nb11 +
                            (int64_t)kk * LB * sizeof(float));
                    memcpy(&A_flat[r * LB], src, LB * sizeof(float));
                }
                // Extract B block on-the-fly (row-major, F16→FP32)
                if (src0_is_f16) {
                    for (int r = 0; r < LB; ++r) {
                        const char * row_src = (const char *)src0->data +
                                ((int64_t)nj * LB + r) * nb01 +
                                (int64_t)kk * LB * nb00;
                        const uint16_t * f16_row = (const uint16_t *)row_src;
                        float * dst = &B_flat[r * LB];
                        for (int c = 0; c < LB; c += 16) {
                            __m256i f16 = _mm256_loadu_si256((const __m256i *)&f16_row[c]);
                            _mm512_storeu_ps(&dst[c], _mm512_cvtph_ps(f16));
                        }
                    }
                } else {
                    for (int r = 0; r < LB; ++r) {
                        const float * src = (const float *)(
                                (const char *)src0->data +
                                ((int64_t)nj * LB + r) * nb01 +
                                (int64_t)kk * LB * nb00);
                        memcpy(&B_flat[r * LB], src, LB * sizeof(float));
                    }
                }
                alphacpu_fast_large_block_multiply(A_flat, B_flat, C_accum);
            }
        }

        // Scatter C_accum into output
        for (int r = 0; r < M_block_rows; ++r) {
            float * dst_ptr = (float *)((char *)dst->data +
                    ((int64_t)mi * LB + r) * nb_out +
                    (int64_t)nj * LB * sizeof(float));
            memcpy(dst_ptr, &C_accum[r * LB], LB * sizeof(float));
        }

        if (nth >= total_chunks)
            break;
        current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
    }
}

#endif // __AVX512F__
