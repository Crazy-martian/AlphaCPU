#pragma once
#include <vector>
#include <immintrin.h>
#include <cmath>
#include "micro_kernel.hpp"

// AVX512 configuration and block parameters
const int AVX512_FLOAT_WIDTH = 16;

#ifndef SMALL_BLOCK_ROWS
#define SMALL_BLOCK_ROWS 32
#endif
#ifndef SMALL_BLOCK_COLS
#define SMALL_BLOCK_COLS 32
#endif

const int LARGE_BLOCK_FACTOR = 4;
const int LARGE_BLOCK_ROWS = SMALL_BLOCK_ROWS * LARGE_BLOCK_FACTOR;
const int LARGE_BLOCK_COLS = SMALL_BLOCK_COLS * LARGE_BLOCK_FACTOR;

// Dispatch to the correct micro-kernel based on compile-time block size
#ifdef USE_BF16_GEMM
    #if SMALL_BLOCK_ROWS == 32
        #define GEMM_KERNEL gemm_32x32x32_avx512_bf16_8row
        #define GEMM_USE_BF16 1
    #elif SMALL_BLOCK_ROWS == 64
        // BF16 64² kernel not implemented yet, fall back to FP32
        #define GEMM_KERNEL gemm_64x64x64_avx512_4row
        #define GEMM_USE_BF16 0
    #else
        #define GEMM_KERNEL gemm_16x16x16_avx512
        #define GEMM_USE_BF16 0
    #endif
#else
    #if SMALL_BLOCK_ROWS == 16
        #define GEMM_KERNEL gemm_16x16x16_avx512
    #elif SMALL_BLOCK_ROWS == 32
        #define GEMM_KERNEL gemm_32x32x32_avx512_8row
    #elif SMALL_BLOCK_ROWS == 64
        #define GEMM_KERNEL gemm_64x64x64_avx512_4row
    #else
        #error "Unsupported SMALL_BLOCK_ROWS value. Must be 16, 32, or 64."
    #endif
    #define GEMM_USE_BF16 0
#endif

// AlphaTensor 4x4 block matrix fast multiplication coefficient tables
const float U[49][16] = {
    {0,0,0,0,0,0,0,0,0,-1,1,1,0,1,-1,-1},
    {0,0,0,0,0,0,0,0,1,-2,2,2,0,0,0,0},
    {0,0,0,0,0,-2,1,1,0,0,0,0,0,0,0,0},
    {1,-3,2,0,1,-3,2,0,1,-3,2,0,-1,3,-2,0},
    {0,0,0,0,-1,-3,1,0,0,0,0,0,0,1,-1,0},
    {-1,-2,0,0,-1,-2,0,0,0,0,0,0,0,0,0,0},
    {-1,0,-1,-1,0,0,0,0,0,0,0,0,0,0,0,0},
    {-1,1,-1,0,-1,3,-2,0,-1,1,-1,0,1,-3,2,0},
    {0,-2,1,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,-2,1,0,0,0,0,0,0,0,0,1},
    {0,-1,1,0,0,0,0,0,0,-1,1,0,0,0,0,0},
    {0,0,0,0,0,2,-1,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0,1,-1,-1},
    {0,0,0,0,0,0,0,0,0,2,-1,-1,0,2,-1,-1},
    {0,-1,1,-1,0,0,0,1,0,-1,1,-1,0,0,0,-1},
    {0,0,0,0,0,0,0,0,0,0,0,0,-1,2,-2,-2},
    {0,0,0,0,-1,-2,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,1,-3,2,0,0,0,0,0,-1,3,-2,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,1},
    {-1,-5,2,0,1,5,-2,0,0,-1,1,-1,0,-1,1,-1},
    {0,0,0,0,0,0,0,0,0,-1,1,0,0,1,-1,0},
    {1,-1,1,0,1,-1,1,0,1,-1,1,0,-1,1,-1,0},
    {-1,-3,1,0,-1,-1,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,-1,1,0,0,0,0,0},
    {0,1,-1,1,0,-1,1,-1,0,1,-1,1,0,1,-1,1},
    {0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,-1},
    {-1,1,-1,0,0,0,0,0,-1,1,-1,0,0,0,0,0},
    {0,0,0,0,0,-2,1,0,0,0,0,0,0,2,-1,0},
    {0,0,0,0,0,0,0,0,0,-2,1,1,-1,0,-1,-1},
    {0,1,-1,1,0,0,0,0,0,1,-1,1,0,0,0,0},
    {0,0,0,0,0,1,-1,0,0,0,0,0,0,-1,1,0},
    {1,3,-1,0,1,3,-1,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,1,-1,0,0,-1,1,1},
    {-1,-3,1,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1},
    {-1,-5,2,0,0,2,-1,0,0,-1,1,-1,0,0,0,-1},
    {-1,0,-1,-1,-1,-2,0,0,0,0,0,0,0,0,0,0},
    {1,5,-2,0,0,0,0,0,0,1,-1,1,0,0,0,0},
    {0,0,0,0,-1,-1,0,0,0,0,0,0,0,0,0,0},
    {0,-2,1,1,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,1,0,0,0,-1,0,0,0,1,0,0,0,1},
    {-1,-3,1,0,0,0,0,0,0,-1,1,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,2,-1,-1,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0},
    {0,2,-1,0,0,-2,1,0,0,0,0,1,0,0,0,1},
    {1,1,0,0,1,1,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,1,0,1,1,1,0,1,1},
    {0,-2,1,0,0,0,0,0,0,-2,1,0,0,0,0,0},
    {1,0,1,1,1,0,1,1,0,0,0,0,0,0,0,0}
};

const float V[49][16] = {
    {0,2,0,-2,0,-1,0,1,0,-1,0,1,0,-1,0,1},
    {0,-1,1,1,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,-1,1,0,0},
    {0,0,0,0,0,-2,2,1,0,-2,2,1,0,0,0,0},
    {-1,0,-3,-1,1,1,0,0,2,2,0,0,0,0,0,0},
    {1,0,0,0,-1,0,0,0,-2,0,0,0,1,0,0,0},
    {0,-1,0,0,0,1,0,0,0,2,0,0,0,0,0,0},
    {1,-2,1,1,0,-2,2,1,0,-2,2,1,0,0,0,0},
    {-2,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0},
    {0,2,-6,-2,0,-1,3,1,0,-1,3,1,1,1,0,0},
    {-2,2,0,-1,2,-2,0,1,4,-4,0,2,2,-2,0,1},
    {0,0,0,0,0,0,0,0,-1,-1,0,0,1,1,0,0},
    {0,0,-2,0,0,0,1,0,0,0,2,0,0,0,0,0},
    {0,0,-1,0,0,0,1,0,0,0,1,0,0,0,0,0},
    {-1,2,-1,-1,1,-2,1,1,2,-4,2,2,2,-2,0,1},
    {0,1,-2,-1,0,-1,2,1,0,-1,2,1,0,0,0,0},
    {1,-1,0,0,-1,1,0,0,-2,2,0,0,0,0,0,0},
    {1,-2,1,1,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,-1,2,1,0,-1,2,1,0,0,0,0},
    {0,0,-2,-1,0,1,0,0,0,2,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,1,0,-1,0,-1,0,1},
    {0,-2,2,1,0,-2,2,1,0,-2,2,1,0,0,0,0},
    {2,0,0,0,-1,0,0,0,-2,-1,0,0,0,1,0,0},
    {0,2,-2,-2,0,-1,1,1,0,-2,2,2,0,0,0,0},
    {-1,2,-1,-1,1,-2,1,1,2,-4,2,2,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,-1,0,1,0},
    {-1,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {1,-2,1,1,1,-2,1,1,1,-2,1,1,0,0,0,0},
    {0,0,-1,0,0,-1,2,1,0,-1,2,1,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,2,-2,0,1},
    {1,0,-1,0,-1,0,1,0,-2,0,2,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,-1,0,0,0,1,0,0},
    {0,2,-2,-2,0,-1,1,1,0,-1,2,1,0,-1,0,1},
    {-2,0,0,0,1,0,0,0,2,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,-1,0,0,0,1,0},
    {0,0,0,1,0,-1,1,0,0,-2,1,0,1,0,0,0},
    {0,1,0,0,0,-1,0,0,0,-2,0,0,1,0,0,0},
    {0,0,-2,0,0,0,1,0,0,0,1,0,1,0,0,0},
    {-2,-2,0,0,1,1,0,0,2,2,0,0,0,0,0,0},
    {0,1,0,0,0,-1,0,0,0,-2,0,0,0,1,0,0},
    {-1,2,-1,-1,1,-2,1,1,2,-4,2,2,1,-2,1,1},
    {-1,0,-3,0,1,0,1,0,2,0,1,0,1,0,0,0},
    {0,0,0,0,0,-1,1,1,0,-1,1,1,0,0,0,0},
    {0,2,-2,-2,0,-1,1,1,0,-1,1,1,0,-1,1,1},
    {0,2,-6,-3,0,0,2,1,0,1,2,1,0,1,0,0},
    {0,-2,0,0,0,1,0,0,0,1,0,0,0,1,0,0},
    {0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,-1,0,1,0,-1,0,1,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0}
};

const float W[16][49] = {
    {0,0,0,0,0,1,-1,0,-1,0,0,0,0,0,0,0,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,-1,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,-1,0,0,0,0,0,0,0,0,0,0,-1,0,0,0,0,-1,1,0,0,0,0,0,-1,0,0,0},
    {1,0,0,0,0,1,-1,0,0,0,-1,0,1,0,1,0,-1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,-1,1,0,0,1,1,0,-1,0,0,0,0,0},
    {-1,0,0,0,0,-2,0,0,0,-1,1,0,-1,0,0,0,2,0,0,0,0,0,-1,-1,0,0,0,0,0,1,0,0,-1,-1,0,-1,2,-3,-1,2,0,-2,0,0,1,-1,0,0,0},
    {0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,-1,0,0,0,0,0,0,0,0,-1,0,-1,0,0,1,0,0,0,0,0,0,0,0,0,0,0,1},
    {0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,1,0,1,0,0,1,0,1,0,0,0,0,0,0,0,0,0,1},
    {0,0,0,0,1,0,1,0,0,0,0,0,-1,0,0,0,1,0,0,1,0,0,0,0,0,1,0,0,0,0,-1,0,0,0,1,1,1,1,0,0,0,0,0,0,0,0,0,0,1},
    {0,0,2,0,-2,0,0,0,0,-1,0,0,1,0,1,0,-2,0,0,-3,1,0,1,1,1,0,0,0,0,1,1,1,1,1,0,-3,0,-3,1,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,-1,0,0,0,0,0,0,0,1,0,-1,0,0,0,0,-1,0,0,0,1,0,0,0,1,-1,0,0,0,1,1,0},
    {0,1,0,1,0,0,0,1,0,-1,0,0,0,0,0,0,0,1,-1,0,0,0,1,0,0,0,1,0,-1,0,0,0,0,1,0,-1,0,-1,1,0,0,0,0,0,1,1,1,0,0},
    {-1,0,0,0,0,0,0,0,0,0,0,0,-1,0,0,0,0,0,-1,0,0,0,0,0,0,0,0,0,-1,0,0,0,-1,0,0,0,0,0,0,0,0,0,-1,1,0,0,1,0,0},
    {1,2,0,1,0,0,0,1,0,-1,0,0,1,0,0,0,0,1,0,0,0,0,1,1,0,0,1,0,0,0,0,0,1,1,0,-1,0,-1,1,0,0,0,2,0,1,1,0,0,0},
    {0,0,0,0,-1,0,0,1,0,0,0,1,0,1,0,0,0,0,1,-1,0,1,-1,0,0,0,1,1,1,0,0,-1,0,-1,0,-1,0,-1,0,0,0,0,1,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,1,0,1,0,0,0,0,0,1,0,1,1,1,0,1,1,0,0,0,1,0,0,0,0,1,0,1,0,1,0,1,1,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,-1,1,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,1,0,1,0,0,1,-2,0,2,0,1,0,1,1,1,1,1,0,0,1,0,-2,0,0,1,1,1,0,1,0,1,1,0,0,0,-2,0,0,0,0,0,0}
};

// AVX-512 linear combination with stride awareness
inline void avx512_linear_combination_stride(const float* blocks[], const float* coeffs,
                                             float* result, int rows, int cols, int block_stride) {
    const int total_size = rows * cols;
    const int simd_end_total = (total_size / AVX512_FLOAT_WIDTH) * AVX512_FLOAT_WIDTH;

    __m512 zero_vec = _mm512_setzero_ps();
    for (int i = 0; i < simd_end_total; i += AVX512_FLOAT_WIDTH) {
        _mm512_storeu_ps(&result[i], zero_vec);
    }
    for (int i = simd_end_total; i < total_size; ++i) {
        result[i] = 0.0f;
    }

    for (int k = 0; k < 16; ++k) {
        float coeff = coeffs[k];
        if (std::abs(coeff) < 1e-7f) continue;

        __m512 coeff_vec = _mm512_set1_ps(coeff);
        const float* block_data = blocks[k];

        if (k + 1 < 16) {
            _mm_prefetch(reinterpret_cast<const char*>(blocks[k + 1]), _MM_HINT_T0);
        }

        for (int r = 0; r < rows; ++r) {
            float* res_row = result + r * cols;
            const float* blk_row = block_data + r * block_stride;

            int c = 0;
            for (; c + AVX512_FLOAT_WIDTH <= cols; c += AVX512_FLOAT_WIDTH) {
                __m512 b_vec = _mm512_loadu_ps(&blk_row[c]);
                __m512 r_vec = _mm512_loadu_ps(&res_row[c]);
                r_vec = _mm512_fmadd_ps(coeff_vec, b_vec, r_vec);
                _mm512_storeu_ps(&res_row[c], r_vec);
            }
            for (; c < cols; ++c) {
                res_row[c] += coeff * blk_row[c];
            }
        }
    }
}

// Compact AVX-512 linear combination (no stride)
inline void avx512_linear_combination(const float* blocks[], const float* coeffs,
                                     float* result, int num_blocks, int block_size) {
    const size_t simd_blocks = block_size / AVX512_FLOAT_WIDTH;
    const size_t simd_end = simd_blocks * AVX512_FLOAT_WIDTH;

    __m512 zero_vec = _mm512_setzero_ps();
    for (size_t i = 0; i < simd_end; i += AVX512_FLOAT_WIDTH) {
        _mm512_storeu_ps(&result[i], zero_vec);
    }
    for (size_t i = simd_end; i < static_cast<size_t>(block_size); ++i) {
        result[i] = 0.0f;
    }

    for (int block_idx = 0; block_idx < num_blocks; ++block_idx) {
        float coeff = coeffs[block_idx];
        if (std::abs(coeff) < 1e-7f) continue;

        __m512 coeff_vec = _mm512_set1_ps(coeff);
        const float* block_data = blocks[block_idx];

        if (block_idx + 1 < num_blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(blocks[block_idx + 1]), _MM_HINT_T0);
        }

        size_t i = 0;
        for (; i + 2 * AVX512_FLOAT_WIDTH <= simd_end; i += 2 * AVX512_FLOAT_WIDTH) {
            __m512 block_vec1 = _mm512_loadu_ps(&block_data[i]);
            __m512 result_vec1 = _mm512_loadu_ps(&result[i]);
            result_vec1 = _mm512_fmadd_ps(coeff_vec, block_vec1, result_vec1);
            _mm512_storeu_ps(&result[i], result_vec1);

            __m512 block_vec2 = _mm512_loadu_ps(&block_data[i + AVX512_FLOAT_WIDTH]);
            __m512 result_vec2 = _mm512_loadu_ps(&result[i + AVX512_FLOAT_WIDTH]);
            result_vec2 = _mm512_fmadd_ps(coeff_vec, block_vec2, result_vec2);
            _mm512_storeu_ps(&result[i + AVX512_FLOAT_WIDTH], result_vec2);
        }
        for (; i < simd_end; i += AVX512_FLOAT_WIDTH) {
            __m512 block_vec = _mm512_loadu_ps(&block_data[i]);
            __m512 result_vec = _mm512_loadu_ps(&result[i]);
            result_vec = _mm512_fmadd_ps(coeff_vec, block_vec, result_vec);
            _mm512_storeu_ps(&result[i], result_vec);
        }
        for (; i < static_cast<size_t>(block_size); ++i) {
            result[i] += coeff * block_data[i];
        }
    }
}

// Core algorithm: AlphaTensor 49-multiplication decomposition for 128x128 blocks.
// U/V→GEMM→W are fused: each M_k is computed, then immediately scattered into C
// via the W coefficients — eliminating the 200KB intermediate M array.
inline void fast_large_block_multiply(const float* A, const float* B, float* C) {
    std::vector<const float*> A_blocks(16);
    std::vector<const float*> B_blocks(16);

    for (int br = 0; br < 4; ++br) {
        for (int bc = 0; bc < 4; ++bc) {
            int idx = br * 4 + bc;
            int offset = br * SMALL_BLOCK_ROWS * LARGE_BLOCK_COLS + bc * SMALL_BLOCK_COLS;
            A_blocks[idx] = A + offset;
        }
    }

    for (int br = 0; br < 4; ++br) {
        for (int bc = 0; bc < 4; ++bc) {
            int idx = br * 4 + bc;
            int offset = br * SMALL_BLOCK_COLS * LARGE_BLOCK_ROWS + bc * SMALL_BLOCK_ROWS;
            B_blocks[idx] = B + offset;
        }
    }

    alignas(64) thread_local float A_ws  [SMALL_BLOCK_ROWS * SMALL_BLOCK_COLS];
    alignas(64) thread_local float B_ws  [SMALL_BLOCK_COLS * SMALL_BLOCK_ROWS];
    alignas(64) thread_local float M_ws  [SMALL_BLOCK_ROWS * SMALL_BLOCK_ROWS];
#if GEMM_USE_BF16
    // BF16 packed buffers: half the size of FP32 originals
    alignas(64) thread_local uint32_t A_bf16[SMALL_BLOCK_ROWS * SMALL_BLOCK_COLS / 2];
    alignas(64) thread_local uint32_t B_bf16[SMALL_BLOCK_COLS * SMALL_BLOCK_ROWS / 2];
#endif
    constexpr int SB = SMALL_BLOCK_ROWS;

    for (int k = 0; k < 49; ++k) {
        // U, V linear combinations → derived 32×32 matrices (FP32)
        avx512_linear_combination_stride(A_blocks.data(), U[k], A_ws,
                                         SB, SB, LARGE_BLOCK_COLS);
        avx512_linear_combination_stride(B_blocks.data(), V[k], B_ws,
                                         SB, SB, LARGE_BLOCK_ROWS);

#if GEMM_USE_BF16
        // Convert FP32 → paired BF16 (contiguous, fast)
        pack_A_fp32_to_bf16(A_ws, A_bf16, SB, SB, SB);
        pack_B_fp32_to_bf16(B_ws, B_bf16, SB, SB, SB);
        // BF16 GEMM (A_bf16 and B_bf16 are void*, no lda/ldb needed)
        gemm_32x32x32_avx512_bf16_8row(A_bf16, B_bf16, M_ws, SB, false);
#else
        // Base GEMM: M_k = A'_k × B'_k
        GEMM_KERNEL(A_ws, SB, B_ws, SB, M_ws, SB, false);
#endif

        // Fused W-scatter: for each output sub-block i with W[i][k] != 0,
        // C_subblock_i += W[i][k] * M_k  (pointwise broadcast-FMA)
        for (int i = 0; i < 16; ++i) {
            float coeff = W[i][k];
            if (std::abs(coeff) < 1e-7f) continue;

            int dest_row = (i >> 2) * SB;
            int dest_col = (i & 3) * SB;
            float* C_dest = C + dest_row * LARGE_BLOCK_ROWS + dest_col;

            __m512 coeff_vec = _mm512_set1_ps(coeff);
            for (int r = 0; r < SB; ++r) {
                const float* src = M_ws + r * SB;
                float* dst = C_dest + r * LARGE_BLOCK_ROWS;
                for (int c = 0; c < SB; c += AVX512_FLOAT_WIDTH) {
                    __m512 sv = _mm512_loadu_ps(&src[c]);
                    __m512 dv = _mm512_loadu_ps(&dst[c]);
                    _mm512_storeu_ps(&dst[c], _mm512_fmadd_ps(coeff_vec, sv, dv));
                }
            }
        }
    }
}
