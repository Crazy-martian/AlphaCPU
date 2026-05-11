#pragma once
#include <immintrin.h>
#include <cstddef>

// ============================================================================
// 16x16x16 AVX-512 micro-kernel
// ============================================================================
inline void gemm_16x16x16_avx512(
    const float* __restrict A, int lda,
    const float* __restrict B, int ldb,
    float* __restrict C, int ldc,
    bool accumulate = false)
{
    for (int i0 = 0; i0 < 16; i0 += 4) {
        __m512 c0, c1, c2, c3;

        if (accumulate) {
            c0 = _mm512_loadu_ps(&C[(i0 + 0) * ldc + 0]);
            c1 = _mm512_loadu_ps(&C[(i0 + 1) * ldc + 0]);
            c2 = _mm512_loadu_ps(&C[(i0 + 2) * ldc + 0]);
            c3 = _mm512_loadu_ps(&C[(i0 + 3) * ldc + 0]);
        } else {
            c0 = _mm512_setzero_ps();
            c1 = _mm512_setzero_ps();
            c2 = _mm512_setzero_ps();
            c3 = _mm512_setzero_ps();
        }

        for (int k = 0; k < 16; ++k) {
            __m512 b = _mm512_loadu_ps(&B[k * ldb + 0]);

            __m512 a0 = _mm512_set1_ps(A[(i0 + 0) * lda + k]);
            c0 = _mm512_fmadd_ps(a0, b, c0);

            __m512 a1 = _mm512_set1_ps(A[(i0 + 1) * lda + k]);
            c1 = _mm512_fmadd_ps(a1, b, c1);

            __m512 a2 = _mm512_set1_ps(A[(i0 + 2) * lda + k]);
            c2 = _mm512_fmadd_ps(a2, b, c2);

            __m512 a3 = _mm512_set1_ps(A[(i0 + 3) * lda + k]);
            c3 = _mm512_fmadd_ps(a3, b, c3);
        }

        _mm512_storeu_ps(&C[(i0 + 0) * ldc + 0], c0);
        _mm512_storeu_ps(&C[(i0 + 1) * ldc + 0], c1);
        _mm512_storeu_ps(&C[(i0 + 2) * ldc + 0], c2);
        _mm512_storeu_ps(&C[(i0 + 3) * ldc + 0], c3);
    }
}

// ============================================================================
// 32x32x32 AVX-512 micro-kernel (4 rows, 8 accumulators)
// ============================================================================
inline void gemm_32x32x32_avx512(
    const float* __restrict A, int lda,
    const float* __restrict B, int ldb,
    float* __restrict C, int ldc,
    bool accumulate = false)
{
    for (int i0 = 0; i0 < 32; i0 += 4) {
        __m512 c00, c01, c10, c11, c20, c21, c30, c31;

        if (accumulate) {
            c00 = _mm512_loadu_ps(&C[(i0 + 0) * ldc + 0]);
            c01 = _mm512_loadu_ps(&C[(i0 + 0) * ldc + 16]);
            c10 = _mm512_loadu_ps(&C[(i0 + 1) * ldc + 0]);
            c11 = _mm512_loadu_ps(&C[(i0 + 1) * ldc + 16]);
            c20 = _mm512_loadu_ps(&C[(i0 + 2) * ldc + 0]);
            c21 = _mm512_loadu_ps(&C[(i0 + 2) * ldc + 16]);
            c30 = _mm512_loadu_ps(&C[(i0 + 3) * ldc + 0]);
            c31 = _mm512_loadu_ps(&C[(i0 + 3) * ldc + 16]);
        } else {
            c00 = _mm512_setzero_ps();
            c01 = _mm512_setzero_ps();
            c10 = _mm512_setzero_ps();
            c11 = _mm512_setzero_ps();
            c20 = _mm512_setzero_ps();
            c21 = _mm512_setzero_ps();
            c30 = _mm512_setzero_ps();
            c31 = _mm512_setzero_ps();
        }

        for (int k = 0; k < 32; ++k) {
            __m512 b0 = _mm512_loadu_ps(&B[k * ldb + 0]);
            __m512 b1 = _mm512_loadu_ps(&B[k * ldb + 16]);

            __m512 a0 = _mm512_set1_ps(A[(i0 + 0) * lda + k]);
            c00 = _mm512_fmadd_ps(a0, b0, c00);
            c01 = _mm512_fmadd_ps(a0, b1, c01);

            __m512 a1 = _mm512_set1_ps(A[(i0 + 1) * lda + k]);
            c10 = _mm512_fmadd_ps(a1, b0, c10);
            c11 = _mm512_fmadd_ps(a1, b1, c11);

            __m512 a2 = _mm512_set1_ps(A[(i0 + 2) * lda + k]);
            c20 = _mm512_fmadd_ps(a2, b0, c20);
            c21 = _mm512_fmadd_ps(a2, b1, c21);

            __m512 a3 = _mm512_set1_ps(A[(i0 + 3) * lda + k]);
            c30 = _mm512_fmadd_ps(a3, b0, c30);
            c31 = _mm512_fmadd_ps(a3, b1, c31);
        }

        _mm512_storeu_ps(&C[(i0 + 0) * ldc + 0], c00);
        _mm512_storeu_ps(&C[(i0 + 0) * ldc + 16], c01);
        _mm512_storeu_ps(&C[(i0 + 1) * ldc + 0], c10);
        _mm512_storeu_ps(&C[(i0 + 1) * ldc + 16], c11);
        _mm512_storeu_ps(&C[(i0 + 2) * ldc + 0], c20);
        _mm512_storeu_ps(&C[(i0 + 2) * ldc + 16], c21);
        _mm512_storeu_ps(&C[(i0 + 3) * ldc + 0], c30);
        _mm512_storeu_ps(&C[(i0 + 3) * ldc + 16], c31);
    }
}

// ============================================================================
// 32x32x32 AVX-512 micro-kernel (8 rows, 16 accumulators)
// Doubles FMA chains from 8 to 16 to hide latency and reduce loop overhead.
// ============================================================================
inline void gemm_32x32x32_avx512_8row(
    const float* __restrict A, int lda,
    const float* __restrict B, int ldb,
    float* __restrict C, int ldc,
    bool accumulate = false)
{
    for (int i0 = 0; i0 < 32; i0 += 8) {
        __m512 c00, c01, c10, c11, c20, c21, c30, c31;
        __m512 c40, c41, c50, c51, c60, c61, c70, c71;

        if (accumulate) {
            c00 = _mm512_loadu_ps(&C[(i0 + 0) * ldc + 0]);
            c01 = _mm512_loadu_ps(&C[(i0 + 0) * ldc + 16]);
            c10 = _mm512_loadu_ps(&C[(i0 + 1) * ldc + 0]);
            c11 = _mm512_loadu_ps(&C[(i0 + 1) * ldc + 16]);
            c20 = _mm512_loadu_ps(&C[(i0 + 2) * ldc + 0]);
            c21 = _mm512_loadu_ps(&C[(i0 + 2) * ldc + 16]);
            c30 = _mm512_loadu_ps(&C[(i0 + 3) * ldc + 0]);
            c31 = _mm512_loadu_ps(&C[(i0 + 3) * ldc + 16]);
            c40 = _mm512_loadu_ps(&C[(i0 + 4) * ldc + 0]);
            c41 = _mm512_loadu_ps(&C[(i0 + 4) * ldc + 16]);
            c50 = _mm512_loadu_ps(&C[(i0 + 5) * ldc + 0]);
            c51 = _mm512_loadu_ps(&C[(i0 + 5) * ldc + 16]);
            c60 = _mm512_loadu_ps(&C[(i0 + 6) * ldc + 0]);
            c61 = _mm512_loadu_ps(&C[(i0 + 6) * ldc + 16]);
            c70 = _mm512_loadu_ps(&C[(i0 + 7) * ldc + 0]);
            c71 = _mm512_loadu_ps(&C[(i0 + 7) * ldc + 16]);
        } else {
            c00 = _mm512_setzero_ps(); c01 = _mm512_setzero_ps();
            c10 = _mm512_setzero_ps(); c11 = _mm512_setzero_ps();
            c20 = _mm512_setzero_ps(); c21 = _mm512_setzero_ps();
            c30 = _mm512_setzero_ps(); c31 = _mm512_setzero_ps();
            c40 = _mm512_setzero_ps(); c41 = _mm512_setzero_ps();
            c50 = _mm512_setzero_ps(); c51 = _mm512_setzero_ps();
            c60 = _mm512_setzero_ps(); c61 = _mm512_setzero_ps();
            c70 = _mm512_setzero_ps(); c71 = _mm512_setzero_ps();
        }

        for (int k = 0; k < 32; ++k) {
            __m512 b0 = _mm512_loadu_ps(&B[k * ldb + 0]);
            __m512 b1 = _mm512_loadu_ps(&B[k * ldb + 16]);

            __m512 a0 = _mm512_set1_ps(A[(i0 + 0) * lda + k]);
            c00 = _mm512_fmadd_ps(a0, b0, c00);
            c01 = _mm512_fmadd_ps(a0, b1, c01);

            __m512 a1 = _mm512_set1_ps(A[(i0 + 1) * lda + k]);
            c10 = _mm512_fmadd_ps(a1, b0, c10);
            c11 = _mm512_fmadd_ps(a1, b1, c11);

            __m512 a2 = _mm512_set1_ps(A[(i0 + 2) * lda + k]);
            c20 = _mm512_fmadd_ps(a2, b0, c20);
            c21 = _mm512_fmadd_ps(a2, b1, c21);

            __m512 a3 = _mm512_set1_ps(A[(i0 + 3) * lda + k]);
            c30 = _mm512_fmadd_ps(a3, b0, c30);
            c31 = _mm512_fmadd_ps(a3, b1, c31);

            __m512 a4 = _mm512_set1_ps(A[(i0 + 4) * lda + k]);
            c40 = _mm512_fmadd_ps(a4, b0, c40);
            c41 = _mm512_fmadd_ps(a4, b1, c41);

            __m512 a5 = _mm512_set1_ps(A[(i0 + 5) * lda + k]);
            c50 = _mm512_fmadd_ps(a5, b0, c50);
            c51 = _mm512_fmadd_ps(a5, b1, c51);

            __m512 a6 = _mm512_set1_ps(A[(i0 + 6) * lda + k]);
            c60 = _mm512_fmadd_ps(a6, b0, c60);
            c61 = _mm512_fmadd_ps(a6, b1, c61);

            __m512 a7 = _mm512_set1_ps(A[(i0 + 7) * lda + k]);
            c70 = _mm512_fmadd_ps(a7, b0, c70);
            c71 = _mm512_fmadd_ps(a7, b1, c71);
        }

        _mm512_storeu_ps(&C[(i0 + 0) * ldc + 0], c00);
        _mm512_storeu_ps(&C[(i0 + 0) * ldc + 16], c01);
        _mm512_storeu_ps(&C[(i0 + 1) * ldc + 0], c10);
        _mm512_storeu_ps(&C[(i0 + 1) * ldc + 16], c11);
        _mm512_storeu_ps(&C[(i0 + 2) * ldc + 0], c20);
        _mm512_storeu_ps(&C[(i0 + 2) * ldc + 16], c21);
        _mm512_storeu_ps(&C[(i0 + 3) * ldc + 0], c30);
        _mm512_storeu_ps(&C[(i0 + 3) * ldc + 16], c31);
        _mm512_storeu_ps(&C[(i0 + 4) * ldc + 0], c40);
        _mm512_storeu_ps(&C[(i0 + 4) * ldc + 16], c41);
        _mm512_storeu_ps(&C[(i0 + 5) * ldc + 0], c50);
        _mm512_storeu_ps(&C[(i0 + 5) * ldc + 16], c51);
        _mm512_storeu_ps(&C[(i0 + 6) * ldc + 0], c60);
        _mm512_storeu_ps(&C[(i0 + 6) * ldc + 16], c61);
        _mm512_storeu_ps(&C[(i0 + 7) * ldc + 0], c70);
        _mm512_storeu_ps(&C[(i0 + 7) * ldc + 16], c71);
    }
}

// ============================================================================
// 64x64x64 AVX-512 micro-kernel (2 rows, 8 accumulators)
// ============================================================================
inline void gemm_64x64x64_avx512(
    const float* __restrict A, int lda,
    const float* __restrict B, int ldb,
    float* __restrict C, int ldc,
    bool accumulate = false)
{
    for (int i0 = 0; i0 < 64; i0 += 2) {
        __m512 c00, c01, c02, c03, c10, c11, c12, c13;

        if (accumulate) {
            c00 = _mm512_loadu_ps(&C[(i0 + 0) * ldc + 0]);
            c01 = _mm512_loadu_ps(&C[(i0 + 0) * ldc + 16]);
            c02 = _mm512_loadu_ps(&C[(i0 + 0) * ldc + 32]);
            c03 = _mm512_loadu_ps(&C[(i0 + 0) * ldc + 48]);
            c10 = _mm512_loadu_ps(&C[(i0 + 1) * ldc + 0]);
            c11 = _mm512_loadu_ps(&C[(i0 + 1) * ldc + 16]);
            c12 = _mm512_loadu_ps(&C[(i0 + 1) * ldc + 32]);
            c13 = _mm512_loadu_ps(&C[(i0 + 1) * ldc + 48]);
        } else {
            c00 = _mm512_setzero_ps();
            c01 = _mm512_setzero_ps();
            c02 = _mm512_setzero_ps();
            c03 = _mm512_setzero_ps();
            c10 = _mm512_setzero_ps();
            c11 = _mm512_setzero_ps();
            c12 = _mm512_setzero_ps();
            c13 = _mm512_setzero_ps();
        }

        for (int k = 0; k < 64; ++k) {
            __m512 b0 = _mm512_loadu_ps(&B[k * ldb + 0]);
            __m512 b1 = _mm512_loadu_ps(&B[k * ldb + 16]);
            __m512 b2 = _mm512_loadu_ps(&B[k * ldb + 32]);
            __m512 b3 = _mm512_loadu_ps(&B[k * ldb + 48]);

            __m512 a0 = _mm512_set1_ps(A[(i0 + 0) * lda + k]);
            c00 = _mm512_fmadd_ps(a0, b0, c00);
            c01 = _mm512_fmadd_ps(a0, b1, c01);
            c02 = _mm512_fmadd_ps(a0, b2, c02);
            c03 = _mm512_fmadd_ps(a0, b3, c03);

            __m512 a1 = _mm512_set1_ps(A[(i0 + 1) * lda + k]);
            c10 = _mm512_fmadd_ps(a1, b0, c10);
            c11 = _mm512_fmadd_ps(a1, b1, c11);
            c12 = _mm512_fmadd_ps(a1, b2, c12);
            c13 = _mm512_fmadd_ps(a1, b3, c13);
        }

        _mm512_storeu_ps(&C[(i0 + 0) * ldc + 0], c00);
        _mm512_storeu_ps(&C[(i0 + 0) * ldc + 16], c01);
        _mm512_storeu_ps(&C[(i0 + 0) * ldc + 32], c02);
        _mm512_storeu_ps(&C[(i0 + 0) * ldc + 48], c03);
        _mm512_storeu_ps(&C[(i0 + 1) * ldc + 0], c10);
        _mm512_storeu_ps(&C[(i0 + 1) * ldc + 16], c11);
        _mm512_storeu_ps(&C[(i0 + 1) * ldc + 32], c12);
        _mm512_storeu_ps(&C[(i0 + 1) * ldc + 48], c13);
    }
}

// ============================================================================
// 64x64x64 AVX-512 micro-kernel (4 rows, 16 accumulators)
// ============================================================================
inline void gemm_64x64x64_avx512_4row(
    const float* __restrict A, int lda,
    const float* __restrict B, int ldb,
    float* __restrict C, int ldc,
    bool accumulate = false)
{
    for (int i0 = 0; i0 < 64; i0 += 4) {
        __m512 c00, c01, c02, c03, c10, c11, c12, c13;
        __m512 c20, c21, c22, c23, c30, c31, c32, c33;

        if (accumulate) {
            c00 = _mm512_loadu_ps(&C[(i0 + 0) * ldc + 0]);
            c01 = _mm512_loadu_ps(&C[(i0 + 0) * ldc + 16]);
            c02 = _mm512_loadu_ps(&C[(i0 + 0) * ldc + 32]);
            c03 = _mm512_loadu_ps(&C[(i0 + 0) * ldc + 48]);
            c10 = _mm512_loadu_ps(&C[(i0 + 1) * ldc + 0]);
            c11 = _mm512_loadu_ps(&C[(i0 + 1) * ldc + 16]);
            c12 = _mm512_loadu_ps(&C[(i0 + 1) * ldc + 32]);
            c13 = _mm512_loadu_ps(&C[(i0 + 1) * ldc + 48]);
            c20 = _mm512_loadu_ps(&C[(i0 + 2) * ldc + 0]);
            c21 = _mm512_loadu_ps(&C[(i0 + 2) * ldc + 16]);
            c22 = _mm512_loadu_ps(&C[(i0 + 2) * ldc + 32]);
            c23 = _mm512_loadu_ps(&C[(i0 + 2) * ldc + 48]);
            c30 = _mm512_loadu_ps(&C[(i0 + 3) * ldc + 0]);
            c31 = _mm512_loadu_ps(&C[(i0 + 3) * ldc + 16]);
            c32 = _mm512_loadu_ps(&C[(i0 + 3) * ldc + 32]);
            c33 = _mm512_loadu_ps(&C[(i0 + 3) * ldc + 48]);
        } else {
            c00 = _mm512_setzero_ps(); c01 = _mm512_setzero_ps();
            c02 = _mm512_setzero_ps(); c03 = _mm512_setzero_ps();
            c10 = _mm512_setzero_ps(); c11 = _mm512_setzero_ps();
            c12 = _mm512_setzero_ps(); c13 = _mm512_setzero_ps();
            c20 = _mm512_setzero_ps(); c21 = _mm512_setzero_ps();
            c22 = _mm512_setzero_ps(); c23 = _mm512_setzero_ps();
            c30 = _mm512_setzero_ps(); c31 = _mm512_setzero_ps();
            c32 = _mm512_setzero_ps(); c33 = _mm512_setzero_ps();
        }

        for (int k = 0; k < 64; ++k) {
            __m512 b0 = _mm512_loadu_ps(&B[k * ldb + 0]);
            __m512 b1 = _mm512_loadu_ps(&B[k * ldb + 16]);
            __m512 b2 = _mm512_loadu_ps(&B[k * ldb + 32]);
            __m512 b3 = _mm512_loadu_ps(&B[k * ldb + 48]);

            __m512 a0 = _mm512_set1_ps(A[(i0 + 0) * lda + k]);
            c00 = _mm512_fmadd_ps(a0, b0, c00);
            c01 = _mm512_fmadd_ps(a0, b1, c01);
            c02 = _mm512_fmadd_ps(a0, b2, c02);
            c03 = _mm512_fmadd_ps(a0, b3, c03);

            __m512 a1 = _mm512_set1_ps(A[(i0 + 1) * lda + k]);
            c10 = _mm512_fmadd_ps(a1, b0, c10);
            c11 = _mm512_fmadd_ps(a1, b1, c11);
            c12 = _mm512_fmadd_ps(a1, b2, c12);
            c13 = _mm512_fmadd_ps(a1, b3, c13);

            __m512 a2 = _mm512_set1_ps(A[(i0 + 2) * lda + k]);
            c20 = _mm512_fmadd_ps(a2, b0, c20);
            c21 = _mm512_fmadd_ps(a2, b1, c21);
            c22 = _mm512_fmadd_ps(a2, b2, c22);
            c23 = _mm512_fmadd_ps(a2, b3, c23);

            __m512 a3 = _mm512_set1_ps(A[(i0 + 3) * lda + k]);
            c30 = _mm512_fmadd_ps(a3, b0, c30);
            c31 = _mm512_fmadd_ps(a3, b1, c31);
            c32 = _mm512_fmadd_ps(a3, b2, c32);
            c33 = _mm512_fmadd_ps(a3, b3, c33);
        }

        _mm512_storeu_ps(&C[(i0 + 0) * ldc + 0], c00);
        _mm512_storeu_ps(&C[(i0 + 0) * ldc + 16], c01);
        _mm512_storeu_ps(&C[(i0 + 0) * ldc + 32], c02);
        _mm512_storeu_ps(&C[(i0 + 0) * ldc + 48], c03);
        _mm512_storeu_ps(&C[(i0 + 1) * ldc + 0], c10);
        _mm512_storeu_ps(&C[(i0 + 1) * ldc + 16], c11);
        _mm512_storeu_ps(&C[(i0 + 1) * ldc + 32], c12);
        _mm512_storeu_ps(&C[(i0 + 1) * ldc + 48], c13);
        _mm512_storeu_ps(&C[(i0 + 2) * ldc + 0], c20);
        _mm512_storeu_ps(&C[(i0 + 2) * ldc + 16], c21);
        _mm512_storeu_ps(&C[(i0 + 2) * ldc + 32], c22);
        _mm512_storeu_ps(&C[(i0 + 2) * ldc + 48], c23);
        _mm512_storeu_ps(&C[(i0 + 3) * ldc + 0], c30);
        _mm512_storeu_ps(&C[(i0 + 3) * ldc + 16], c31);
        _mm512_storeu_ps(&C[(i0 + 3) * ldc + 32], c32);
        _mm512_storeu_ps(&C[(i0 + 3) * ldc + 48], c33);
    }
}

// ============================================================================
// BF16 packing helpers
// ============================================================================
#ifdef __AVX512BF16__

// FP32 to BF16 truncation (upper 16 bits, no rounding — ~0.5 ULP error)
static inline uint16_t fp32_to_bf16_trunc(float f) {
    uint32_t bits;
    __builtin_memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

// Pack A: pair consecutive elements in each row → {A[r][c], A[r][c+1]}
// Input:  rows × cols FP32, row-major, stride lda
// Output: rows × (cols/2) BF16 pairs
static inline void pack_A_fp32_to_bf16(const float* src, void* dst_void,
                                        int rows, int cols, int lda) {
    uint32_t* dst = static_cast<uint32_t*>(dst_void);
    for (int r = 0; r < rows; ++r) {
        const float* row = src + r * lda;
        uint32_t* drow = dst + r * (cols / 2);
        for (int c = 0; c < cols; c += 2) {
            uint16_t lo = fp32_to_bf16_trunc(row[c]);
            uint16_t hi = fp32_to_bf16_trunc(row[c + 1]);
            drow[c / 2] = (static_cast<uint32_t>(hi) << 16) | lo;
        }
    }
}

// Pack B: pair elements from consecutive rows at same column → {B[k][c], B[k+1][c]}
// Input:  K × N FP32, row-major, stride ldb
// Output: (K/2) × N BF16 pairs
static inline void pack_B_fp32_to_bf16(const float* src, void* dst_void,
                                        int K, int N, int ldb) {
    uint32_t* dst = static_cast<uint32_t*>(dst_void);
    for (int k2 = 0; k2 < K / 2; ++k2) {
        const float* row0 = src + (2 * k2) * ldb;
        const float* row1 = src + (2 * k2 + 1) * ldb;
        uint32_t* drow = dst + k2 * N;
        for (int n = 0; n < N; ++n) {
            uint16_t lo = fp32_to_bf16_trunc(row0[n]);
            uint16_t hi = fp32_to_bf16_trunc(row1[n]);
            drow[n] = (static_cast<uint32_t>(hi) << 16) | lo;
        }
    }
}

// ============================================================================
// 32x32x32 AVX-512 BF16 micro-kernel (8 rows, 16 accumulators)
// Uses _mm512_dpbf16_ps: 2 BF16 multiply-adds per lane per instruction.
// Memory traffic halved vs FP32.
// ============================================================================
inline void gemm_32x32x32_avx512_bf16_8row(
    const void* __restrict A_bf16,   // 32 × 16 BF16 pairs
    const void* __restrict B_bf16,   // 16 × 32 BF16 pairs
    float* __restrict C, int ldc,
    bool accumulate = false)
{
    const uint32_t* A = static_cast<const uint32_t*>(A_bf16);
    const uint32_t* B = static_cast<const uint32_t*>(B_bf16);

    for (int i0 = 0; i0 < 32; i0 += 8) {
        __m512 c00, c01, c10, c11, c20, c21, c30, c31;
        __m512 c40, c41, c50, c51, c60, c61, c70, c71;

        if (accumulate) {
            c00 = _mm512_loadu_ps(&C[(i0 + 0) * ldc + 0]);
            c01 = _mm512_loadu_ps(&C[(i0 + 0) * ldc + 16]);
            c10 = _mm512_loadu_ps(&C[(i0 + 1) * ldc + 0]);
            c11 = _mm512_loadu_ps(&C[(i0 + 1) * ldc + 16]);
            c20 = _mm512_loadu_ps(&C[(i0 + 2) * ldc + 0]);
            c21 = _mm512_loadu_ps(&C[(i0 + 2) * ldc + 16]);
            c30 = _mm512_loadu_ps(&C[(i0 + 3) * ldc + 0]);
            c31 = _mm512_loadu_ps(&C[(i0 + 3) * ldc + 16]);
            c40 = _mm512_loadu_ps(&C[(i0 + 4) * ldc + 0]);
            c41 = _mm512_loadu_ps(&C[(i0 + 4) * ldc + 16]);
            c50 = _mm512_loadu_ps(&C[(i0 + 5) * ldc + 0]);
            c51 = _mm512_loadu_ps(&C[(i0 + 5) * ldc + 16]);
            c60 = _mm512_loadu_ps(&C[(i0 + 6) * ldc + 0]);
            c61 = _mm512_loadu_ps(&C[(i0 + 6) * ldc + 16]);
            c70 = _mm512_loadu_ps(&C[(i0 + 7) * ldc + 0]);
            c71 = _mm512_loadu_ps(&C[(i0 + 7) * ldc + 16]);
        } else {
            c00 = _mm512_setzero_ps(); c01 = _mm512_setzero_ps();
            c10 = _mm512_setzero_ps(); c11 = _mm512_setzero_ps();
            c20 = _mm512_setzero_ps(); c21 = _mm512_setzero_ps();
            c30 = _mm512_setzero_ps(); c31 = _mm512_setzero_ps();
            c40 = _mm512_setzero_ps(); c41 = _mm512_setzero_ps();
            c50 = _mm512_setzero_ps(); c51 = _mm512_setzero_ps();
            c60 = _mm512_setzero_ps(); c61 = _mm512_setzero_ps();
            c70 = _mm512_setzero_ps(); c71 = _mm512_setzero_ps();
        }

        // K/2 = 16 iterations (vs 32 in FP32). Each iteration processes 2 K values.
        for (int k2 = 0; k2 < 16; ++k2) {
            // Load B[k2][0:16] and B[k2][16:32] as BF16 pairs
            __m512bh b0 = (__m512bh)_mm512_loadu_si512(&B[k2 * 32 + 0]);
            __m512bh b1 = (__m512bh)_mm512_loadu_si512(&B[k2 * 32 + 16]);

            // Broadcast A[row][k2] (one BF16 pair) to all lanes
            __m512bh a0 = (__m512bh)_mm512_set1_epi32(A[(i0 + 0) * 16 + k2]);
            c00 = _mm512_dpbf16_ps(c00, a0, b0);
            c01 = _mm512_dpbf16_ps(c01, a0, b1);

            __m512bh a1 = (__m512bh)_mm512_set1_epi32(A[(i0 + 1) * 16 + k2]);
            c10 = _mm512_dpbf16_ps(c10, a1, b0);
            c11 = _mm512_dpbf16_ps(c11, a1, b1);

            __m512bh a2 = (__m512bh)_mm512_set1_epi32(A[(i0 + 2) * 16 + k2]);
            c20 = _mm512_dpbf16_ps(c20, a2, b0);
            c21 = _mm512_dpbf16_ps(c21, a2, b1);

            __m512bh a3 = (__m512bh)_mm512_set1_epi32(A[(i0 + 3) * 16 + k2]);
            c30 = _mm512_dpbf16_ps(c30, a3, b0);
            c31 = _mm512_dpbf16_ps(c31, a3, b1);

            __m512bh a4 = (__m512bh)_mm512_set1_epi32(A[(i0 + 4) * 16 + k2]);
            c40 = _mm512_dpbf16_ps(c40, a4, b0);
            c41 = _mm512_dpbf16_ps(c41, a4, b1);

            __m512bh a5 = (__m512bh)_mm512_set1_epi32(A[(i0 + 5) * 16 + k2]);
            c50 = _mm512_dpbf16_ps(c50, a5, b0);
            c51 = _mm512_dpbf16_ps(c51, a5, b1);

            __m512bh a6 = (__m512bh)_mm512_set1_epi32(A[(i0 + 6) * 16 + k2]);
            c60 = _mm512_dpbf16_ps(c60, a6, b0);
            c61 = _mm512_dpbf16_ps(c61, a6, b1);

            __m512bh a7 = (__m512bh)_mm512_set1_epi32(A[(i0 + 7) * 16 + k2]);
            c70 = _mm512_dpbf16_ps(c70, a7, b0);
            c71 = _mm512_dpbf16_ps(c71, a7, b1);
        }

        _mm512_storeu_ps(&C[(i0 + 0) * ldc + 0], c00);
        _mm512_storeu_ps(&C[(i0 + 0) * ldc + 16], c01);
        _mm512_storeu_ps(&C[(i0 + 1) * ldc + 0], c10);
        _mm512_storeu_ps(&C[(i0 + 1) * ldc + 16], c11);
        _mm512_storeu_ps(&C[(i0 + 2) * ldc + 0], c20);
        _mm512_storeu_ps(&C[(i0 + 2) * ldc + 16], c21);
        _mm512_storeu_ps(&C[(i0 + 3) * ldc + 0], c30);
        _mm512_storeu_ps(&C[(i0 + 3) * ldc + 16], c31);
        _mm512_storeu_ps(&C[(i0 + 4) * ldc + 0], c40);
        _mm512_storeu_ps(&C[(i0 + 4) * ldc + 16], c41);
        _mm512_storeu_ps(&C[(i0 + 5) * ldc + 0], c50);
        _mm512_storeu_ps(&C[(i0 + 5) * ldc + 16], c51);
        _mm512_storeu_ps(&C[(i0 + 6) * ldc + 0], c60);
        _mm512_storeu_ps(&C[(i0 + 6) * ldc + 16], c61);
        _mm512_storeu_ps(&C[(i0 + 7) * ldc + 0], c70);
        _mm512_storeu_ps(&C[(i0 + 7) * ldc + 16], c71);
    }
}

#endif // __AVX512BF16__
