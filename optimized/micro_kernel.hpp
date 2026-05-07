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
// 32x32x32 AVX-512 micro-kernel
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
// 64x64x64 AVX-512 micro-kernel
// Process 2 rows at a time to manage register pressure (8 accumulators + 4 B)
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
