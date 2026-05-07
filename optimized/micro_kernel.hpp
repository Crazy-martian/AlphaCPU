#pragma once
#include <immintrin.h>
#include <cstddef>

// C += A * B  (A: 32x32 row-major, B: 32x32 row-major, C: 32x32 row-major)
// If accumulate == false, C is zeroed first.
inline void gemm_32x32x32_avx512(
    const float* __restrict A, int lda,
    const float* __restrict B, int ldb,
    float* __restrict C, int ldc,
    bool accumulate = false)
{
    // Process 4 rows of C at a time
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
