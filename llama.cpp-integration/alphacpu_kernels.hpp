#pragma once
#include <immintrin.h>
#include <stddef.h>
#include <math.h>

#ifdef ALPHACPU_USE_MKL
#include <mkl.h>
#endif

#ifdef __AVX512F__

// ============================================================================
// Configuration
// ============================================================================
#define ALPHACPU_AVX512_FLOAT_WIDTH 16

#ifndef ALPHACPU_SMALL_BLOCK_ROWS
#define ALPHACPU_SMALL_BLOCK_ROWS 32
#endif
#ifndef ALPHACPU_SMALL_BLOCK_COLS
#define ALPHACPU_SMALL_BLOCK_COLS 32
#endif

#define ALPHACPU_LARGE_BLOCK_FACTOR 4
#define ALPHACPU_LARGE_BLOCK_ROWS (ALPHACPU_SMALL_BLOCK_ROWS * ALPHACPU_LARGE_BLOCK_FACTOR)
#define ALPHACPU_LARGE_BLOCK_COLS (ALPHACPU_SMALL_BLOCK_COLS * ALPHACPU_LARGE_BLOCK_FACTOR)

// ============================================================================
// Micro-kernel dispatch
// ============================================================================
#if ALPHACPU_SMALL_BLOCK_ROWS == 16
    #define ALPHACPU_GEMM_KERNEL gemm_16x16x16_avx512
#elif ALPHACPU_SMALL_BLOCK_ROWS == 32
    #define ALPHACPU_GEMM_KERNEL gemm_32x32x32_avx512_8row
#elif ALPHACPU_SMALL_BLOCK_ROWS == 64
    #define ALPHACPU_GEMM_KERNEL gemm_64x64x64_avx512_4row
#else
    #error "Unsupported ALPHACPU_SMALL_BLOCK_ROWS. Must be 16, 32, or 64."
#endif

// ============================================================================
// 16x16x16 AVX-512 micro-kernel
// ============================================================================
static inline void gemm_16x16x16_avx512(
    const float* __restrict A, int lda,
    const float* __restrict B, int ldb,
    float* __restrict C, int ldc,
    int accumulate)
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

            c0 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 0) * lda + k]), b, c0);
            c1 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 1) * lda + k]), b, c1);
            c2 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 2) * lda + k]), b, c2);
            c3 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 3) * lda + k]), b, c3);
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
static inline void gemm_32x32x32_avx512(
    const float* __restrict A, int lda,
    const float* __restrict B, int ldb,
    float* __restrict C, int ldc,
    int accumulate)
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

            c00 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 0) * lda + k]), b0, c00);
            c01 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 0) * lda + k]), b1, c01);
            c10 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 1) * lda + k]), b0, c10);
            c11 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 1) * lda + k]), b1, c11);
            c20 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 2) * lda + k]), b0, c20);
            c21 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 2) * lda + k]), b1, c21);
            c30 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 3) * lda + k]), b0, c30);
            c31 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 3) * lda + k]), b1, c31);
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
// ============================================================================
static inline void gemm_32x32x32_avx512_8row(
    const float* __restrict A, int lda,
    const float* __restrict B, int ldb,
    float* __restrict C, int ldc,
    int accumulate)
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

            c00 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 0) * lda + k]), b0, c00);
            c01 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 0) * lda + k]), b1, c01);
            c10 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 1) * lda + k]), b0, c10);
            c11 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 1) * lda + k]), b1, c11);
            c20 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 2) * lda + k]), b0, c20);
            c21 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 2) * lda + k]), b1, c21);
            c30 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 3) * lda + k]), b0, c30);
            c31 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 3) * lda + k]), b1, c31);
            c40 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 4) * lda + k]), b0, c40);
            c41 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 4) * lda + k]), b1, c41);
            c50 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 5) * lda + k]), b0, c50);
            c51 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 5) * lda + k]), b1, c51);
            c60 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 6) * lda + k]), b0, c60);
            c61 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 6) * lda + k]), b1, c61);
            c70 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 7) * lda + k]), b0, c70);
            c71 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 7) * lda + k]), b1, c71);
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
static inline void gemm_64x64x64_avx512(
    const float* __restrict A, int lda,
    const float* __restrict B, int ldb,
    float* __restrict C, int ldc,
    int accumulate)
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
            c00 = _mm512_setzero_ps(); c01 = _mm512_setzero_ps();
            c02 = _mm512_setzero_ps(); c03 = _mm512_setzero_ps();
            c10 = _mm512_setzero_ps(); c11 = _mm512_setzero_ps();
            c12 = _mm512_setzero_ps(); c13 = _mm512_setzero_ps();
        }

        for (int k = 0; k < 64; ++k) {
            __m512 b0 = _mm512_loadu_ps(&B[k * ldb + 0]);
            __m512 b1 = _mm512_loadu_ps(&B[k * ldb + 16]);
            __m512 b2 = _mm512_loadu_ps(&B[k * ldb + 32]);
            __m512 b3 = _mm512_loadu_ps(&B[k * ldb + 48]);

            c00 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 0) * lda + k]), b0, c00);
            c01 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 0) * lda + k]), b1, c01);
            c02 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 0) * lda + k]), b2, c02);
            c03 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 0) * lda + k]), b3, c03);

            c10 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 1) * lda + k]), b0, c10);
            c11 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 1) * lda + k]), b1, c11);
            c12 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 1) * lda + k]), b2, c12);
            c13 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 1) * lda + k]), b3, c13);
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
static inline void gemm_64x64x64_avx512_4row(
    const float* __restrict A, int lda,
    const float* __restrict B, int ldb,
    float* __restrict C, int ldc,
    int accumulate)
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

            c00 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 0) * lda + k]), b0, c00);
            c01 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 0) * lda + k]), b1, c01);
            c02 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 0) * lda + k]), b2, c02);
            c03 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 0) * lda + k]), b3, c03);

            c10 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 1) * lda + k]), b0, c10);
            c11 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 1) * lda + k]), b1, c11);
            c12 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 1) * lda + k]), b2, c12);
            c13 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 1) * lda + k]), b3, c13);

            c20 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 2) * lda + k]), b0, c20);
            c21 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 2) * lda + k]), b1, c21);
            c22 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 2) * lda + k]), b2, c22);
            c23 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 2) * lda + k]), b3, c23);

            c30 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 3) * lda + k]), b0, c30);
            c31 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 3) * lda + k]), b1, c31);
            c32 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 3) * lda + k]), b2, c32);
            c33 = _mm512_fmadd_ps(_mm512_set1_ps(A[(i0 + 3) * lda + k]), b3, c33);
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
// AlphaTensor coefficient tables
// ============================================================================
static const float alphacpu_U[49][16] = {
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

static const float alphacpu_V[49][16] = {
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

static const float alphacpu_W[16][49] = {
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

// ============================================================================
// AVX-512 linear combination with stride (for U/V)
// ============================================================================
static inline void alphacpu_linear_combination_stride(
    const float* blocks[], const float* coeffs,
    float* result, int rows, int cols, int block_stride)
{
    const int total_size = rows * cols;
    const int simd_end = (total_size / ALPHACPU_AVX512_FLOAT_WIDTH) * ALPHACPU_AVX512_FLOAT_WIDTH;

    __m512 zero_vec = _mm512_setzero_ps();
    for (int i = 0; i < simd_end; i += ALPHACPU_AVX512_FLOAT_WIDTH) {
        _mm512_storeu_ps(&result[i], zero_vec);
    }
    for (int i = simd_end; i < total_size; ++i) {
        result[i] = 0.0f;
    }

    for (int k = 0; k < 16; ++k) {
        float coeff = coeffs[k];
        if (fabsf(coeff) < 1e-7f) continue;

        __m512 coeff_vec = _mm512_set1_ps(coeff);
        const float* block_data = blocks[k];

        for (int r = 0; r < rows; ++r) {
            float* res_row = result + r * cols;
            const float* blk_row = block_data + r * block_stride;

            int c = 0;
            for (; c + ALPHACPU_AVX512_FLOAT_WIDTH <= cols; c += ALPHACPU_AVX512_FLOAT_WIDTH) {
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

// ============================================================================
// AVX-512 linear combination (no stride, for W)
// ============================================================================
static inline void alphacpu_linear_combination(
    const float* blocks[], const float* coeffs,
    float* result, int num_blocks, int block_size)
{
    const size_t simd_blocks = (size_t)block_size / ALPHACPU_AVX512_FLOAT_WIDTH;
    const size_t simd_end = simd_blocks * ALPHACPU_AVX512_FLOAT_WIDTH;

    __m512 zero_vec = _mm512_setzero_ps();
    for (size_t i = 0; i < simd_end; i += ALPHACPU_AVX512_FLOAT_WIDTH) {
        _mm512_storeu_ps(&result[i], zero_vec);
    }
    for (size_t i = simd_end; i < (size_t)block_size; ++i) {
        result[i] = 0.0f;
    }

    for (int block_idx = 0; block_idx < num_blocks; ++block_idx) {
        float coeff = coeffs[block_idx];
        if (fabsf(coeff) < 1e-7f) continue;

        __m512 coeff_vec = _mm512_set1_ps(coeff);
        const float* block_data = blocks[block_idx];

        size_t i = 0;
        for (; i + 2 * ALPHACPU_AVX512_FLOAT_WIDTH <= simd_end; i += 2 * ALPHACPU_AVX512_FLOAT_WIDTH) {
            __m512 block_vec1 = _mm512_loadu_ps(&block_data[i]);
            __m512 result_vec1 = _mm512_loadu_ps(&result[i]);
            result_vec1 = _mm512_fmadd_ps(coeff_vec, block_vec1, result_vec1);
            _mm512_storeu_ps(&result[i], result_vec1);

            __m512 block_vec2 = _mm512_loadu_ps(&block_data[i + ALPHACPU_AVX512_FLOAT_WIDTH]);
            __m512 result_vec2 = _mm512_loadu_ps(&result[i + ALPHACPU_AVX512_FLOAT_WIDTH]);
            result_vec2 = _mm512_fmadd_ps(coeff_vec, block_vec2, result_vec2);
            _mm512_storeu_ps(&result[i + ALPHACPU_AVX512_FLOAT_WIDTH], result_vec2);
        }
        for (; i < simd_end; i += ALPHACPU_AVX512_FLOAT_WIDTH) {
            __m512 block_vec = _mm512_loadu_ps(&block_data[i]);
            __m512 result_vec = _mm512_loadu_ps(&result[i]);
            result_vec = _mm512_fmadd_ps(coeff_vec, block_vec, result_vec);
            _mm512_storeu_ps(&result[i], result_vec);
        }
        for (; i < (size_t)block_size; ++i) {
            result[i] += coeff * block_data[i];
        }
    }
}

// ============================================================================
// Fused fast_large_block_multiply: U/V→GEMM→W
// Uses thread_local workspaces. Caller provides A (128×128), B (128×128), C (128×128).
// ============================================================================
static inline void alphacpu_fast_large_block_multiply(
    const float* A, const float* B, float* C)
{
    const float* A_blocks[16];
    const float* B_blocks[16];

    constexpr int LB = ALPHACPU_LARGE_BLOCK_ROWS;   // 128
    constexpr int SB = ALPHACPU_SMALL_BLOCK_ROWS;    // 32

    for (int br = 0; br < 4; ++br) {
        for (int bc = 0; bc < 4; ++bc) {
            int idx = br * 4 + bc;
            A_blocks[idx] = A + br * SB * LB + bc * SB;
            B_blocks[idx] = B + br * SB * LB + bc * SB;
        }
    }

    // Thread-local workspaces — safe under llama.cpp pthread pool
    static __thread float A_ws alignas(64)[SB * SB];
    static __thread float B_ws alignas(64)[SB * SB];
    static __thread float M_ws alignas(64)[SB * SB];

    for (int k = 0; k < 49; ++k) {
        // U, V linear combinations → derived 32×32 matrices
        alphacpu_linear_combination_stride(A_blocks, alphacpu_U[k], A_ws, SB, SB, LB);
        alphacpu_linear_combination_stride(B_blocks, alphacpu_V[k], B_ws, SB, SB, LB);

        // Base GEMM: M_k = A'_k × B'_k
#ifdef ALPHACPU_USE_MKL
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    SB, SB, SB, 1.0f, A_ws, SB, B_ws, SB, 0.0f, M_ws, SB);
#else
        ALPHACPU_GEMM_KERNEL(A_ws, SB, B_ws, SB, M_ws, SB, 0);
#endif

        // Fused W-scatter: for each output sub-block i with W[i][k] != 0,
        // C_subblock_i += W[i][k] * M_k
        for (int i = 0; i < 16; ++i) {
            float coeff = alphacpu_W[i][k];
            if (fabsf(coeff) < 1e-7f) continue;

            int dest_row = (i >> 2) * SB;
            int dest_col = (i & 3) * SB;
            float* C_dest = C + dest_row * LB + dest_col;

            __m512 coeff_vec = _mm512_set1_ps(coeff);
            for (int r = 0; r < SB; ++r) {
                const float* src = M_ws + r * SB;
                float* dst = C_dest + r * LB;
                for (int c = 0; c < SB; c += ALPHACPU_AVX512_FLOAT_WIDTH) {
                    __m512 sv = _mm512_loadu_ps(&src[c]);
                    __m512 dv = _mm512_loadu_ps(&dst[c]);
                    _mm512_storeu_ps(&dst[c], _mm512_fmadd_ps(coeff_vec, sv, dv));
                }
            }
        }
    }
}

#endif // __AVX512F__
