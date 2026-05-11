#pragma once
#include <vector>
#include <cstdint>
#include <cmath>
#include "macro_block.hpp"

// Scalar int8 linear combination with stride
inline void int8_linear_combination_stride_scalar(
    const int8_t* blocks[], const float* coeffs,
    int32_t* result, int rows, int cols, int block_stride)
{
    for (int i = 0; i < rows * cols; ++i) result[i] = 0;

    for (int k = 0; k < 16; ++k) {
        float coeff = coeffs[k];
        if (std::abs(coeff) < 1e-7f) continue;
        int32_t icoeff = static_cast<int32_t>(std::round(coeff));

        const int8_t* block_data = blocks[k];
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                result[r * cols + c] += icoeff * static_cast<int32_t>(block_data[r * block_stride + c]);
            }
        }
    }
}

// Scalar int8 linear combination (no stride)
inline void int8_linear_combination_scalar(
    const int32_t* blocks[], const float* coeffs,
    int32_t* result, int num_blocks, int block_size)
{
    for (int i = 0; i < block_size; ++i) result[i] = 0;

    for (int block_idx = 0; block_idx < num_blocks; ++block_idx) {
        float coeff = coeffs[block_idx];
        if (std::abs(coeff) < 1e-7f) continue;
        int32_t icoeff = static_cast<int32_t>(std::round(coeff));

        const int32_t* block_data = blocks[block_idx];
        for (int i = 0; i < block_size; ++i) {
            result[i] += icoeff * block_data[i];
        }
    }
}

// Scalar int32 base GEMM: C = A * B  (A: 32x32 int32, B: 32x32 int32, C: 32x32 int32)
inline void gemm_32x32x32_int32_scalar(
    const int32_t* A, int lda,
    const int32_t* B, int ldb,
    int32_t* C, int ldc)
{
    for (int i = 0; i < 32; ++i)
        for (int j = 0; j < 32; ++j)
            C[i * ldc + j] = 0;

    for (int i = 0; i < 32; ++i) {
        for (int k = 0; k < 32; ++k) {
            int32_t a_val = A[i * lda + k];
            for (int j = 0; j < 32; ++j) {
                C[i * ldc + j] += a_val * B[k * ldb + j];
            }
        }
    }
}

// Int8 version of fast_large_block_multiply (scalar, for feasibility study)
inline void fast_large_block_multiply_int8(
    const int8_t* A, const int8_t* B, int32_t* C)
{
    std::vector<const int8_t*> A_blocks(16);
    std::vector<const int8_t*> B_blocks(16);

    for (int br = 0; br < 4; ++br) {
        for (int bc = 0; bc < 4; ++bc) {
            int idx = br * 4 + bc;
            int offset = br * 32 * 128 + bc * 32;
            A_blocks[idx] = A + offset;
        }
    }

    for (int br = 0; br < 4; ++br) {
        for (int bc = 0; bc < 4; ++bc) {
            int idx = br * 4 + bc;
            int offset = br * 32 * 128 + bc * 32;
            B_blocks[idx] = B + offset;
        }
    }

    std::vector<int32_t> M(49 * 32 * 32, 0);
    std::vector<int32_t> A_linear_workspace(32 * 32);
    std::vector<int32_t> B_linear_workspace(32 * 32);
    int32_t* M_data = M.data();
    const size_t M_block_size = 32 * 32;

    for (int k = 0; k < 49; ++k) {
        int8_linear_combination_stride_scalar(A_blocks.data(), U[k], A_linear_workspace.data(),
                                               32, 32, 128);
        int8_linear_combination_stride_scalar(B_blocks.data(), V[k], B_linear_workspace.data(),
                                               32, 32, 128);

        int32_t* M_k = M_data + k * M_block_size;
        gemm_32x32x32_int32_scalar(
            A_linear_workspace.data(), 32,
            B_linear_workspace.data(), 32,
            M_k, 32);
    }

    std::vector<int32_t> C_block_workspace(32 * 32);
    std::vector<const int32_t*> M_ptrs(49);
    int32_t* M_base = M.data();
    for (int k = 0; k < 49; ++k) {
        M_ptrs[k] = M_base + k * M_block_size;
    }

    for (int i = 0; i < 16; ++i) {
        int8_linear_combination_scalar(M_ptrs.data(), W[i], C_block_workspace.data(),
                                       49, static_cast<int>(M_block_size));

        const int block_row = i >> 2;
        const int block_col = i & 3;
        const int dest_row_start = block_row * 32;
        const int dest_col_start = block_col * 32;

        const int32_t* src_base = C_block_workspace.data();
        int32_t* C_base = C + dest_row_start * 128 + dest_col_start;

        for (int r = 0; r < 32; ++r) {
            const int32_t* src_ptr = src_base + r * 32;
            int32_t* dest_ptr = C_base + r * 128;
            for (int c = 0; c < 32; ++c) {
                dest_ptr[c] += src_ptr[c];
            }
        }
    }
}
