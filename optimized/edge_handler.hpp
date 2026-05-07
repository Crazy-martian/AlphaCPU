#pragma once
#include <vector>
#include <cstring>
#include "macro_block.hpp"

inline void multiply_m_tail(
    const float* A, int M, int K,
    const float* B, int N,
    float* C,
    int large_block_rows,
    int large_block_cols)
{
    const int full_m_blocks = M / large_block_rows;
    const int tail_rows = M % large_block_rows;
    if (tail_rows == 0) return;

    const size_t block_size = large_block_rows * large_block_cols;
    const size_t c_block_size = large_block_rows * large_block_rows;
    const int large_blocks_K = K / large_block_cols;
    const int large_blocks_N = N / large_block_rows;

    std::vector<float> A_padded(block_size, 0.0f);
    std::vector<float> B_flat(block_size);
    std::vector<float> C_padded(c_block_size, 0.0f);

    for (int j = 0; j < large_blocks_N; ++j) {
        std::memset(C_padded.data(), 0, c_block_size * sizeof(float));

        for (int k = 0; k < large_blocks_K; ++k) {
            // Pad A tail block
            for (int r = 0; r < tail_rows; ++r) {
                int src_row = full_m_blocks * large_block_rows + r;
                int src_col = k * large_block_cols;
                std::memcpy(&A_padded[r * large_block_cols],
                           &A[src_row * K + src_col],
                           large_block_cols * sizeof(float));
            }
            // Remaining rows already zero from vector init

            // Extract B block (transposed layout expected by fast_large_block_multiply)
            int B_row_start = k * large_block_cols;
            int B_col_start = j * large_block_rows;
            for (int r = 0; r < large_block_cols; ++r) {
                for (int c = 0; c < large_block_rows; ++c) {
                    B_flat[r * large_block_rows + c] =
                        B[(B_row_start + r) * N + (B_col_start + c)];
                }
            }

            fast_large_block_multiply(A_padded.data(), B_flat.data(), C_padded.data());
        }

        // Copy only valid rows from padded C to output
        int C_row_start = full_m_blocks * large_block_rows;
        int C_col_start = j * large_block_rows;
        for (int r = 0; r < tail_rows; ++r) {
            std::memcpy(&C[(C_row_start + r) * N + C_col_start],
                       &C_padded[r * large_block_rows],
                       large_block_rows * sizeof(float));
        }
    }
}
