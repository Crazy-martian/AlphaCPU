#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>
#include <cmath>
#include <cstring>
#include <chrono>
#include <random>
#include <immintrin.h>

#include "benchmark.hpp"
#include "macro_block.hpp"
#include "parallel.hpp"
#include "edge_handler.hpp"
#include "micro_kernel_int8.hpp"

std::vector<float> read_matrix_from_csv(const std::string& filename, int rows, int cols) {
    std::vector<float> matrix(rows * cols);
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("无法打开文件: " + filename);
    }
    std::string line;
    int row_idx = 0;
    while (std::getline(file, line) && row_idx < rows) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string cell;
        int col_idx = 0;
        while (std::getline(ss, cell, ',') && col_idx < cols) {
            cell.erase(0, cell.find_first_not_of(" \t\r\n"));
            cell.erase(cell.find_last_not_of(" \t\r\n") + 1);
            matrix[row_idx * cols + col_idx++] = std::stof(cell);
        }
        if (col_idx < cols) {
            throw std::runtime_error("文件格式错误: 第" + std::to_string(row_idx + 1) +
                                   "行只有" + std::to_string(col_idx) +
                                   "列，期望" + std::to_string(cols) + "列");
        }
        row_idx++;
    }
    if (row_idx < rows) {
        throw std::runtime_error("文件格式错误: 文件只有" + std::to_string(row_idx) +
                               "行，期望" + std::to_string(rows) + "行");
    }
    file.close();
    return matrix;
}

std::vector<float> generate_random_matrix(int rows, int cols) {
    std::vector<float> matrix(rows * cols);
    std::mt19937 gen(12345);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (int i = 0; i < rows * cols; ++i) {
        matrix[i] = dist(gen);
    }
    return matrix;
}

std::vector<float> matrix_multiply(
    const std::vector<float>& A, int M, int K,
    const std::vector<float>& B, int N) {

    std::vector<float> C(M * N, 0.0f);

    const int large_blocks_M = M / LARGE_BLOCK_ROWS;
    const int large_blocks_K = K / LARGE_BLOCK_COLS;
    const int large_blocks_N = N / LARGE_BLOCK_ROWS;

    const size_t block_size = LARGE_BLOCK_ROWS * LARGE_BLOCK_COLS;

    // ---- pre-pack B: extract all (k,j) sub-blocks once (sequential — ~2 MB/ms) ----
    // B_packed[k][j] = 128x128 contiguous sub-block at K-block k, N-block j.
    std::vector<float> B_packed(large_blocks_K * large_blocks_N * block_size);

    for (int k = 0; k < large_blocks_K; ++k) {
        for (int j = 0; j < large_blocks_N; ++j) {
            float* dst = B_packed.data() + (k * large_blocks_N + j) * block_size;
            const int B_row = k * LARGE_BLOCK_COLS;
            const int B_col = j * LARGE_BLOCK_ROWS;
            for (int r = 0; r < LARGE_BLOCK_COLS; ++r) {
                const float* src = &B[(B_row + r) * N + B_col];
                float* row_dst = dst + r * LARGE_BLOCK_ROWS;
                for (int c = 0; c < LARGE_BLOCK_ROWS; c += AVX512_FLOAT_WIDTH) {
                    _mm512_storeu_ps(&row_dst[c], _mm512_loadu_ps(&src[c]));
                }
            }
        }
    }

    // ---- main multiply (B comes from pre-packed buffer) ----
    parallel_for_2d(0, large_blocks_M, 0, large_blocks_N,
        [&](int i, int j) {
            thread_local std::vector<float> A_flat_workspace(block_size);
            thread_local std::vector<float> C_block_workspace(LARGE_BLOCK_ROWS * LARGE_BLOCK_ROWS);

            std::memset(C_block_workspace.data(), 0, LARGE_BLOCK_ROWS * LARGE_BLOCK_ROWS * sizeof(float));

            for (int k = 0; k < large_blocks_K; ++k) {
                // Extract A block
                const int a_row = i * LARGE_BLOCK_ROWS;
                const int a_col = k * LARGE_BLOCK_COLS;
                for (int r = 0; r < LARGE_BLOCK_ROWS; ++r) {
                    const float* src = &A[(a_row + r) * K + a_col];
                    float* dst = A_flat_workspace.data() + r * LARGE_BLOCK_COLS;
                    std::memcpy(dst, src, LARGE_BLOCK_COLS * sizeof(float));
                }

                // B block from pre-packed buffer (read-only, shared across threads)
                const float* B_block = B_packed.data() + (k * large_blocks_N + j) * block_size;

                fast_large_block_multiply(A_flat_workspace.data(), B_block,
                                          C_block_workspace.data());
            }

            // Scatter C_block into output
            const int c_row = i * LARGE_BLOCK_ROWS;
            const int c_col = j * LARGE_BLOCK_ROWS;
            for (int r = 0; r < LARGE_BLOCK_ROWS; ++r) {
                const float* src = C_block_workspace.data() + r * LARGE_BLOCK_ROWS;
                float* dst = &C[(c_row + r) * N + c_col];
                for (int c = 0; c < LARGE_BLOCK_ROWS; c += AVX512_FLOAT_WIDTH) {
                    __m512 sv = _mm512_loadu_ps(&src[c]);
                    __m512 dv = _mm512_loadu_ps(&dst[c]);
                    _mm512_storeu_ps(&dst[c], _mm512_add_ps(dv, sv));
                }
            }
        });

    // Handle tail rows when M is not divisible by block size
    multiply_m_tail(A.data(), M, K, B.data(), N, C.data(),
                    LARGE_BLOCK_ROWS, LARGE_BLOCK_COLS);

    return C;
}

bool check_avx512_support() {
    return __builtin_cpu_supports("avx512f");
}

int main(int argc, char* argv[]) {
    if (argc == 2 && std::string(argv[1]) == "--test-int8") {
        const int size = 128;
        const int total = size * size;
        const float scale = 127.0f;

        std::vector<float> A_fp32(total);
        std::vector<float> B_fp32(total);
        std::mt19937 gen(12345);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (int i = 0; i < total; ++i) {
            A_fp32[i] = dist(gen);
            B_fp32[i] = dist(gen);
        }

        std::vector<int8_t> A_i8(total);
        std::vector<int8_t> B_i8(total);
        for (int i = 0; i < total; ++i) {
            A_i8[i] = static_cast<int8_t>(std::round(A_fp32[i] * scale));
            B_i8[i] = static_cast<int8_t>(std::round(B_fp32[i] * scale));
        }

        std::vector<int32_t> C_i32(total, 0);
        fast_large_block_multiply_int8(A_i8.data(), B_i8.data(), C_i32.data());

        std::vector<float> C_dequant(total);
        for (int i = 0; i < total; ++i) {
            C_dequant[i] = static_cast<float>(C_i32[i]) / (scale * scale);
        }

        std::vector<int32_t> C_naive_i32(total, 0);
        for (int i = 0; i < size; ++i)
            for (int k = 0; k < size; ++k)
                for (int j = 0; j < size; ++j)
                    C_naive_i32[i * size + j] += static_cast<int32_t>(A_i8[i * size + k]) * static_cast<int32_t>(B_i8[k * size + j]);

        int32_t max_int32_diff = 0;
        for (int i = 0; i < total; ++i) {
            int32_t d = std::abs(C_i32[i] - C_naive_i32[i]);
            if (d > max_int32_diff) max_int32_diff = d;
        }

        std::vector<float> C_ref(total, 0.0f);
        for (int i = 0; i < size; ++i)
            for (int k = 0; k < size; ++k)
                for (int j = 0; j < size; ++j)
                    C_ref[i * size + j] += A_fp32[i * size + k] * B_fp32[k * size + j];

        double max_diff = 0.0;
        double max_rel_error = 0.0;
        double max_abs_ref = 0.0;
        for (int i = 0; i < total; ++i) {
            double diff = std::abs(C_dequant[i] - C_ref[i]);
            if (diff > max_diff) max_diff = diff;
            if (std::abs(C_ref[i]) > max_abs_ref) max_abs_ref = std::abs(C_ref[i]);
            if (std::abs(C_ref[i]) > 1e-7) {
                double rel = diff / std::abs(C_ref[i]);
                if (rel > max_rel_error) max_rel_error = rel;
            }
        }

        std::cout << "INT8 test: max_int32_diff=" << max_int32_diff
                  << " max_diff=" << max_diff
                  << " max_abs_ref=" << max_abs_ref
                  << " max_rel_error=" << max_rel_error << std::endl;
        return 0;
    }

    if (argc != 5) {
        std::cerr << "用法: " << argv[0] << " <matrix_a_csv_path> <m> <n> <k>" << std::endl;
        return 1;
    }

    const std::string matrix_a_path = argv[1];
    int M = std::stoi(argv[2]);
    int N = std::stoi(argv[3]);
    int K = std::stoi(argv[4]);

    if (!check_avx512_support()) {
        std::cerr << "错误: 当前CPU不支持AVX512指令集" << std::endl;
        return 1;
    }

    if (N % LARGE_BLOCK_COLS != 0 || K % LARGE_BLOCK_ROWS != 0) {
        std::cerr << "错误: n/k 都必须是大块大小(" << LARGE_BLOCK_ROWS << ")的整数倍 (m 可以为任意正整数)" << std::endl;
        return 1;
    }

    try {
        auto A = read_matrix_from_csv(matrix_a_path, M, N);
        auto B = generate_random_matrix(N, K);

        auto bench = Benchmark::run([&]() {
            auto C = matrix_multiply(A, M, N, B, K);
            // Prevent optimization by touching the result
            volatile float sink = C[0];
            (void)sink;
        }, M, N, K, 5, 50);

        std::cout << "median=" << bench.median_ms << " ms"
                  << " min=" << bench.min_ms << " ms"
                  << " max=" << bench.max_ms << " ms"
                  << " gflops=" << bench.gflops << std::endl;

        // Validation: compare against naive reference on a small subset
        auto C_opt = matrix_multiply(A, M, N, B, K);

        std::vector<float> C_ref(M * K, 0.0f);
        for (int i = 0; i < M; ++i)
            for (int k = 0; k < N; ++k)
                for (int j = 0; j < K; ++j)
                    C_ref[i * K + j] += A[i * N + k] * B[k * K + j];

        double max_diff = 0.0;
        int error_count = 0;
        for (int i = 0; i < M * K; ++i) {
            double diff = std::abs(C_opt[i] - C_ref[i]);
            if (diff > max_diff) max_diff = diff;
            if (diff > 1e-2) error_count++;
        }

        if (error_count > 0) {
            std::cout << "验证失败! 共有 " << error_count << " 处误差大于1e-2。最大误差: " << max_diff << std::endl;
            return 1;
        } else {
            std::cout << "验证成功! 最大误差为: " << max_diff << std::endl;
        }

    } catch (const std::exception& e) {
        std::cerr << "错误: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
