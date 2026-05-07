#include "macro_block.hpp"
#include <iostream>
#include <vector>
#include <random>
#include <cmath>

int main() {
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const int N = 128;
    std::vector<float> A(N * N), B(N * N), C_opt(N * N, 0.0f), C_ref(N * N, 0.0f);

    for (int i = 0; i < N * N; ++i) {
        A[i] = dist(gen);
        B[i] = dist(gen);
    }

    fast_large_block_multiply(A.data(), B.data(), C_opt.data());

    // Naive reference
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < N; ++k)
            for (int j = 0; j < N; ++j)
                C_ref[i * N + j] += A[i * N + k] * B[k * N + j];

    float max_diff = 0.0f;
    for (int i = 0; i < N * N; ++i) {
        float d = std::abs(C_opt[i] - C_ref[i]);
        if (d > max_diff) max_diff = d;
    }

    std::cout << "Max diff vs naive reference for 128x128 macro-block: " << max_diff << std::endl;
    if (max_diff > 1e-2f) {
        std::cerr << "VALIDATION FAILED" << std::endl;
        return 1;
    }
    std::cout << "VALIDATION PASSED" << std::endl;
    return 0;
}
