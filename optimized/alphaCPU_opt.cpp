#include "micro_kernel.hpp"
#include <iostream>
#include <vector>
#include <random>
#include <cmath>

int main() {
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> A(32 * 32), B(32 * 32), C_opt(32 * 32), C_ref(32 * 32);
    float max_diff = 0.0f;

    for (int trial = 0; trial < 1000; ++trial) {
        for (int i = 0; i < 32 * 32; ++i) {
            A[i] = dist(gen);
            B[i] = dist(gen);
        }
        std::fill(C_opt.begin(), C_opt.end(), 0.0f);
        std::fill(C_ref.begin(), C_ref.end(), 0.0f);

        gemm_32x32x32_avx512(A.data(), 32, B.data(), 32, C_opt.data(), 32, false);

        // Naive reference
        for (int i = 0; i < 32; ++i)
            for (int k = 0; k < 32; ++k)
                for (int j = 0; j < 32; ++j)
                    C_ref[i * 32 + j] += A[i * 32 + k] * B[k * 32 + j];

        for (int i = 0; i < 32 * 32; ++i) {
            float d = std::abs(C_opt[i] - C_ref[i]);
            if (d > max_diff) max_diff = d;
        }
    }

    std::cout << "Max diff vs naive reference over 1000 trials: " << max_diff << std::endl;
    if (max_diff > 1e-3f) {
        std::cerr << "VALIDATION FAILED" << std::endl;
        return 1;
    }
    std::cout << "VALIDATION PASSED" << std::endl;
    return 0;
}
