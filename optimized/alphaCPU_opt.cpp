#include "benchmark.hpp"
#include <iostream>
#include <vector>

int main() {
    std::vector<float> a(1024 * 1024, 1.0f);
    std::vector<float> b(1024 * 1024, 1.0f);
    std::vector<float> c(1024 * 1024, 0.0f);

    auto bench = Benchmark::run([&]() {
        for (size_t i = 0; i < c.size(); ++i) {
            c[i] = a[i] + b[i];
        }
    }, 1024, 1024, 1024, 2, 10);

    std::cout << "median=" << bench.median_ms << " ms"
              << " min=" << bench.min_ms << " max=" << bench.max_ms
              << " gflops=" << bench.gflops << std::endl;
    return 0;
}
