#pragma once
#include <chrono>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstddef>

struct BenchmarkResult {
    double median_ms = 0;
    double min_ms = 0;
    double max_ms = 0;
    double mean_ms = 0;
    double stddev_ms = 0;
    double gflops = 0;
};

class Benchmark {
public:
    template<typename Func>
    static BenchmarkResult run(Func&& f, std::size_t M, std::size_t N, std::size_t K,
                                int warmup_iters = 3, int timed_iters = 20) {
        // Warmup
        for (int i = 0; i < warmup_iters; ++i) {
            f();
        }

        // Timed runs
        std::vector<double> times;
        times.reserve(timed_iters);
        for (int i = 0; i < timed_iters; ++i) {
            auto t0 = std::chrono::high_resolution_clock::now();
            f();
            auto t1 = std::chrono::high_resolution_clock::now();
            times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        std::sort(times.begin(), times.end());
        double median = times[timed_iters / 2];
        double min_t = times.front();
        double max_t = times.back();
        double mean = std::accumulate(times.begin(), times.end(), 0.0) / timed_iters;
        double variance = 0.0;
        for (double t : times) {
            variance += (t - mean) * (t - mean);
        }
        double stddev = std::sqrt(variance / timed_iters);

        double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
        double gflops = flops / (median * 1e6);

        return {median, min_t, max_t, mean, stddev, gflops};
    }
};
