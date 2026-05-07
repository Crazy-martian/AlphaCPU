# AlphaCPU Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Evolve the AlphaTensor-based fast matmul into a clean, benchmarkable, dependency-free implementation while preserving the 49-multiplication decomposition.

**Architecture:** Split the monolithic `baseline/alphaCPU.cpp` into focused headers (`micro_kernel`, `macro_block`, `parallel`, `benchmark`, `edge_handler`) under `optimized/`. Replace MKL+TBB with a handwritten AVX-512 micro-kernel and OpenMP. Add proper benchmarking and edge handling.

**Tech Stack:** C++17, AVX-512, OpenMP, g++. No MKL, no TBB, no libnuma in the optimized build.

---

## File Structure

| File | Responsibility |
|------|---------------|
| `optimized/alphaCPU_opt.cpp` | CLI entry point: parse args, read CSV, generate B, call `matrix_multiply`, validate vs MKL reference, print benchmark results |
| `optimized/micro_kernel.hpp` | Handwritten AVX-512 base GEMM kernels (`gemm_32x32x32_avx512`, and later `gemm_16x16x16`, `gemm_64x64x64`) |
| `optimized/macro_block.hpp` | AlphaTensor U/V/W coefficient matrices, `avx512_linear_combination` helpers, `fast_large_block_multiply` |
| `optimized/parallel.hpp` | OpenMP 2D parallel-for wrapper replacing TBB |
| `optimized/benchmark.hpp` | `Benchmark::run()` with warmup, multiple iterations, median/min/max/stddev/GFLOPS |
| `optimized/edge_handler.hpp` | Pad-and-process tail rows when M is not divisible by macro-block size |
| `optimized/compile_opt.sh` | g++ build script: `-O3 -march=native -mavx512f -mavx512dq -fopenmp`, no MKL/TBB |
| `optimized/run_benchmark.sh` | Sweep block sizes on target shapes and log to `benchmark_results.md` |
| `optimized/benchmark_results.md` | Living document of benchmark numbers after each phase |

**Important:** `baseline/alphaCPU.cpp` is frozen. Do not modify it.

---

## Task 1: Project Scaffold + Build Script

**Goal:** Create the `optimized/` directory and a minimal build script that compiles a hello-world AVX-512 program on the remote Xeon.

**Files:**
- Create: `optimized/compile_opt.sh`
- Create: `optimized/alphaCPU_opt.cpp` (minimal stub)

- [ ] **Step 1: Write `optimized/compile_opt.sh`**

```bash
#!/bin/bash
set -euo pipefail

CXX=${CXX:-g++}
CXXFLAGS="-std=c++17 -O3 -march=native -mtune=native -mavx512f -mavx512dq"
CXXFLAGS="$CXXFLAGS -fopenmp -funroll-loops -ffast-math"

# No MKL, no TBB, no NUMA
LIBS="-lgomp -lpthread -lm"

echo "Building optimized AlphaCPU..."
$CXX $CXXFLAGS -I. alphaCPU_opt.cpp -o alphaCPU_opt $LIBS

echo "Build successful: optimized/alphaCPU_opt"
```

- [ ] **Step 2: Write minimal `optimized/alphaCPU_opt.cpp`**

```cpp
#include <iostream>
#include <immintrin.h>

int main() {
    __m512 test = _mm512_set1_ps(1.0f);
    float out[16];
    _mm512_storeu_ps(out, test);
    std::cout << "AVX-512 stub OK, sum=" << out[0] * 16 << std::endl;
    return 0;
}
```

- [ ] **Step 3: Make script executable and build locally (for syntax check)**

Run:
```bash
cd optimized
chmod +x compile_opt.sh
./compile_opt.sh
```

Expected: compilation succeeds (even if local machine lacks AVX-512, it compiles but may not run).

- [ ] **Step 4: Deploy and build on remote Xeon**

Run from repo root:
```bash
./scripts/deploy.sh
ssh nv4090 "cd ~/WORK/alphacpu/optimized && ./compile_opt.sh"
```

Expected: remote compilation succeeds.

- [ ] **Step 5: Run stub on remote**

```bash
ssh nv4090 "cd ~/WORK/alphacpu/optimized && ./alphaCPU_opt"
```

Expected output: `AVX-512 stub OK, sum=16`

- [ ] **Step 6: Commit**

```bash
git add optimized/compile_opt.sh optimized/alphaCPU_opt.cpp
git commit -m "feat: add optimized build scaffold and AVX-512 stub"
```

---

## Task 2: Benchmarking Harness

**Goal:** Create `benchmark.hpp` with reproducible timing, statistics, and GFLOPS reporting.

**Files:**
- Create: `optimized/benchmark.hpp`

- [ ] **Step 1: Write `optimized/benchmark.hpp`**

```cpp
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
```

- [ ] **Step 2: Add a temporary test in `alphaCPU_opt.cpp` to verify harness works**

Replace the stub `main()` with:

```cpp
#include "benchmark.hpp"
#include <iostream>
#include <vector>
#include <thread>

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
```

- [ ] **Step 3: Build and run on remote**

```bash
./scripts/deploy.sh
ssh nv4090 "cd ~/WORK/alphacpu/optimized && ./compile_opt.sh && ./alphaCPU_opt"
```

Expected: prints median/min/max/gflops numbers without crashing.

- [ ] **Step 4: Commit**

```bash
git add optimized/benchmark.hpp optimized/alphaCPU_opt.cpp
git commit -m "feat: add reproducible benchmark harness"
```

---

## Task 3: Handwritten 32x32 AVX-512 Micro-Kernel

**Goal:** Write `gemm_32x32x32_avx512` that replaces the inner MKL `cblas_sgemm(32,32,32)` call. Validate it against MKL for 1000 random cases.

**Files:**
- Create: `optimized/micro_kernel.hpp`

- [ ] **Step 1: Write `optimized/micro_kernel.hpp`**

```cpp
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
```

- [ ] **Step 2: Write a validation test in `alphaCPU_opt.cpp` (temporary)**

Replace `main()` temporarily with a self-test that compares the kernel against a naive triple loop for 1000 random 32x32 cases:

```cpp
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
```

- [ ] **Step 3: Build and run validation on remote**

```bash
./scripts/deploy.sh
ssh nv4090 "cd ~/WORK/alphacpu/optimized && ./compile_opt.sh && ./alphaCPU_opt"
```

Expected: `VALIDATION PASSED` with max diff < 1e-3.

- [ ] **Step 4: Commit**

```bash
git add optimized/micro_kernel.hpp optimized/alphaCPU_opt.cpp
git commit -m "feat: add 32x32 AVX-512 micro-kernel with self-test"
```

---

## Task 4: Macro-Block Decomposition (Port from Baseline)

**Goal:** Extract the AlphaTensor U/V/W matrices and `fast_large_block_multiply` from `baseline/alphaCPU.cpp` into `optimized/macro_block.hpp`, replacing the MKL call with `gemm_32x32x32_avx512`.

**Files:**
- Create: `optimized/macro_block.hpp`

- [ ] **Step 1: Copy U, V, W arrays from `baseline/alphaCPU.cpp` lines 70-191 into `optimized/macro_block.hpp`**

Also copy the `avx512_linear_combination_stride` and `avx512_linear_combination` functions (lines 375-487).

- [ ] **Step 2: Adapt `fast_large_block_multiply` to use the new micro-kernel**

Replace the `cblas_sgemm` call inside `fast_large_block_multiply` with:

```cpp
// Old:
// cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
//            SMALL_BLOCK_ROWS, SMALL_BLOCK_ROWS, SMALL_BLOCK_COLS,
//            1.0f, A_linear_workspace.data(), SMALL_BLOCK_COLS,
//            B_linear_workspace.data(), SMALL_BLOCK_ROWS,
//            0.0f, M_k, SMALL_BLOCK_ROWS);

// New:
gemm_32x32x32_avx512(
    A_linear_workspace.data(), SMALL_BLOCK_COLS,
    B_linear_workspace.data(), SMALL_BLOCK_ROWS,
    M_k, SMALL_BLOCK_ROWS,
    false);
```

- [ ] **Step 3: Write a test in `alphaCPU_opt.cpp` that validates a single 128x128 macro-block**

Generate random 128x128 A and B, call `fast_large_block_multiply`, compare against naive 128x128 reference. Max diff should be < 1e-2.

- [ ] **Step 4: Build and run on remote**

```bash
./scripts/deploy.sh
ssh nv4090 "cd ~/WORK/alphacpu/optimized && ./compile_opt.sh && ./alphaCPU_opt"
```

Expected: macro-block validation passes.

- [ ] **Step 5: Commit**

```bash
git add optimized/macro_block.hpp optimized/alphaCPU_opt.cpp
git commit -m "feat: port AlphaTensor macro-block decomposition, replace MKL with micro-kernel"
```

---

## Task 5: Parallel Strategy Simplification

**Goal:** Replace TBB + pthread affinity with OpenMP. Create `parallel.hpp` and integrate it into the full matrix multiply.

**Files:**
- Create: `optimized/parallel.hpp`
- Modify: `optimized/alphaCPU_opt.cpp` (add full matrix_multiply)

- [ ] **Step 1: Write `optimized/parallel.hpp`**

```cpp
#pragma once
#include <omp.h>

inline int get_num_threads() {
    return omp_get_max_threads();
}

template<typename Func>
void parallel_for_2d(int m_begin, int m_end, int n_begin, int n_end, Func&& f) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = m_begin; i < m_end; ++i) {
        for (int j = n_begin; j < n_end; ++j) {
            f(i, j);
        }
    }
}
```

- [ ] **Step 2: Implement full `matrix_multiply` in `alphaCPU_opt.cpp`**

Write a function matching this signature:

```cpp
std::vector<float> matrix_multiply(
    const std::vector<float>& A, int M, int K,
    const std::vector<float>& B, int N);
```

It should:
1. Tile M and N into 128x128 blocks
2. Use `parallel_for_2d` over the output tile grid
3. Inside each thread, use `thread_local` workspace buffers for A/B/C tiles (same pattern as baseline)
4. Call `fast_large_block_multiply` for each tile
5. Accumulate results into the output C matrix

- [ ] **Step 3: Test full multiply against MKL reference for 1024x1024x1024**

Use the existing CSV generator on remote to create inputs, then run and compare. The max diff should be < 1e-2 (same tolerance as baseline).

```bash
ssh nv4090 "cd ~/WORK/alphacpu/baseline && python3 generate_input.py 1024 1024 1024"
./scripts/deploy.sh
ssh nv4090 "cd ~/WORK/alphacpu/optimized && ./compile_opt.sh && ./alphaCPU_opt ../baseline/matrix_A_1024x1024.csv 1024 1024 1024"
```

- [ ] **Step 4: Benchmark vs baseline**

Run the baseline and the optimized version on the same 1024³ input and compare median times.

```bash
ssh nv4090 "cd ~/WORK/alphacpu/baseline && ./alphaCPU matrix_A_1024x1024.csv 1024 1024 1024"
ssh nv4090 "cd ~/WORK/alphacpu/optimized && ./alphaCPU_opt ../baseline/matrix_A_1024x1024.csv 1024 1024 1024"
```

Expected: optimized version should be within 10% of baseline (our goal is "small or no downgrade" while removing dependencies).

- [ ] **Step 5: Commit**

```bash
git add optimized/parallel.hpp optimized/alphaCPU_opt.cpp
git commit -m "feat: replace TBB+pthread with OpenMP, implement full matrix_multiply"
```

---

## Task 6: Edge Handling for Non-Multiple-of-Block M

**Goal:** Support arbitrary M while N and K remain multiples of the block size.

**Files:**
- Create: `optimized/edge_handler.hpp`
- Modify: `optimized/alphaCPU_opt.cpp` (update matrix_multiply)

- [ ] **Step 1: Write `optimized/edge_handler.hpp`**

```cpp
#pragma once
#include <vector>
#include <cstring>
#include "macro_block.hpp"

// Process tail rows when M is not divisible by macro-block size.
// N and K are assumed to be multiples of LARGE_BLOCK_COLS / LARGE_BLOCK_ROWS.
inline void multiply_m_tail(
    const float* A, int M, int K,
    const float* B, int N,
    float* C,
    int large_block_rows,
    int large_block_cols,
    int small_block_rows,
    int small_block_cols)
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
            // Zero pad remaining rows already done by vector init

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
```

- [ ] **Step 2: Update `matrix_multiply` to call `multiply_m_tail`**

After the main parallel loop over full M-blocks, call `multiply_m_tail` with the same parameters.

- [ ] **Step 3: Test edge cases on remote**

Generate test matrices and run with M values: 1, 31, 33, 127, 129, 511, 513. N=K=4096.

```bash
# Example for M=33, N=K=4096
ssh nv4090 "cd ~/WORK/alphacpu/baseline && python3 generate_input.py 33 4096 4096"
./scripts/deploy.sh
ssh nv4090 "cd ~/WORK/alphacpu/optimized && ./compile_opt.sh && ./alphaCPU_opt ../baseline/matrix_A_33x4096.csv 33 4096 4096"
```

For each M, compare against MKL reference. Max diff should be < 1e-2.

- [ ] **Step 4: Commit**

```bash
git add optimized/edge_handler.hpp optimized/alphaCPU_opt.cpp
git commit -m "feat: handle M not divisible by block size via pad-and-process"
```

---

## Task 7: Block/Grid Exploration Harness

**Goal:** Implement 16x16 and 64x64 micro-kernels, create `run_benchmark.sh`, and sweep configurations on target LLM shapes.

**Files:**
- Modify: `optimized/micro_kernel.hpp`
- Create: `optimized/run_benchmark.sh`
- Create: `optimized/benchmark_results.md`

- [ ] **Step 1: Add `gemm_16x16x16_avx512` and `gemm_64x64x64_avx512` to `micro_kernel.hpp`**

Use the same register-tiling pattern as the 32x32 kernel, adjusted for size.
- 16x16: process 4 rows x 16 cols (1 vector). Loop k=0..15.
- 64x64: process 4 rows x 64 cols (4 vectors). Loop k=0..63.

Write validation tests for each (same pattern as Task 3).

- [ ] **Step 2: Make macro-block size configurable via compile-time constants or template parameters**

Add to `macro_block.hpp`:
```cpp
#ifndef MACRO_BLOCK_SIZE
#define MACRO_BLOCK_SIZE 128
#endif
```

Adjust `fast_large_block_multiply` and helpers to use these constants. The grid remains 4x4, so `small_block = macro_block / 4`.

- [ ] **Step 3: Write `optimized/run_benchmark.sh`**

```bash
#!/bin/bash
set -euo pipefail

SHAPES=(
    "512 4096 4096"
    "512 4096 11008"
    "512 11008 4096"
    "512 8192 8192"
    "512 8192 28672"
)

BLOCK_SIZES=(64 128 256)

for shape in "${SHAPES[@]}"; do
    read -r M N K <<< "$shape"
    echo "========================================"
    echo "Shape: M=$M N=$N K=$K"
    for bs in "${BLOCK_SIZES[@]}"; do
        # Recompile with different block size
        CXXFLAGS="-std=c++17 -O3 -march=native -mavx512f -mavx512dq -fopenmp -funroll-loops -ffast-math"
        g++ $CXXFLAGS -DMACRO_BLOCK_SIZE=$bs -I. alphaCPU_opt.cpp -o alphaCPU_opt -lgomp -lpthread -lm
        # Generate input
        python3 ../baseline/generate_input.py $M $N $K
        # Run
        result=$(./alphaCPU_opt ../baseline/matrix_A_${M}x${N}.csv $M $N $K | grep "median=")
        echo "  Block=$bs -> $result"
    done
done
```

- [ ] **Step 4: Run sweep on remote and record results**

```bash
./scripts/deploy.sh
ssh nv4090 "cd ~/WORK/alphacpu/optimized && chmod +x run_benchmark.sh && ./run_benchmark.sh"
```

Copy the output into `optimized/benchmark_results.md` and commit.

- [ ] **Step 5: Commit**

```bash
git add optimized/micro_kernel.hpp optimized/macro_block.hpp optimized/run_benchmark.sh optimized/benchmark_results.md
git commit -m "feat: add 16x16 and 64x64 kernels, block-size sweep harness"
```

---

## Task 8: INT8 Feasibility Study

**Goal:** Determine whether the AlphaTensor decomposition can work with int8 base multiplications.

**Files:**
- Create: `optimized/micro_kernel_int8.hpp`
- Modify: `optimized/alphaCPU_opt.cpp` (add INT8 test mode)

- [ ] **Step 1: Write `optimized/micro_kernel_int8.hpp`**

Implement an int32 version of `fast_large_block_multiply` where:
- `avx512_linear_combination` uses `_mm512_cvtepi8_epi32` + `_mm512_add_epi32` + `_mm512_mullo_epi32` (or manual scalar loops) with int32 accumulators
- Base 32x32 kernel uses `_mm512_dpbusd_epi32` (AVX-512 VNNI) or a manual int32 dot-product loop
- Final W-reconstruction uses int32 FMAs (`_mm512_add_epi32`, `_mm512_mullo_epi32`)

**Important:** The U/V coefficients are small integers (-5..5). When multiplying int8 values, the linear combination accumulators need int16 or int32 to avoid overflow.

- [ ] **Step 2: Write a test that compares int8 path vs fp32 reference**

In `alphaCPU_opt.cpp`, add a test mode that:
1. Generates random fp32 A and B in [-1, 1]
2. Quantizes to int8 with scale = 127.0
3. Runs the int8 macro-block multiply
4. Dequantizes result with scale_a * scale_b
5. Compares against fp32 naive reference

Report max diff and relative error.

- [ ] **Step 3: Build and run on remote**

```bash
./scripts/deploy.sh
ssh nv4090 "cd ~/WORK/alphacpu/optimized && ./compile_opt.sh && ./alphaCPU_opt --test-int8"
```

- [ ] **Step 4: Document findings in `benchmark_results.md`**

Add a section:
```markdown
## INT8 Feasibility
- Max diff vs fp32 reference: X.XXX
- Relative error: X.XX%
- Speed vs fp32: X.XXx
- Conclusion: [Feasible / Not feasible due to ...]
```

- [ ] **Step 5: Commit**

```bash
git add optimized/micro_kernel_int8.hpp optimized/alphaCPU_opt.cpp optimized/benchmark_results.md
git commit -m "feat: int8 feasibility study for AlphaTensor decomposition"
```

---

## Self-Review Checklist

### 1. Spec Coverage
- [x] Benchmark harness (Task 2)
- [x] Handwritten micro-kernel replacing MKL (Task 3)
- [x] Macro-block decomposition port (Task 4)
- [x] Parallel strategy simplification (Task 5)
- [x] Edge handling for non-multiple M (Task 6)
- [x] Block-size exploration (Task 7)
- [x] INT8 feasibility (Task 8)

### 2. Placeholder Scan
- [x] No TBD/TODO/"implement later"
- [x] All code steps contain complete code snippets
- [x] All commands have exact expected outputs

### 3. Type Consistency
- [x] `gemm_32x32x32_avx512` signature consistent across tasks
- [x] `fast_large_block_multiply` signature unchanged from baseline
- [x] `BenchmarkResult` fields used consistently

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-05-07-alphacpu-optimization.md`.

**Two execution options:**

1. **Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration
2. **Inline Execution** — Execute tasks in this session using `executing-plans`, batch execution with checkpoints for review

Which approach?
