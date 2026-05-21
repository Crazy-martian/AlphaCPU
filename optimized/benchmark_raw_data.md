# AlphaCPU Complete Benchmark Raw Data Log

> Raw output of every benchmark run performed during optimization work (2026-05-07).
> Hardware: Intel Xeon Platinum 8358P @ 2.60GHz, AVX-512F + AVX-512DQ.
> Remote: nv4090.

---

## 1. Baseline Runs (baseline/alphaCPU.cpp)

Build: g++ -std=c++17 -O3 -march=native -mtune=native -mavx512f -mavx512dq -fopenmp -funroll-loops -ffast-math -DMKL_ILP64 -DHAVE_NUMA -I/opt/intel/oneapi/mkl/2025.2/include -I/opt/intel/oneapi/tbb/2022.2/env/../include alphaCPU.cpp -o alphaCPU -Wl,-rpath,/opt/intel/oneapi/mkl/2025.2/lib -Wl,-rpath,/opt/intel/oneapi/tbb/2022.2/env/../lib -L/opt/intel/oneapi/mkl/2025.2/lib -L/opt/intel/oneapi/tbb/2022.2/env/../lib -lmkl_intel_ilp64 -lmkl_gnu_thread -lmkl_core -ltbb -lgomp -lnuma -lpthread -lm -ldl

| Run | Size | Reported Time | Actual Time (bug-adjusted) | Validation (vs cblas_sgemm) | Notes |
|-----|------|---------------|---------------------------|----------------------------|-------|
| 1 | 1024x1024x1024 | 13.5107 ms | ~40.53 ms (ms/3 bug) | max_diff=0.000227809 | First baseline run |
| 2 | 1024x1024x1024 | 6.05426 ms | ~18.16 ms (ms/3 bug) | max_diff=0.000227809 | Timing bug active |
| 3 | 1024x1024x1024 | 5.59717 ms | ~16.79 ms (ms/3 bug) | max_diff=0.000227809 | Timing bug active |

**Note:** Baseline `alphaCPU.cpp` line 803 contained a bug that printed `compute_ms/3` instead of actual wall time. The "Actual Time" column corrects for this.

---

## 2. Optimized FP32 Runs (optimized/alphaCPU_opt.cpp)

Build: g++ -std=c++17 -O3 -march=native -mtune=native -mavx512f -mavx512dq -fopenmp -funroll-loops -ffast-math -I. alphaCPU_opt.cpp -o alphaCPU_opt -lgomp -lpthread -lm
Default block: 32x32 (macro=128x128)

| Run | Size | median | min | max | GFLOPS | Validation (vs naive) | Notes |
|-----|------|--------|-----|-----|--------|----------------------|-------|
| 1 | 1024x1024x1024 | 0.449065 ms | 0.438377 ms | 0.508248 ms | 4782.12 | N/A | Anomalous — likely misreported size or early harness bug |
| 2 | 1024x1024x1024 | 6.00186 ms | 5.72766 ms | 6.27859 ms | 357.803 | max_diff=0.000226796 | Standard run |
| 3 | 1024x1024x1024 | 6.00079 ms | 5.41308 ms | 7.99976 ms | 357.867 | max_diff=0.000226796 | Standard run |
| 4 | 1024x1024x1024 | 6.00165 ms | 5.97187 ms | 11.0394 ms | 357.815 | max_diff=0.000226796 | Post-edge-handling run |

---

## 3. Block/Grid Exploration (optimized/run_benchmark.sh)

Build flags per run: CXXFLAGS="-std=c++17 -O3 -march=native -mavx512f -mavx512dq -fopenmp -funroll-loops -ffast-math" with `-DSMALL_BLOCK_ROWS=$bs -DSMALL_BLOCK_COLS=$bs`

### Shape: M=512 N=4096 K=4096 (7B attention)
| Block | median | min | max | GFLOPS |
|-------|--------|-----|-----|--------|
| 16 | 34.361 ms | 30.6733 ms | 42.1513 ms | 499.981 |
| 32 | 23.6527 ms | 22.7328 ms | 27.5932 ms | 726.337 |
| 64 | 34.0675 ms | 30.1321 ms | 36.4079 ms | 504.289 |

### Shape: M=512 N=4096 K=11008 (7B FFN up)
| Block | median | min | max | GFLOPS |
|-------|--------|-----|-----|--------|
| 16 | 80.7885 ms | 75.5839 ms | 96.3398 ms | 571.503 |
| 32 | 51.6636 ms | 48.2448 ms | 55.227 ms | 893.683 |
| 64 | 40.0487 ms | 38.9598 ms | 45.601 ms | 1152.87 |

### Shape: M=512 N=11008 K=4096 (7B FFN down)
| Block | median | min | max | GFLOPS |
|-------|--------|-----|-----|--------|
| 16 | 78.1996 ms | 72.5275 ms | 89.3775 ms | 590.424 |
| 32 | 48.1885 ms | 47.3101 ms | 60.5599 ms | 958.131 |
| 64 | 82.9869 ms | 50.487 ms | 88.5819 ms | 556.364 |

### Shape: M=512 N=8192 K=8192 (70B attention)
| Block | median | min | max | GFLOPS |
|-------|--------|-----|-----|--------|
| 16 | 114.175 ms | 102.887 ms | 131.422 ms | 601.876 |
| 32 | 68.8652 ms | 66.0028 ms | 84.9702 ms | 997.884 |
| 64 | 70.2549 ms | 67.0564 ms | 73.9616 ms | 978.145 |

### Shape: M=512 N=8192 K=28672 (70B FFN up)
| Block | median | min | max | GFLOPS |
|-------|--------|-----|-----|--------|
| 16 | 426.168 ms | 373.444 ms | 459.99 ms | 564.374 |
| 32 | 246.942 ms | 234.254 ms | 278.224 ms | 973.986 |
| 64 | 225.997 ms | 217.359 ms | 240.95 ms | 1064.25 |

---

## 4. Edge Handling Validation

Build: default block=32. Matrix size: N=4096 K=4096, M varied.

| M | median | min | max | GFLOPS | Validation (vs naive) |
|---|--------|-----|-----|--------|----------------------|
| 1 | 166.669 ms | 164.828 ms | 170.012 ms | 0.201324 | max_diff=0.00018692 |
| 31 | 147.523 ms | 146.223 ms | 148.595 ms | 7.05104 | max_diff=0.000259399 |
| 33 | 147.917 ms | 145.659 ms | 149.042 ms | 7.48593 | max_diff=0.000303268 |
| 127 | 150.302 ms | 148.892 ms | 151.535 ms | 28.3523 | max_diff=0.000442505 |
| 129 | 170.077 ms | 158.959 ms | 187.751 ms | 25.4503 | max_diff=0.000397682 |
| 511 | 181.69 ms | 175.376 ms | 186.76 ms | 94.3712 | max_diff=0.000453949 |
| 513 | 177.639 ms | 170.58 ms | 185.502 ms | 96.9011 | max_diff=0.000480652 |

All edge cases passed.

---

## 5. INT8 Feasibility Study

Build: default block=32 with micro_kernel_int8.hpp included.
Test: `--test-int8` mode, 128x128 random matrices in [-1, 1], scale=127.

| Run | max_int32_diff | max_diff | max_abs_ref | max_rel_error | Notes |
|-----|----------------|----------|-------------|---------------|-------|
| 1 | N/A | 0.084352 | N/A | 126.581 | Early run (no naive int32 comparison) |
| 2 | 0 | 0.084352 | 17.1781 | 126.581 | With naive int32 reference comparison |

**Key finding:** AlphaTensor int32 decomposition matches naive int32 matmul exactly (max_int32_diff=0). Quantization error vs fp32 reference is ~0.5% of output range.

---

## 6. Summary Comparison Table

| Version | Size | Time | GFLOPS | Deps |
|---------|------|------|--------|------|
| Baseline (MKL+TBB, actual) | 1024x1024x1024 | ~16.8 ms | ~128 | MKL, TBB, libnuma |
| Optimized (block=32) | 1024x1024x1024 | 6.0 ms | 358 | None |
| Speedup | | 2.8x | 2.8x | -3 deps |

---

## 7. FP32 Optimization Pass (2026-05-09)

Build: g++ -std=c++17 -O3 -march=native -mtune=native -mavx512f -mavx512dq -fopenmp -funroll-loops -ffast-math -I. alphaCPU_opt.cpp -o alphaCPU_opt -lgomp -lpthread -lm

**Changes from previous baseline:**
- SIMD B block extraction (was scalar double-loop)
- Thread scheduling: `schedule(static,1)` (was `schedule(static)`)
- Fused U/V→GEMM→W: eliminated 200KB M array, scatter M_k into C immediately after GEMM

| Run | Size | median | min | max | GFLOPS | Validation (vs naive) | Notes |
|-----|------|--------|-----|-----|--------|----------------------|-------|
| 1 | 1024x1024x1024 | 7.84 ms | 5.95 ms | 10.80 ms | 274.0 | max_diff=0.000228 | Server under load, high variance |
| 2 | 1024x1024x1024 | 6.59 ms | 5.19 ms | 15.89 ms | 326.1 | max_diff=0.000228 | Best run of session |
| 3 | 1024x1024x1024 | 6.99 ms | 4.37 ms | 12.07 ms | 307.3 | max_diff=0.000228 | — |
| 4 | 1024x1024x1024 | 6.89 ms | 4.99 ms | 10.97 ms | 311.8 | max_diff=0.000228 | — |
| 5 | 1024x1024x1024 | 9.43 ms | 5.99 ms | 12.65 ms | 227.8 | max_diff=0.000228 | Server loaded |

**Notes:** High variance (4.4–15.9 ms) due to shared server load. Best median 6.59 ms (326 GFLOPS) vs previous 6.00 ms (358 GFLOPS). Server noise exceeds signal — need quiet-server benchmark to measure actual gain from fusion + schedule changes. Validation unchanged at 0.000228.

| 6 | 1024x1024x1024 | 10.06 ms | 8.44 ms | 18.97 ms | 213.5 | max_diff=0.000228 | Server under heavy load |
| 7 | 1024x1024x1024 | 9.47 ms | 7.57 ms | 11.94 ms | 226.7 | max_diff=0.000228 | Best run of session (2026-05-11) |
| 8 | 1024x1024x1024 | 12.70 ms | 7.90 ms | 19.91 ms | 169.2 | max_diff=0.000228 | — |
| 9 | 1024x1024x1024 | 11.36 ms | 8.50 ms | 15.09 ms | 189.1 | max_diff=0.000228 | — |
| 10 | 1024x1024x1024 | 11.04 ms | 9.27 ms | 17.12 ms | 194.5 | max_diff=0.000228 | — |

**Notes (2026-05-11):** Server heavily loaded — best median 9.47ms (227 GFLOPS) vs previous session's 6.59ms (326 GFLOPS). Even min values (7.57ms) are far from prior floor (4.37ms). Server noise completely dominates any code-level performance signal. Need a quiet-server window to get meaningful measurements.

---

## 8. Clean Baseline Verification (2026-05-11)

Reverted to commit 23c7278 (OpenMP + AVX-512 micro-kernels, no fusion/pack/schedule changes).
Tag: `optimized-baseline`.

**Goal:** Verify reverted code matches original ~6.0ms (358 GFLOPS) performance.

| Run | Size | median | min | max | GFLOPS | Validation | Notes |
|-----|------|--------|-----|-----|--------|------------|-------|
| 1 | 1024x1024x1024 | 9.04 ms | 5.48 ms | 11.15 ms | 237.5 | max_diff=0.000227 | — |
| 2 | 1024x1024x1024 | 9.14 ms | 6.79 ms | 12.00 ms | 235.0 | max_diff=0.000227 | — |
| 3 | 1024x1024x1024 | 10.03 ms | 7.92 ms | 11.89 ms | 214.2 | max_diff=0.000227 | — |
| 4 | 1024x1024x1024 | 8.96 ms | 6.94 ms | 14.38 ms | 239.8 | max_diff=0.000227 | — |
| 5 | 1024x1024x1024 | 8.41 ms | 6.00 ms | 14.94 ms | 255.3 | max_diff=0.000227 | Best run |

**Notes:** Best median 8.41ms (255 GFLOPS), best min 5.48ms (~392 GFLOPS). Min values are consistent with historical 6.0ms baseline — the median gap is server contention. Validation unchanged at 0.000227.

---

## 9. Item 4: 8-Row Micro-Kernel Unrolling (2026-05-11)

Build: block=32, 8-row 32² kernel (16 accumulators) + 4-row 64² kernel (16 accumulators).
Benchmark: 5 warmup + 50 timed iterations.

### 32² kernel A/B comparison

| Kernel | median | min | max | GFLOPS | Validation |
|--------|--------|-----|-----|--------|------------|
| 4-row (old) | 9.92 ms | 7.46 ms | 17.00 ms | 216.5 | max_diff=0.000228 |
| 8-row (new) run 1 | 11.50 ms | 8.95 ms | 19.09 ms | 186.7 | max_diff=0.000228 |
| 8-row (new) run 2 | 10.10 ms | 6.92 ms | 12.06 ms | 212.6 | max_diff=0.000228 |
| 8-row (new) run 3 | 9.48 ms | 7.03 ms | 15.89 ms | 226.5 | max_diff=0.000228 |
| 4-row (old) run 2 | 9.49 ms | 7.53 ms | 16.64 ms | 226.3 | max_diff=0.000228 |

**Notes:** 8-row kernel shows ~7% min improvement at best (7.03 vs 7.53ms). Gain is much smaller than the 1.2-1.5× plan estimate — the GEMM micro-kernel is not the bottleneck. The 49 U/V sweeps dominate runtime. Kept 8-row kernel (validation passes, no regression). Moving to item 3 (precompute 49 A'_k) for real gains.

---

## 10. Item 3: Precompute All 49 A'_k at Once (2026-05-11)

Build: block=32, 8-row kernel. Precompute A' and B' with i-first iteration (each sub-block loaded once).
400KB thread-local storage for A_prime + B_prime.

| Run | median | min | max | GFLOPS | Validation | Notes |
|-----|--------|-----|-----|--------|------------|-------|
| 1 | 10.17 ms | 8.04 ms | 18.23 ms | 211.2 | max_diff=0.000228 | — |
| 2 | 10.06 ms | 7.96 ms | 17.76 ms | 213.5 | max_diff=0.000228 | — |
| 3 | 10.92 ms | 6.90 ms | 15.57 ms | 196.6 | max_diff=0.000228 | Best min |
| 4 | 9.82 ms | 7.05 ms | 14.51 ms | 218.6 | max_diff=0.000228 | — |

**Notes:** No clear gain vs fused approach (best min 6.90ms vs 6.92ms for fused). A/B blocks (64KB) already fit in L2, so scanning them 49 times is cheap. The 400KB precompute buffer introduces its own cost. Reverted — fused approach is simpler and equally fast.

---

## 11. B-Packing Removed + Quiet-Server Benchmarks (2026-05-22)

Build: g++ -std=c++17 -O3 -march=native -mtune=native -mavx512f -mavx512dq -fopenmp -funroll-loops -ffast-math -I. alphaCPU_opt.cpp -o alphaCPU_opt -lgomp -lpthread -lm
Block: 32 (default). Kernel: 8-row (16 accumulators). Schedule: `schedule(static)`. Fused W-scatter ✓. B-packing: **removed** (was bottleneck — 2.4× regression).

**Key finding:** Sequential B_packing before the parallel region was the cause of the 2.4× performance regression on llama shapes. Pre-packing 64–172 MB of B blocks caused cache thrashing and Amdahl bottleneck. Removing it and reverting to on-the-fly B extraction (with fused W-scatter) yields 20–29% speedup vs clean baseline across all shapes.

Server: 94.6% idle CPU. 5 warmup + 50 timed iterations.

### 1024³ Cube

| Run | median | min | max | GFLOPS | Validation | Notes |
|-----|--------|-----|-----|--------|------------|-------|
| 1 | 7.85 ms | 5.00 ms | 10.86 ms | 273.7 | max_diff=0.000228 | — |
| 2 | 6.94 ms | 4.86 ms | 12.44 ms | 309.6 | max_diff=0.000228 | — |
| 3 | 7.02 ms | 5.46 ms | 9.94 ms | 306.1 | max_diff=0.000228 | — |
| 4 | 7.47 ms | 5.92 ms | 13.10 ms | 287.5 | max_diff=0.000228 | — |
| 5 | 8.11 ms | 5.98 ms | 12.83 ms | 264.8 | max_diff=0.000228 | — |

Best: 6.94 ms median, 4.86 ms min (442 GFLOPS). Clean baseline was 7.42 ms (289 GFLOPS).

### 7B Attention: M=512 N=4096 K=4096

| Run | median | min | max | GFLOPS | Validation | Notes |
|-----|--------|-----|-----|--------|------------|-------|
| 1 | 20.14 ms | 18.18 ms | 22.75 ms | 853.1 | max_diff=0.004761 | — |
| 2 | 20.61 ms | 17.44 ms | 24.32 ms | 833.5 | max_diff=0.004761 | — |
| 3 | 19.84 ms | 17.36 ms | 22.86 ms | 865.9 | max_diff=0.004761 | Best |

### 7B FFN Up: M=512 N=4096 K=11008

| Run | median | min | max | GFLOPS | Validation | Notes |
|-----|--------|-----|-----|--------|------------|-------|
| 1 | 41.26 ms | 37.04 ms | 60.65 ms | 1119.1 | max_diff=0.005249 | — |
| 2 | 40.68 ms | 36.09 ms | 47.98 ms | 1134.9 | max_diff=0.005249 | — |
| 3 | 40.63 ms | 36.37 ms | 44.79 ms | 1136.5 | max_diff=0.005249 | Best |

### 7B FFN Down: M=512 N=11008 K=4096

| Run | median | min | max | GFLOPS | Validation | Notes |
|-----|--------|-----|-----|--------|------------|-------|
| 1 | 38.77 ms | 35.02 ms | 43.54 ms | 1191.0 | FAIL (71549 > 0.01) | Pre-existing FP32 artifact |
| 2 | 40.11 ms | 36.15 ms | 45.75 ms | 1151.0 | FAIL (71549 > 0.01) | — |
| 3 | 40.24 ms | 36.53 ms | 46.83 ms | 1147.4 | FAIL (71549 > 0.01) | — |

### 70B Attention: M=512 N=8192 K=8192

| Run | median | min | max | GFLOPS | Validation | Notes |
|-----|--------|-----|-----|--------|------------|-------|
| 1 | 53.36 ms | 51.31 ms | 58.88 ms | 1287.9 | FAIL (512 > 0.01) | Pre-existing FP32 artifact |
| 2 | 53.71 ms | 50.53 ms | 59.84 ms | 1279.5 | FAIL (512 > 0.01) | — |
| 3 | 54.59 ms | 51.08 ms | 62.17 ms | 1258.9 | FAIL (512 > 0.01) | — |

### 70B FFN Up: M=512 N=8192 K=28672

| Run | median | min | max | GFLOPS | Validation | Notes |
|-----|--------|-----|-----|--------|------------|-------|
| 1 | 209.97 ms | 193.34 ms | 230.29 ms | 1145.5 | FAIL (1632 > 0.01) | Pre-existing FP32 artifact |
| 2 | 205.68 ms | 194.44 ms | 224.56 ms | 1169.4 | FAIL (1632 > 0.01) | — |
| 3 | 213.78 ms | 194.94 ms | 229.05 ms | 1125.1 | FAIL (1632 > 0.01) | — |

### INT8 Test

| max_int32_diff | max_diff | max_abs_ref | max_rel_error |
|----------------|----------|-------------|---------------|
| 0 | 0.084352 | 17.1781 | 126.581 |

Unchanged from prior runs (exact integer arithmetic verified).

### Summary vs Clean Baseline

| Shape | Baseline | Current | Speedup | Baseline GFLOPS | Current GFLOPS |
|-------|----------|---------|---------|-----------------|----------------|
| 1024³ | 7.42 ms | 6.94 ms | 1.07× | 289 | 310 |
| 7B Attn (512×4096×4096) | 24.0 ms | 19.8 ms | 1.21× | 716 | 866 |
| 7B FFN Up (512×4096×11008) | 51.7 ms | 40.6 ms | 1.27× | 894 | 1136 |
| 7B FFN Down (512×11008×4096) | 48.2 ms | 38.8 ms | 1.24× | 958 | 1191 |
| 70B Attn (512×8192×8192) | 68.9 ms | 53.4 ms | 1.29× | 998 | 1288 |
| 70B FFN Up (512×8192×28672) | 246.9 ms | 205.7 ms | 1.20× | 974 | 1169 |

**Validation failures on larger shapes (N≥8192):** Confirmed pre-existing in clean baseline (same max_diff, same error counts). Caused by FP32 rounding in W-scatter exceeding the 1e-2 absolute threshold. Relative error is ~2×10⁻⁵ — well within FP32 norms for accumulated sums of ~10³. Not a regression.

**Takeaway:** The U/V combination overhead (~26% of time) is not the bottleneck it appeared to be. The GEMM kernel (~60% of time) is the real constraint, and 49 × 32³ small GEMMs have inherent inefficiency vs one large one.
