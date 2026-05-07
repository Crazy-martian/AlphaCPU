# AlphaCPU Optimization Design

## Goal
Evolve the AlphaTensor-based fast matrix multiplication from a dependency-heavy research prototype into a clean, benchmarkable, portable implementation while preserving the core 49-multiplication AlphaTensor decomposition. The ultimate target is deployment in llama.cpp.

## Constraints
- `baseline/alphaCPU.cpp` must remain unchanged.
- All new code lives in `optimized/`.
- The AlphaTensor U/V/W decomposition and 49->16 reconstruction logic are preserved.
- Remote testing happens autonomously on `nv4090` (Intel Xeon Platinum 8358P).

---

## 1. Architecture Overview

```
optimized/
  alphaCPU_opt.cpp      # CLI entry point (mirrors baseline interface)
  micro_kernel.hpp      # Handwritten AVX-512 base GEMM (replaces MKL cblas_sgemm)
  macro_block.hpp       # AlphaTensor 49x decomposition (U/V/W + fast_large_block_multiply)
  parallel.hpp          # OpenMP threading abstraction (replaces TBB + pthread)
  benchmark.hpp         # Reproducible timing harness
  edge_handler.hpp      # Tail processing for M not divisible by block size
  compile_opt.sh        # Build script without MKL/TBB
  run_benchmark.sh      # Sweep script for block-size exploration
```

**Design principle:** Only the *execution substrate* changes. The algorithmic core (U, V, W coefficient matrices and 49->16 reconstruction) is preserved exactly.

---

## 2. Phase 1 — Benchmarking Harness + Handwritten Micro-kernel

### 2.1 Benchmarking Harness (`benchmark.hpp`)

Standalone utility with zero external dependencies:
- **Warmup:** 3 untimed iterations
- **Timed runs:** 20 iterations (configurable)
- **Statistics:** median, min, max, mean, stddev
- **GFLOPS:** `(2 * M * N * K) / (median_ms * 1e6)`
- **Reference comparison:** Optionally run MKL `cblas_sgemm` once and report speedup vs AlphaCPU and max element-wise diff
- **Output:** Structured space-separated or JSON for `run_benchmark.sh` parsing

### 2.2 Handwritten AVX-512 Micro-kernel (`micro_kernel.hpp`)

Replaces the single-threaded `cblas_sgemm(..., 32, 32, 32)` call inside `fast_large_block_multiply`.

**Design:** Register-tiled kernel:
- Process 32x32 output in vertical strips of 4 rows x 32 columns
- For each strip, keep 8 `__m512` registers as C accumulators (4 rows x 2 column-vectors of 16 floats)
- Iterate `k` from 0 to 31:
  - Load 32 B-elements for this `k` into 2 registers
  - For each of 4 rows, broadcast the A-element and FMA into C registers
- Store results

This uses ~10 AVX-512 registers, well within the 32-register limit, avoiding spills.

**Interface:**
```cpp
void gemm_32x32x32_avx512(
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    bool accumulate);  // true: C += A*B; false: C = A*B
```

**Validation:** Self-test on startup comparing 1000 random 32x32x32 cases against MKL `cblas_sgemm` with tolerance 1e-4 (behind a flag).

---

## 3. Phase 2 — Parallel Strategy Simplification

### Removed
- `tbb::parallel_for`, `tbb::blocked_range2d`, `tbb::affinity_partitioner`
- `tbb::task_arena`, `tbb::global_control`
- `pthread_setaffinity_np` manual core pinning
- `CPUTopology`, NUMA `numa_set_preferred`, `numa_set_interleave_mask`
- Atomic `thread_counter` for thread ID assignment

### New
Single OpenMP pragma:
```cpp
#pragma omp parallel for collapse(2) schedule(static)
for (int i = 0; i < large_blocks_M; ++i) {
    for (int j = 0; j < large_blocks_N; ++j) {
        // thread_local workspaces remain valid
        // each (i,j) tile processed independently
    }
}
```

**Rationale:**
- `collapse(2)` turns 2D tile grid into 1D iteration space for even distribution
- `schedule(static)` gives each thread a fixed contiguous chunk; on repeated calls with same dimensions, same thread gets same tiles, achieving cache-locality benefit of `affinity_partitioner` with zero code complexity
- `thread_local` workspace buffers survive across parallel regions because OpenMP threads are pooled

**Affinity:** Handled via environment variables instead of code:
```bash
export OMP_PROC_BIND=close
export OMP_PLACES=cores
```

**Dependencies dropped:** `libtbb`, `libnuma`, `<pthread.h>` affinity calls, all TBB headers.

---

## 4. Phase 3 — Block/Grid Exploration

### Exploration Space
Keep the 4x4 sub-block grid (required by the fixed U/V/W coefficient matrices). Vary the sub-block size, which proportionally changes the macro-block size:
- 64x64 macro = 16x16 micro + 4x4 grid
- 128x128 macro = 32x32 micro + 4x4 grid (current)
- 256x256 macro = 64x64 micro + 4x4 grid

The micro-kernel must be implemented for each size (16x16, 32x32, 64x64).

### Benchmarking Protocol
`run_benchmark.sh` sweeps the 3 configurations on target shapes:
- 512 x 4096 x 4096 (llama-2-7b attention)
- 512 x 4096 x 11008 (llama-2-7b FFN up)
- 512 x 11008 x 4096 (llama-2-7b FFN down)
- 512 x 8192 x 8192 (llama-2-70b attention)
- 512 x 8192 x 28672 (llama-2-70b FFN up)

Reports median GFLOPS and relative speedup vs 128x128 baseline. Winning configuration becomes the default.

---

## 5. Phase 4 — Edge Handling for Non-Multiple-of-Block Sizes

### Observation
For target LLM models, N and K are always multiples of 128 (and therefore of 64/128/256). Only M (batch/sequence dimension, up to 512) can be non-multiple.

### Strategy: "Full blocks + padded tail"
1. Compute `full_M_blocks = M / MACRO_BLOCK_ROWS` and `tail_M_rows = M % MACRO_BLOCK_ROWS`.
2. Main parallel loop runs over `[0, full_M_blocks)` for full macro-block rows.
3. If `tail_M_rows > 0`:
   - Pad A-slice up to `MACRO_BLOCK_ROWS` rows with zeros
   - Run normal `fast_large_block_multiply` on padded block
   - Copy only valid `tail_M_rows` to output C

Padding cost is negligible (at most 127 rows x K cols, amortized over whole computation).

### Interface
`matrix_multiply()` accepts any positive M, N, K. It asserts only that N and K are multiples of the chosen block size (true for target models). M can be any positive integer.

---

## 6. Phase 5 — INT8 Feasibility Study

### Context
llama.cpp deploys quantized models. The question is whether the AlphaTensor 49x decomposition works when base multiplications are int8 dot-products.

### Key Challenges
1. **Linear combination overflow:** U/V coefficients (up to 5) multiply int8 values and sum 16 terms. Max intermediate: 16 x 5 x 127 = 10160. Requires **int16 or int32 accumulators** for U/V linear combinations.
2. **Base multiplication:** 32x32x32 base multiplications use AVX-512 VNNI `_mm512_dpbusd_epi32` or similar, accumulating into int32.
3. **Final reconstruction (W):** W coefficients multiply int32 M_k values and sum 49 terms. Stays in int32.
4. **Dequantization:** In ggml Q8_0, weights have per-block scales. The AlphaTensor decomposition is linear, so scales factor out: `result = scale_a * scale_b * decompress(multiply(quantize(A), quantize(B)))`.

### Feasibility Test Plan
1. Implement int32 version of `fast_large_block_multiply`:
   - `avx512_linear_combination` uses int16/int32 accumulators
   - Base 32x32 kernel uses `_mm512_dpbusd_epi32` or manual int32 dot-product
   - Final W-reconstruction uses int32 FMAs
2. Test on random int8 matrices with known fp32 reference
3. Measure accuracy (max diff after rescaling) and speed vs fp32

### Success Criteria
- Accuracy within ~1% of fp32 reference
- Speed >= 1.5x fp32 version
If met, proceed to ggml integration sketch. Otherwise, document blockers and maintain fp32 path.

---

## 7. Testing & Validation Strategy

### Correctness Layers
1. **Unit tests:** `micro_kernel.hpp` self-test against MKL for 1000 random 32x32 cases
2. **Integration tests:** Full `matrix_multiply` vs MKL reference for {128, 256, 512, 1024, 2048, 4096} dimensions
3. **Edge tests:** M in {1, 31, 32, 33, 127, 128, 129, 511, 512, 513} with N=K=4096
4. **Performance regression tests:** After each phase, benchmark and ensure no >5% regression vs previous phase

### Benchmark Cadence
- Run after every phase on remote Xeon
- Record results in `optimized/benchmark_results.md` (committed to git)
- On unexpected regression, revert and investigate before proceeding
