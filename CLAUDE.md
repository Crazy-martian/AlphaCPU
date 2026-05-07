# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build

Two build paths exist:

**Baseline** (preserved, MKL + TBB):
```bash
cd baseline
./compile.sh
```
Prerequisites: Intel oneAPI (MKL + TBB), g++, optionally `libnuma-dev`.

**Optimized** (OpenMP + handwritten AVX-512, no external deps):
```bash
cd optimized
./compile_opt.sh
```
Prerequisites: g++ with AVX-512 support only.

Both compile with `-O3 -march=native -mavx512f -mavx512dq`.

## Run

**Baseline:**
```bash
./alphaCPU <matrix_a_csv_path> <M> <N> <K>
```
- `M`, `N`, and `K` must be positive multiples of `128`.

**Optimized:**
```bash
./alphaCPU_opt <matrix_a_csv_path> <M> <N> <K>
```
- `N` and `K` must be multiples of the large block size (default 128).
- `M` can be any positive integer (edge handling pads tail rows).
- AVX-512 is required at runtime.
- `--test-int8` runs the INT8 feasibility self-test (128x128).

## Architecture

### Baseline (`baseline/alphaCPU.cpp`)

Single-precision matrix multiplier using the AlphaTensor-derived 49-multiplication formula for 128x128 blocks.

- **Macro blocking:** 128x128 large blocks, 4x4 grid of 32x32 sub-blocks.
- **Linear combinations (`U`, `V`, `W`):** AVX-512 FMA combines sub-blocks.
- **Base multiplication:** `cblas_sgemm` (MKL), single-threaded per block.
- **Outer parallelism:** TBB `parallel_for` with `blocked_range2d` and `affinity_partitioner`.
- **Hardware affinity:** `pthread_setaffinity_np` with NUMA-aware memory.
- **Memory layout:** `tbb::cache_aligned_allocator`, thread-local workspaces, explicit prefetch.

### Optimized (`optimized/alphaCPU_opt.cpp`)

Same AlphaTensor decomposition, rewritten for minimal dependencies and better performance.

- **Micro-kernels:** Handwritten AVX-512 FP32 GEMM kernels (16x16, 32x32, 64x64) with broadcast-FMA.
- **Macro blocking:** Configurable via `-DSMALL_BLOCK_ROWS={16,32,64}`. Default 32x32 (macro 128x128).
- **Parallelism:** OpenMP `collapse(2) schedule(static)` replaces TBB + pthread affinity.
- **Edge handling:** `multiply_m_tail` pads incomplete M rows to full block size, runs normal macro-block multiply, copies valid rows back.
- **Dependencies:** None beyond OpenMP and libm. No MKL, TBB, or NUMA.
- **Performance:** ~2.8x speedup vs baseline on 1024x1024x1024 (6.0 ms vs ~16.8 ms).
- **INT8 path:** Scalar feasibility study in `micro_kernel_int8.hpp`. Decomposition is exact in int32 arithmetic.

## Remote Development Workflow

The local WSL machine (Intel Core i7-13650HX) lacks AVX-512, so compilation and execution happen on a remote server (`nv4090`, Intel Xeon Platinum 8358P). The canonical repo stays local; the remote is treated as a build/run environment only.

**SSH access**
```bash
ssh nv4090   # Host alias defined in ~/.ssh/config
```

**Sync local changes to remote**
```bash
./scripts/deploy.sh
```
This uses `rsync` to push only changed files to `nv4090:~/WORK/alphacpu`. Unchanged files are skipped via delta comparison, so repeated syncs are fast. The `--delete` flag removes stale files on the remote that were deleted locally. Excludes: `.git`, generated binaries, CSVs, and cache files.

**Build and run remotely**
```bash
./scripts/run-remote.sh baseline/matrix_A_1024x1024.csv 1024 1024 1024
```
This compiles on the remote and executes `alphaCPU` with the given arguments.

## Benchmark Data Recording

**All future benchmark runs must be appended to `optimized/benchmark_raw_data.md`.**

When running any benchmark (baseline, optimized, block sweeps, edge cases, INT8 tests, etc.), record:
- Date, binary/script used, compile flags, and block size (if applicable)
- Matrix dimensions (M, N, K)
- Timing results (median, min, max ms)
- GFLOPS
- Validation result (max diff vs reference)
- Any anomalies or notes

Do not overwrite existing entries; append new runs to the relevant section.

## Current State & Next Steps

**Completed:**
- Baseline preserved; optimized path on `main`
- AVX-512 micro-kernels (16x16, 32x32, 64x64)
- Block-size exploration documented
- OpenMP parallelism, edge handling, benchmarking harness
- INT8 feasibility: exact integer arithmetic verified, scalar-only

**Pending / Next session ideas:**
- Vectorize INT8 path with AVX-512 int8/DP instructions for performance parity
- Explore AMX (Intel Advanced Matrix Extensions) for further speedup
- Dynamic block-size selection at runtime based on M/N/K shape
