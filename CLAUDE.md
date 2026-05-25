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

### How the 49-Multiplication Decomposition Works

The core algorithm in `fast_large_block_multiply` (both baseline and optimized) multiplies two 128×128 matrices using only 49 scalar multiplications between derived blocks, instead of the naive 64. The coefficient tables `U[49][16]`, `V[49][16]`, `W[16][49]` come from the DeepMind AlphaTensor paper (nature, 2022) and are frozen constants baked into `macro_block.hpp`.

**Block structure.** A 128×128 matrix is partitioned into a 4×4 grid of 32×32 sub-blocks. For standard block matrix multiplication, computing the 16 output sub-blocks would require 4³ = 64 multiplications of 32×32 sub-blocks (each output sub-block sums across 4 products: C_{i,j} = Σ A_{i,k} × B_{k,j}).

**Step 1 — Extract A and B sub-blocks (16 of each).** The 4×4 grid for A yields indices 0–15 in row-major order across rows of sub-blocks. Same for B. Each `A_blocks[i]` points into the original 128×128 A matrix at the stride offset for that sub-block position.

**Step 2 — Linear combinations with U and V to form 49 derived matrices.** For each k = 0..48:

```
A'_k[32×32]  = Σ_{i=0}^{15} U[k][i] × A_subblock_i    (pointwise, with block stride)
B'_k[32×32]  = Σ_{i=0}^{15} V[k][i] × B_subblock_i    (pointwise, with block stride)
M_k[32×32]   = A'_k × B'_k                              (32×32×32 GEMM)
```

The U/V coefficients are small integers (overwhelmingly -2,-1,0,1,2 with rare ±3,±5). The linear combination is implemented in `avx512_linear_combination_stride`: for each of the 16 sub-blocks whose coefficient is non-zero, it does an AVX-512 broadcast-FMA across all 32×32 elements, accumulating into a workspace. When the coefficient is 0, the sub-block is skipped entirely — the U/V tables are very sparse (roughly 75–80% zeros).

**Step 3 — 49 base multiplications.** Each `M_k` is a dense 32×32×32 GEMM, dispatched to the appropriate micro-kernel (`gemm_16x16x16_avx512`, `gemm_32x32x32_avx512`, or `gemm_64x64x64_avx512` depending on compile-time `SMALL_BLOCK_ROWS`). All 49 use the same kernel — the U/V combinations have already embedded the AlphaTensor-specific mixing into the input operands.

**Step 4 — Output reconstruction with W.** For each output sub-block i = 0..15:

```
C_subblock_i[32×32] = Σ_{k=0}^{48} W[i][k] × M_k[32×32]    (pointwise, no stride)
```

The W coefficients are also small integers with heavy sparsity. This is `avx512_linear_combination` operating over 49 blocks. The resulting 32×32 block is then accumulated into the correct position in the 128×128 output C.

**Why 49 works.** This is an instance of a bilinear rank decomposition. A naive 4×4 block multiply has rank 64 (the number of scalar products between A and B entries). The AlphaTensor search found a decomposition of rank 49 — a set of 49 triples (U[k], V[k], W[k]) such that for all A,B:

```
C_{i,j} = Σ_{r,c} A_{i,r} B_{c,j}
         = Σ_{k=0}^{48} W[k]_{i,j} × (Σ_r U[k]_r A_{i,r}) × (Σ_c V[k]_c B_{c,j})
```

Each triple contributes one 32×32×32 GEMM. The decomposition is **exact** — there is no approximation error from the rank reduction, only the usual floating-point rounding in the linear combinations and base multiplies. This is why the INT8 path (where all operations are int32-exact) achieves `max_int32_diff = 0`.

**Data flow summary:**
```
A[128×128] ──U[16 coeffs]──→ A'_k[32×32]  ┐
                                            ├── GEMM ──→ M_k[32×32] ──W[49 coeffs]──→ C_subblock_i[32×32] ┐
B[128×128] ──V[16 coeffs]──→ B'_k[32×32]  ┘      (×49)                                       (×16)          → C[128×128]
```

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
- Baseline preserved; optimized path on `main` (~2.8× vs baseline, 358 GFLOPS on 1024³)
- AVX-512 micro-kernels (16×16, 32×32, 64×64) with broadcast-FMA
- Block-size sweep across llama-2-7b representative shapes (16/32/64)
- OpenMP parallelism, edge handling, benchmarking harness
- INT8 feasibility: exact integer arithmetic verified (`max_int32_diff=0`)
- VNNI INT8 GEMM kernel written and verified, but AlphaTensor wrapper abandoned — intermediate quantization is fundamentally incompatible with the ill-conditioned W combination
- 49-multiplication algorithm documented in this file
- Model-aware block-size selection strategy designed (benchmark → analytical model → runtime dispatch)

**In progress:**
- FP32 kernel optimization to close the 13%→50%+ efficiency gap (see `optimized/OPTIMIZATION_PLAN.md`)

**Pending / Next session ideas:**
- Execute optimization plan: fuse U/V→GEMM→W (items 1-2), 8-row unrolling (item 4), pack B once (item 5)
- Storage format for llama.cpp integration: FP16 weights (2× bandwidth savings, lossless conversion) + FP32 AlphaTensor compute
- Dynamic block-size selection at runtime based on M/N/K shape
- NUMA-aware allocation (deferred; current Xeon is single-socket)
- Explore AMX (requires Sapphire Rapids or later hardware)

## llama.cpp Integration

The AlphaCPU GEMM kernels are integrated into llama.cpp as a fast-path injection into `ggml_compute_forward_mul_mat`. Not a separate backend — reuses llama.cpp's thread pool, graph scheduling, and F16 type system.

### Server layout

llama.cpp lives at `~/WORK/llama.cpp/` on nv4090 (same server as AlphaCPU dev). Key paths:

```
~/WORK/llama.cpp/
  ggml/src/ggml-cpu/alphacpu/
    alphacpu_kernels.hpp       # Micro-kernels + U/V/W tables + fast_large_block_multiply
    alphacpu_mul_mat.cpp       # Shape check, B pre-packing, thread-pool dispatch, edge handling
  ggml/src/ggml-cpu/ggml-cpu.c # Modified: #if GGML_USE_ALPHACPU fast path at line 1269
```

The canonical source for these integration files is `llama.cpp-integration/` in the AlphaCPU repo. Both files are copied verbatim into the llama.cpp tree (not symlinked).

### Building

llama.cpp uses CMake. Two build directories exist on nv4090:

```bash
# Stock llama.cpp (baseline, no AlphaCPU)
ssh nv4090 "cd ~/WORK/llama.cpp && cmake -B build_baseline \
  -DGGML_ALPHACPU=OFF -DGGML_CUDA=OFF -DGGML_AVX512=ON \
  -DGGML_ACCELERATE=ON -DCMAKE_BUILD_TYPE=Release"

# AlphaCPU-integrated
ssh nv4090 "cd ~/WORK/llama.cpp && cmake -B build_alphacpu \
  -DGGML_ALPHACPU=ON -DGGML_CUDA=OFF -DGGML_AVX512=ON \
  -DGGML_ACCELERATE=ON -DCMAKE_BUILD_TYPE=Release"
```

Build just the benchmark tool: `cmake --build <build_dir> -j$(nproc) --target llama-bench`

**Verification:** `nm -D build_alphacpu/bin/libggml-cpu.so | grep alphacpu` should show `alphacpu_can_handle` and `alphacpu_mul_mat_fast_path`. These must be absent from baseline.

### Available model

`/data/shazihan/WORK/models/gguf/pruned-llama-2-7b-wanda_owl-fp16.gguf` (12.55 GiB, LLaMA-2 7B FP16). Only attention projections (N=4096, K=4096) are 128-aligned and use the AlphaCPU fast path. FFN layers (11008) fall back to the default vec-dot path.

### Running e2e benchmarks

```bash
# Baseline (stock llama.cpp)
ssh nv4090 "cd ~/WORK/llama.cpp && LD_LIBRARY_PATH=build_baseline/bin \
  ./build_baseline/bin/llama-bench \
  -m /data/shazihan/WORK/models/gguf/pruned-llama-2-7b-wanda_owl-fp16.gguf \
  -p 512 -n 1 -t 32 -r 3 --no-warmup -o md"

# AlphaCPU
ssh nv4090 "cd ~/WORK/llama.cpp && LD_LIBRARY_PATH=build_alphacpu/bin \
  ./build_alphacpu/bin/llama-bench \
  -m /data/shazihan/WORK/models/gguf/pruned-llama-2-7b-wanda_owl-fp16.gguf \
  -p 512 -n 1 -t 32 -r 3 --no-warmup -o md"
```

### Known issues (2026-05-25)

**Critical: Single-entry B_packed cache kills performance.** `alphacpu_mul_mat.cpp` uses a single global `g_B_cache` entry keyed by `src0->data` pointer. A 7B model has 32 layers × 4 attention weight matrices = 128 unique weight tensors. Every `mul_mat` call causes a cache miss → `free()` + `aligned_alloc(64MB)` + F16→F32 repack, serialized on thread 0 while all other threads wait at the barrier. Per forward pass: 128 × 64MB = 8GB of alloc/free traffic.

**Current e2e results (vs stock):** 9-10× slower for prompt processing, 178× slower for token generation (0.03 t/s vs 5.35 t/s). Detailed benchmarks in `optimized/benchmark_raw_data.md` section 14.

**Fix needed:** Replace the single-entry cache with a multi-entry cache (e.g., `std::unordered_map<const void*, B_packed_cache_entry>` or a small LRU). Each weight matrix should be packed once and reused across all forward passes. Additionally, the token-generation path (M < 128) needs a thin-M fast path that avoids full 128×128 GEMMs.

**Standalone kernels are fine:** The standalone optimized binary (`optimized/alphaCPU_opt`) is 1.5-3.0× faster than MKL baseline for square matrices up to 2048³. The regression is purely in the llama.cpp glue layer (cache + packing), not in the GEMM kernels themselves.
