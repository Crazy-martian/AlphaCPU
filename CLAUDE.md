# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build

The project is a single-file C++ application compiled by a shell script:

```bash
cd baseline
./compile.sh
```

The script auto-detects Intel oneAPI installation paths for MKL and TBB, optionally enables NUMA support if `libnuma`/`numa.h` is present, and compiles with g++ using `-O3 -march=native -mavx512f -mavx512dq`.

**Prerequisites:** Intel oneAPI (MKL + TBB), g++, optionally `libnuma-dev`.

## Run

```bash
./alphaCPU <matrix_a_csv_path> <M> <N> <K>
```

- `A` is read from the given CSV file (`M x N`); `B` is generated randomly (`N x K`).
- `M`, `N`, and `K` must be positive multiples of `128`.
- AVX-512 support is required at runtime; the program exits if unavailable.

## Architecture

`baseline/alphaCPU.cpp` implements a single-precision matrix multiplier that replaces the standard 64 sub-block multiplications of a 128x128 block with an AlphaTensor-derived 49-multiplication formula.

Key structure:
- **Macro blocking:** The input matrices are tiled into 128x128 large blocks, each decomposed into a 4x4 grid of 32x32 sub-blocks.
- **Linear combinations (`U`, `V`, `W`):** Fixed 49x16 and 16x49 coefficient matrices encode the AlphaTensor decomposition. `avx512_linear_combination_stride` and `avx512_linear_combination` use AVX-512 FMA to combine sub-blocks into intermediate operands and results.
- **Base multiplication:** Each of the 49 intermediate 32x32 products is computed via single-threaded `cblas_sgemm` (MKL). MKL multiithreading is explicitly disabled (`mkl_set_num_threads(1)`) to avoid contention with the outer parallel layer.
- **Outer parallelism:** TBB (`tbb::parallel_for` with `blocked_range2d` and `affinity_partitioner`) parallelizes over the 128x128 output tiles.
- **Hardware affinity:** Threads are pinned to physical cores via `pthread_setaffinity_np`, with NUMA-aware memory preference when `libnuma` is available. `CPUTopology` probes the machine topology at startup.
- **Memory layout:** All working buffers use `tbb::cache_aligned_allocator`, and thread-local workspaces are reused across iterations to avoid allocation in the hot path. Explicit `_mm_prefetch` calls are inserted for upcoming A/B blocks.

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

**Why not SSHFS?** SSHFS adds network latency to every file syscall, which makes C++ compilation painfully slow and risks git index corruption. `rsync` + `ssh` is faster and more reliable for this workflow.
