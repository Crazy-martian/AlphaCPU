# Kernel Optimization to Close 22% GEMM Gap — Design

**Date:** 2026-05-26
**Status:** Design approved. Implementation pending.

## Goal

Close the 22% kernel efficiency gap (962→1176 GFLOPS at 4096³) to push e2e llama.cpp inference past 1.0× vs stock on pp4096. Current e2e: 0.94× (75.42 vs 79.84 t/s).

## Context

The AlphaCPU-integrated llama.cpp now covers 100% of model GEMMs (both attention: 4096×4096 and FFN: 4096×11008 / 11008×4096). The remaining gap is purely kernel efficiency. Profiling with `perf stat` on the standalone 4096³ GEMM will isolate the bottleneck.

## Design

Three independent workstreams, with profiling gating workstreams 2+3:

### Workstream 1: Perf Profiling

Run `perf stat -e <events>` on standalone `alphaCPU_opt` for a 4096³ GEMM to collect:

| Metric | Perf Event(s) | Target |
|--------|-------------|--------|
| IPC | `instructions,cycles` | >2.0 for AVX-512 FP |
| FMA utilization | `fp_arith_inst_retired.512b_packed_single` | >50% of theoretical |
| Back-end bound % | `topdown-be-bound` or `resource_stalls` | Identify port pressure |
| Front-end bound % | `topdown-fe-bound` | Identify decode/icache stalls |
| L1 hit rate | `mem_load_retired.l1_hit,l1_miss` | >95% |
| Port utilization | port-specific counters if available | Check FMA port 0 vs 5 balance |
| Page walks | `dtlb_load_misses.walk_pending` | Should be near 0 |

Run multiple iterations (warm cache) to get stable counts.

**Decision gate:** The profile determines which workstream(s) to pursue.

### Workstream 2: Block-Size Per-Shape Dispatch

**Why:** Block sweep data shows block=64 wins for large-K FFN shapes (K=11008: 1153 GFLOPS @ 64 vs 894 @ 32) while block=32 wins for attention (K=4096: 726 GFLOPS @ 32 vs 504 @ 64). Runtime dispatch lets each shape use its optimal block size.

**How:**
1. Compile both block sizes into the integration kernel header using template parameters or preprocessor trick
2. At `alphacpu_mul_mat_fast_path` entry, select block size based on K dimension
3. Threshold: K >= 8192 → block=64, else block=32 (K=11008 falls into block=64 bucket)
4. Both block sizes use the same `fast_large_block_multiply` logic, just different small-block dimensions and micro-kernel unrolling

**Expected gain:** For the 7B model, FFN down-projection (N=4096, K=11008) is the only shape that qualifies for block=64. It's 1 of 7 GEMMs per layer but accounts for ~22% of total FLOPs due to large K. Block=64 on this shape: 1.29× faster standalone (1153/894 GFLOPS). Estimated e2e: ~3-4% improvement.

### Workstream 3: VNNI-Friendly B Layout (Optimization)

**Why:** The broadcast-FMA micro-kernel accesses B columns sequentially in k, which is already cache-friendly. However, the broadcast-FMA pattern creates a read-after-write dependency chain that limits instruction-level parallelism. Reorganizing B to align with AVX-512 VNNI-style access (interleaved format) could improve throughput by:
- Aligning all B loads to 512-bit boundaries (eliminating misaligned penalties)
- Reducing address generation in the hot loop
- Enabling potential use of `_mm512_dpbf16_ps` (BF16) in the future

**How:**
1. During on-the-fly B extraction, instead of row-major copy, interleave: for each 32×32 B sub-block, store as 2×16-wide panels with K=32 values interleaved within each panel
2. This transforms the B load from `_mm512_loadu_ps(&B[k*32 + 0])` (forward reference in k) to `_mm512_load_ps(&B[panel_offset + k])` (contiguous in k within panel)
3. The micro-kernel's inner loop changes from stride-32 access to stride-1 access (sequential within panel)

**Expected gain:** 5-15% if the profile shows B access as a bottleneck. If the profile shows we're purely FMA-port-bound, this won't help and should be skipped.

### Files Affected

- `llama.cpp-integration/alphacpu_kernels.hpp` — Workstream 2 (compile both block sizes), Workstream 3 (VNNI layout)
- `llama.cpp-integration/alphacpu_mul_mat.cpp` — Workstream 2 (runtime block dispatch)
- `optimized/benchmark_raw_data.md` — Perf results + updated e2e benchmarks
- `optimized/alphaCPU_opt.cpp` — Perf profiling target (standalone for clean measurement)

### Decision Flow

```
perf stat 4096³
  ├─ IPC < 1.5 → memory/cache bound → focus on 2a (better cache use via dispatch)
  ├─ IPC > 2.0, low FMA count → FMA-port bound → micro-optimizations limited, ship as-is
  ├─ Front-end bound (>30% stalls) → restructure loops, reduce branches
  └─ Back-end bound, port 0/5 imbalance → VNNI layout (2b) to balance port pressure
```
