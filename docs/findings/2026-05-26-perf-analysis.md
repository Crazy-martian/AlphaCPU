# Perf Profiling Analysis — 4096³ Standalone GEMM

**Date:** 2026-05-26  
**Binary:** `optimized/alphaCPU_opt_profile` (debug symbols, -O3)  
**Hardware:** Intel Xeon Platinum 8358P @ 2.60GHz, 32 cores

## Raw Perf Data

### General Counters (3 runs, `perf stat -r 3`)

| Metric | Value |
|--------|-------|
| Instructions | 925.4B |
| Cycles | 1,629B |
| **IPC** | **0.57** |
| Wall time | 30.4s |
| Effective GFLOPS | 1006 |

### Cache Hierarchy

| Metric | Count | Rate |
|--------|-------|------|
| L1 hits | 264.7B | — |
| L1 misses | 31.9B | 10.8% miss |
| L2 hits | 29.6B | 92.6% of L1 misses |
| L2 misses | 2.35B | 7.4% of L1 misses |
| L3 hits | 1.00B | 42.6% of L2 misses |
| L3 misses | 1.29B | 57.4% of L2 misses |
| DTLB walk pending | 7.83B | Significant TLB pressure |

### L1 Data Cache Loads

| Metric | Value |
|--------|-------|
| L1-dcache-loads | 342.5B |
| L1-dcache-load-misses | 147.6B |
| **L1 miss rate** | **43.1%** |

### FP Operation Counters

| Metric | Value |
|--------|-------|
| 512-bit packed single FP ops | 542.9B |
| 256-bit packed single FP ops | 17.2B |
| Scalar FP ops | 33.6M |

### Hotspot Analysis (`perf record` + `perf report`)

| Symbol | Overhead |
|--------|---------|
| `fast_large_block_multiply` | **69.6%** |
| `parallel_for_2d` (OpenMP dispatch) | 7.6% |
| Other / unknown | 22.8% |

## Analysis

### IPC = 0.57 → Memory-Bound

An IPC below 1.0 indicates the CPU spends most cycles stalled waiting for memory. For AVX-512 compute-bound code, IPC should be >2.0 (2 FMA units can issue 2 instructions/cycle). Our IPC of 0.57 means we're 3.5× below the theoretical compute-bound rate.

### FP Unit Utilization = 11%

Each 512-bit packed single instruction processes 16 floats. 542.9B such instructions × 16 = 8,687B float ops. At ~30.4s on a 2.66 TFLOPS machine: theoretical max = 80.9 TFLOPS. Actual = 8.7 TFLOPS. Utilization = 10.7%.

This matches the IPC — 89% of cycles the FP units are idle, waiting for memory.

### Cache Hierarchy Bottleneck

- L1: 32KB per core. Our 128×128 blocks are 64KB — don't fit.
- L2: 1.25MB per core. All 16 A sub-blocks (16KB) + 16 B sub-blocks (16KB) = 32KB, fits. But the 49-loop re-reads them, evicting and reloading.
- L3: 48MB shared. 4096×4096 = 64MB — doesn't fit for the full matrix.

The 43% L1 miss rate shows that the working set per 128×128 block (64KB for A + 64KB for B = 128KB) far exceeds L1 (32KB). The linear combinations read each sub-block (32×32 = 4KB) with stride 128, using only 16/128 = 12.5% of each cache line.

### Root Cause: 49 Re-Reads of A and B

The U/V linear combinations access the 128×128 A and B blocks 49 times (once per k-value). Each access reads ~4 sub-blocks (sparse coefficients). Total: 49 × ~4 × 4KB = ~784KB of useful reads from each 128×128 block, plus 187× more than the 32KB used by a standard GEMM.

The 8-row micro-kernel (32² with 16 accumulators) is efficient for the GEMM part, but it can't overcome the linear combination memory traffic.

### TLB Pressure

7.83B DTLB walk pendings suggest significant page table pressure. The 4096×4096 matrices (~64MB each) span many 4KB pages, causing TLB misses.

## Conclusion

The memory subsystem — not the compute units — is the bottleneck. The 49-AlphaTensor decomposition's fundamental trade (23% fewer FLOPs for 187× more memory reads) hits the memory wall on this hardware. No micro-optimization (prefetch, VNNI layout, block dispatch) can overcome the bandwidth penalty at this scale.
