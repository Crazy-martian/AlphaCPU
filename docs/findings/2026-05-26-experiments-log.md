# Experiments Log — AlphaCPU llama.cpp Integration

**Period:** 2026-05-23 through 2026-05-26

## Day 1 (2026-05-23): Initial Integration

**Goal:** Wire AlphaCPU kernels into llama.cpp and run first e2e test.

**What we did:**
- Copied `alphacpu_kernels.hpp` + `alphacpu_mul_mat.cpp` into llama.cpp tree
- Modified `ggml-cpu.c` to inject fast path at `ggml_compute_forward_mul_mat`
- Modified CMakeLists.txt to support `GGML_ALPHACPU` option
- Built with `GGML_ALPHACPU=ON`
- Ran first e2e benchmark with LLaMA-2 7B FP16

**Result:** Catastrophic regression — 9-10× slower than stock for prefill, 178× slower for decode.

**Root cause:** Single-entry `g_B_cache` was repacking B weights (F16→F32 + transpose) on every mul_mat call. At 128 weight matrices × 67MB each = 8.6GB alloc/free per forward pass, all serialized on thread 0.

Date recorded: `benchmark_raw_data.md` section 14.

---

## Day 2 (2026-05-25): Cache Fix

**Goal:** Fix the single-entry cache to use a multi-entry map.

**What we did:**
- Replaced `g_B_cache` struct with `std::unordered_map<const void*, float*>`
- Populated lazily on first encounter of each weight tensor
- Buffers persist for process lifetime (no free needed)

**Result:** 4.1× improvement at pp512 (14.73 → 60.0 t/s), but pp1024+ segfault.

**Root cause of segfault:** The cache lookup passed but crash was downstream. Later diagnosed as row-major vs column-major layout mismatch — `pack_B_block` stored transposed but `fast_large_block_multiply` expected row-major.

Date recorded: `benchmark_raw_data.md` section 15.

---

## Day 3 (2026-05-25): B-Packing Removal

**Goal:** Remove pre-packing entirely, extract B on-the-fly like the standalone code.

**What we did:**
- Removed `pack_B_block` function and `g_B_packed` cache
- Removed `#include <unordered_map>`, `aligned_alloc`
- Added on-the-fly B extraction in the compute loop (F16→F32 via AVX-512, row-major)
- Each thread extracts its own B blocks in parallel

**Result:**
- All prompt sizes work (no more segfaults) ✅
- pp512: 66-85 t/s (up from 60.0)
- pp4096: 75.42 t/s (0.94× of stock's 79.84!)
- Memory: no additional overhead (down from 8.6GB cache)
- Code: 30% smaller (215→151 lines)

**Key insight:** The segfault was caused by the B-packing storing transposed (column-major) data while `fast_large_block_multiply` indexes sub-blocks assuming row-major. Removing packing fixed the crash AND improved performance.

Date recorded: `benchmark_raw_data.md` section 16.

---

## Day 4 (2026-05-26): Coverage Discovery + Profiling

**Goal:** Understand if FFN layers are using our path.

**Finding:** FFN dimensions (11008, 13824) ARE 128-aligned. Our path already covers 100% of model GEMMs. No expansion opportunity.

**Goal:** Profile the kernel bottleneck.

**What we did:**
- Built standalone with debug symbols
- Ran `perf stat` with comprehensive counters
- Ran `perf record` for hotspot analysis

**Key findings:**
- IPC = 0.57 → memory-bound, not compute-bound
- L1 miss = 43% → cache thrashing
- FP unit utilization = 11% → 89% of FP capacity wasted
- 69.6% of cycles in `fast_large_block_multiply`

**Root cause:** 49-multiplication reads A and B blocks 49 times each → 187× more memory traffic than standard GEMM.

Date recorded: `benchmark_raw_data.md` section 17, `docs/findings/2026-05-26-perf-analysis.md`.

---

## Day 5 (2026-05-26): Micro-Optimization Attempts

**Goal:** Close the 6% gap at pp4096 to reach >1.0×.

### Attempt 1: Direct W-scatter to output
**Change:** Write GEMM output directly to ggml tensor (stride ~4096) instead of local C_accum (stride 128).
**Result:** ❌ Slower — strided writes during the GEMM destroy L1 cache locality.

### Attempt 2: Hoist is_tail outside kk loop
**Change:** Duplicate the kk-loop for tail/non-tail paths to remove inner-loop branch.
**Result:** ❌ Slower — I-cache bloating, branch was already perfectly predicted.

### Attempt 3: Software prefetch in 49-loop
**Change:** Prefetch A/B sub-blocks for next k-value during current iteration.
**Result:** ❌ Standalone: -3.6% (966 vs 1001 GFLOPS). Extra instructions don't hide L2/L3 latency.

### Attempt 4: `-mprefer-vector-width=512`
**Change:** Tell GCC to auto-vectorize with 512-bit vectors.
**Result:** ➖ Neutral. Hand-vectorized code unaffected; auto-vectorized loops already using AVX-512.

### Attempt 5: MKL cblas_sgemm as micro-kernel
**Change:** Replace handwritten 32³ GEMM kernel with MKL's cblas_sgemm.
**Result:** ❌ Standalone: -11% (890 vs 1001 GFLOPS). Function call overhead for 1.6M calls per 4096³ dominates. Even with `mkl_set_num_threads_local(1)`, the external library call can't be inlined.

### Not Attempted: Block-size per-shape dispatch
**Reason:** Estimated +3-4% e2e improvement. Wouldn't cross 1.0× threshold alone. Block=64 wins for FFN-down (K=11008) but 6 of 7 GEMMs per layer still use block=32.

### Not Attempted: VNNI-friendly B layout
**Reason:** Reorganizes B access pattern but doesn't reduce total memory traffic. The 187× penalty is in total bytes read, not in layout efficiency.

---

## Conclusion

The 49-AlphaTensor decomposition has an inherent memory bandwidth disadvantage (187× more reads than standard GEMM) that prevents it from exceeding stock performance at LLM scale on this hardware. The 0.94× at pp4096 is the realistic ceiling.

The integration is functional, correct, and dependency-free — valuable for environments without Intel MKL. But it's not a throughput improvement over stock llama.cpp with MKL.
