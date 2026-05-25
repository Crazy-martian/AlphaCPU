# llama.cpp AlphaCPU E2E Performance Fix — Design

**Date:** 2026-05-25
**Status:** Design approved. Implementation pending.

## Goal

Fix the 9-10× e2e inference regression in the AlphaCPU-integrated llama.cpp, targeting at least comparable or 1.1×+ speedup on prompt processing (512–4096 tokens) vs stock llama.cpp.

## Background

The standalone AlphaCPU GEMM kernel is verified fast: 1.5–3.0× vs MKL baseline for 512³–2048³ square matrices, 0.82× at 4096³ (section 13, benchmark_raw_data.md). However, the llama.cpp integration (section 14) shows 9-10× slowdown for prompt processing and 178× slowdown for token generation.

**Root cause:** Single-entry `g_B_cache` in `alphacpu_mul_mat.cpp`. A 7B model has 128 unique attention weight matrices (32 layers × 4 projections). Every `mul_mat` call evicts and repacks — `free()` + `aligned_alloc(67MB)` + F16→F32 conversion, serialized on thread 0 while 31 threads wait at the barrier. Per forward pass: 128 × 67MB = 8.6GB alloc/free traffic.

## Design: Multi-Entry B_packed Cache

### Approach

**Strategy A (lazy unordered_map):** Replace the single global cache entry with `std::unordered_map<const void*, float*>` keyed by `src0->data` pointer. On cache hit, use the pre-packed buffer. On miss, pack and insert. Buffers persist for process lifetime.

**Why A over alternatives:**
- B (bulk-pack on first forward pass): Same steady-state perf, more code, still allocates all buffers.
- C (pack at model load time): Best raw perf but 8.6GB extra memory, touches llama.cpp model loading — invasive for a ~10ns saving per call.

### Implementation

**File:** `alphacpu_mul_mat.cpp` (single file change)

**Changes:**
1. Add `#include <unordered_map>` at top
2. Replace single-entry cache:
   ```
   // OLD:
   struct B_packed_cache_entry { const void *key; float *data; };
   static B_packed_cache_entry g_B_cache = {nullptr, nullptr};
   
   // NEW:
   static std::unordered_map<const void*, float*> g_B_packed;
   ```
3. Replace cache hit/miss logic in thread 0 setup:
   ```
   // OLD: single-entry, frees old on mismatch
   if (g_B_cache.key == cache_key && g_B_cache.data != nullptr) { ... } else { free(...); pack; }
   
   // NEW: map lookup, alloc only on first encounter
   auto it = g_B_packed.find(cache_key);
   if (it == g_B_packed.end()) {
       float *B_packed = (float *)aligned_alloc(64, total_bytes);
       // ... pack_B_block loops (unchanged) ...
       g_B_packed[cache_key] = B_packed;
   }
   ```
4. Read cached pointer before barrier:
   ```
   const float *B_packed = g_B_packed.find(cache_key)->second;  // guaranteed to exist
   ```

**Thread safety:** Cache population is serial (thread 0 only, within a barrier-protected section). After the first forward pass the cache is full and read-only for all threads. No mutex required.

**Memory cost:** 128 attention weight matrices × 67MB each = 8.6GB additional resident memory. Acceptable for the target server (256GB+ RAM).

### Measurement

After deployment, run the same e2e sweep as section 14:
```
llama-bench -m pruned-llama-2-7b-wanda_owl-fp16.gguf -p 512,1024,2048,4096 -n 1 -t 32 -r 3 --no-warmup
```
Compare vs stock llama.cpp baseline (pp512: 147 t/s, pp4096: 125 t/s).

### Decision Gates

After measuring post-cache-fix performance:
- **Ahead on prefill (1.1×+):** Success. Proceed to thin-M fast path for decode.
- **Behind but within 10%:** Borderline. Investigate block-size-per-shape dispatch.
- **Still far behind:** Investigate unexpected bottleneck (verify cache hits are happening, profile hot loop).

## Deferred Items

These are explicitly out of scope for this round but noted for future work:

1. **Thin-M fast path (M < 128):** For single-token decode, a full 128×128 GEMM is 128× wasteful when only 1 row is needed. Should dispatch to vec-dot or a skinny-kernel. Decode is deprioritized per user direction — acceptable to match stock on prefill even if decode lags.

2. **Block-size-per-shape dispatch:** The block sweep (section 3, benchmark_raw_data.md) shows block=64 wins for large-K FFN shapes (K=11008: 1153 GFLOPS @ 64 vs 894 @ 32) while block=32 wins for attention shapes (K=4096: 726 GFLOPS @ 32 vs 504 @ 64). Runtime dispatch based on K dimension could add 15-30% on FFN layers.

3. **Cache upgrades (strategies B/C):** If memory pressure is a concern or if hash lookup shows measurable overhead in profiling:
   - B: Bulk-pack all attention weights on first forward pass, store in a flat array indexed by a weight-ID counter.
   - C: Pack at model load time, store packed buffers alongside original FP16 weights. Most invasive but zero runtime overhead.

4. **Kernel-level 4096³ optimization:** The standalone kernel at 4096³ is 0.82× vs MKL (962 vs 1176 GFLOPS). The 49 × 32³ GEMM structure is the fundamental constraint — small GEMMs can't amortize overhead like one large one. Further FP32 micro-optimizations capped at 10-20%. The optimization plan items 1-8 are all implemented. Worth revisiting if e2e is still behind after cache fix.

5. **FFN layer coverage:** Currently `alphacpu_can_handle` requires N and K to be multiples of 128. FFN layers (N=11008) fall back to stock path. Extending edge handling to support arbitrary N would bring ~67% more FLOPs under AlphaCPU. Requires careful validation since the 49-multiplication decomposition assumes exact 128×128 block structure.
