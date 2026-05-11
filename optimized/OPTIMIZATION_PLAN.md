# FP32 AlphaTensor Kernel Optimization Plan

Baseline: 358 GFLOPS on 1024³ (13.4% of peak 2662 GFLOPS), Xeon Platinum 8358P.
Target: 50%+ efficiency → ~1300 GFLOPS raw → ~2170 GFLOPS effective (with 40% FLOP reduction).

### Status (2026-05-09)

| Item | Status |
|------|--------|
| 1. Fuse U/V combos with GEMM | ✓ done |
| 2. Fuse W with GEMM output | ✓ done (merged with item 1) |
| 3. Precompute all 49 A'_k at once | tried — no gain (reverted) |
| 4. 8-row micro-kernel unrolling | ✓ done (modest gain, ~7% min) |
| 5. Pack B once per K-block | ✓ done |
| 6. Alignment + streaming stores | alignment ✓, streaming stores N/A (C must stay in cache for W-scatter) |
| 7. Thread scheduling + affinity | ✓ done (`schedule(static,1)`) |
| 8. SIMD B extraction | ✓ done |

Server under high load during optimization session — benchmark numbers unreliable.
Need quiet-server session to measure actual gains.

### Updates (2026-05-11)

| Change | Result |
|--------|--------|
| Item 4: 8-row unrolling | ~7% min improvement (kept) |
| Item 3: Precompute 49 A' | No gain (reverted) — A/B blocks fit in L2 |
| BF16 GEMM kernel | Written but CPU lacks avx512_bf16 flag — disabled |
| Streaming stores | Not applicable — C stays in cache for W-scatter |

**Assessment:** The low-hanging fruit is picked (fusion, pack B, SIMD B extraction, schedule).
Further FP32 micro-optimizations likely capped at 10-20%. The 49 × 32³ GEMM structure
is the fundamental constraint — small GEMMs can't amortize overhead like one large GEMM.
Best measured min: 4.37ms (~491 GFLOPS).

## Priority Stack

Items ranked by (expected gain × implementation ease). Each item includes concrete implementation notes.

---

### 1. Fuse U/V Linear Combinations with GEMM (est. 1.5-2.0×)

**Problem:** Currently U-combo writes A'_k to memory, then GEMM immediately reads it. Same for B'_k. This is ~49 × 2 × 4 KB = 392 KB of unnecessary L1 round-trips per 128×128 block.

**Fix:** Fuse the combination into the GEMM's input packing step.
- U-combo produces A'_k directly in the GEMM's preferred row-major packed format
- V-combo produces B'_k directly in the GEMM's preferred layout (transposed or VNNI-inspired)
- The combo and GEMM share the same accumulator workspace
- Eliminate `A_linear_workspace` and `B_linear_workspace` thread-local allocations

**Implementation:** Modify the 49-loop in `fast_large_block_multiply` so that for each k, the U/V combos write their output into the same memory region the GEMM expects. Since the GEMM reads A'_k row-by-row, the U-combo can produce each row of A'_k and immediately pass it to the GEMM's row loop (even finer fusion).

---

### 2. Fuse W Combination with GEMM Output (est. 1.3-1.5×)

**Problem:** The M array holds 49 × 32² × 4 = 200 KB of intermediate results. All 49 M_k matrices are computed and stored before the W combination reads them. This 200 KB overflows L1 (32 KB) and L2 (1.25 MB private) repeatedly.

**Fix:** Instead of storing all 49 M_k, compute M_k, then immediately multiply by W[i][k] and accumulate into C_subblock_i for all 16 output sub-blocks.
- Eliminates the 200 KB M array entirely
- Each M_k (4 KB) stays in L1 for the W-accumulation step
- Reduces peak memory from ~300 KB to ~10 KB

**Implementation:** Invert the loop structure. Instead of `for k: compute M_k; for i: W-combo`, do:
```
for k = 0..48:
    compute M_k (fused with U/V, Item 1)
    for i = 0..15 where W[i][k] != 0:
        C_subblock_i += W[i][k] * M_k  (streaming FMA, 32² elements)
```
Only ~6 W coefficients per k are non-zero (W is ~88% sparse), so the inner loop is cheap.

---

### 3. Precompute All 49 A'_k at Once (est. 1.5-2.0×)

**Problem:** The 49 U-combos each do a sparse stride-128 pass over the 16 A sub-blocks. That's 49 × ~6 non-zero coefs × 32² = 49 separate sweeps over the same data. Cache thrashing.

**Fix:** For each of the 1024 element positions (r,c) in a 32×32 sub-block, compute all 49 A'_k values at once as a 49×16 matrix-vector multiply with the U coefficient matrix.
- One pass over the input data instead of 49
- 49×16 matvec per element × 1024 elements = cheap compared to 49 sparse stride sweeps
- Output: 49 32×32 A'_k matrices stored contiguously for GEMM batching

**Implementation:** Inner loop becomes:
```
for r = 0..31, c = 0..31:
    // Gather the 16 A_subblock values at position (r,c)
    float a_vals[16];
    for i = 0..15: a_vals[i] = A_blocks[i][r*stride + c]
    // Dense matvec: A'_k[r,c] = Σ U[k][i] * a_vals[i] for k=0..48
    for k = 0..48:
        float sum = 0;
        for i = 0..15: if U[k][i] != 0: sum += U[k][i] * a_vals[i]
        A_prime[k][r*32 + c] = sum
```
Can be further vectorized: for fixed (r,c), process 16 k-values at a time with AVX-512.

---

### 4. 8-Row Micro-Kernel Unrolling (est. 1.2-1.5×)

**Problem:** Current 32² kernel processes 4 rows at a time. With 2 B-registers per row and 4 rows, that's 8 accumulator registers + 2 B-registers = 10 zmm. FMA latency is 4 cycles, but only 8 independent accumulator chains → 2 FMAs per cycle per chain max → 16 FMAs/cycle. Peak is 32 FMAs/cycle (2 FMA ports × 16-wide). Only 50% FMA utilization.

**Fix:** Process 8 rows at a time. 8 rows × 2 B-registers = 16 accumulator zmm + 2 B-register zmm = 18 zmm. Still fits in 32 zmm registers with room for A-broadcast intermediates.
- Doubles accumulator chains → 32 independent FMAs per cycle possible → 100% FMA utilization
- Requires careful register allocation to avoid spilling
- Only viable if A values can be kept in registers or cheaply reloaded

**Implementation:** New kernel `gemm_32x32x32_avx512_8row`:
```
for i0 = 0..32 step 8:
    16 accumulators for 8 rows × 2 B-regs
    for k = 0..31:
        load B[k][0:16], B[k][16:32]
        for each of 8 rows:
            broadcast A[row][k]
            2 FMAs per row
    store 8 rows × 32 cols
```

---

### 5. Pack B Once Per K-Block (est. 1.2-1.3×)

**Problem:** In `matrix_multiply`, the outer loop is `for i (M-blocks) for j (N-blocks) for k (K-blocks)`. For each (i,j,k) triple, B's K-block sub-matrix is extracted (scalar loop) into `B_flat_workspace`. But for a fixed k, the same B K-block is reused across all (i,j) pairs. Currently re-extracted every time.

**Fix:** Extract+pack each B K-block once before the M,N loop. Store in a packed layout (contiguous rows, suitable for the GEMM micro-kernel). Each thread still needs its own workspace (or use a pre-packed global buffer since B is read-only).

**Implementation:**
```
for k = 0..large_blocks_K:
    B_packed[k] = pack_B_kblock(B, k)  // done once
    parallel_for_2d(M_blocks, N_blocks):
        for each N-block j:
            fast_large_block_multiply(A_flat, B_packed[k][j], C_accum)
```
The packing step is 128×128 = 64 KB per K-block, done once instead of M_blocks × N_blocks times.

---

### 6. Aligned Streaming Stores + Alignment (est. 1.1-1.2×)

**Problem:** Output scatter into C uses `_mm512_storeu_ps` (unaligned, read-for-ownership). C accumulation across K-blocks does read-modify-write, but the final C write could use non-temporal stores.

**Fix:**
- Align C, M_ptrs, and all workspaces to 64-byte cache line boundaries
- For the final W-scatter step, use `_mm512_stream_ps` (non-temporal hint) since C won't be read soon after
- Replace `std::vector<float>` with `aligned_alloc(64, ...)` or use `__attribute__((aligned(64)))` on thread-local arrays
- Current `std::vector<float>` from default allocator only guarantees 16-byte alignment on Linux glibc

**Implementation:** Trivial — add alignment attributes/specifiers. Biggest impact is on C writes in the W-scatter step.

---

### 7. Thread Scheduling + Affinity (est. 1.05-1.15×)

**Problem:** `collapse(2) schedule(static)` distributes (i,j) pairs in large contiguous chunks. For non-square problem dimensions, some threads may get more work than others. No explicit thread-core binding.

**Fix:**
- Use `schedule(static,1)` for better load balance on non-square M,N
- Set `OMP_PLACES=cores OMP_PROC_BIND=close` at runtime
- For very small M (decode scenario: M=1), reduce thread count: `omp_set_num_threads(min(cores, M_blocks * N_blocks))`

**Implementation:** Change one line in `parallel.hpp`, add environment variable hints. No code changes needed for the affinity part — it's a runtime setting.

---

### 8. SIMD B Sub-Block Extraction (est. 1.1-1.2×)

**Problem:** B sub-block extraction uses a scalar double-loop (lines 96-101 in `alphaCPU_opt.cpp`):
```cpp
for (int r = 0; r < LARGE_BLOCK_COLS; ++r)
    for (int c = 0; c < LARGE_BLOCK_ROWS; ++c)
        B_flat_workspace[r * LARGE_BLOCK_ROWS + c] = ...
```
This is 128×128 = 16384 scalar iterations per block.

**Fix:** Use AVX-512 gather or blocked copy. Since the source B has stride N (potentially large), use `_mm512_i32gather_ps` or copy in 1×16 SIMD chunks per row.

**Implementation:**
```cpp
for (int r = 0; r < LARGE_BLOCK_COLS; ++r) {
    const float* src = &B[(B_row + r) * N + B_col];
    float* dst = &B_flat[r * LARGE_BLOCK_ROWS];
    for (int c = 0; c < LARGE_BLOCK_ROWS; c += 16) {
        _mm512_storeu_ps(&dst[c], _mm512_loadu_ps(&src[c]));
    }
}
```
Since B extraction extracts a contiguous 128-element row from the original B (the inner loop c is contiguous), this is just a SIMD memcpy. Simple fix.

---

## Dependency Order

```
Items 8, 6, 7  →  Independent, do first (quick wins, low risk)
Item 1 + 2     →  Fuse U/V→GEMM→W.  Together they eliminate the 200KB M array.
                    Do together since they share data flow.
Item 4          →  8-row unrolling.  After fusion is stable.
Item 5          →  Pack B once.  Benefits from fused kernel interface.
Item 3          →  Precompute 49 A'.  Most impactful but restructures the decomposition.
                    Do after fusion is validated.
```

## Benchmarking Protocol

After each item or logical group:
1. Benchmark on 1024³ (current reference point)
2. Benchmark on llama-2-7b representative shapes (512×4096×4096, 512×4096×11008, 512×11008×4096)
3. Record in `benchmark_raw_data.md`
4. Compare GFLOPS and validation error vs previous baseline

---

*Plan written 2026-05-09. Based on analysis of current code at 358 GFLOPS / 13.4% efficiency.*
