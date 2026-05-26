# Kernel Optimization — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the 22% kernel efficiency gap (962→1176 GFLOPS) by profiling the bottleneck, then applying block-size dispatch and/or VNNI-friendly B layout.

**Architecture:** Profiling gated — Task 1 runs perf on standalone GEMM. Task 2 analyzes results. Tasks 3 (block dispatch) and 4 (VNNI layout) proceed based on profiling decision. Task 5 runs final e2e benchmark.

**Tech Stack:** C++17, AVX-512, `perf stat`, ggml thread pool

---

### Task 1: Perf Profile Standalone 4096³ GEMM

**Files:**
- No code changes. Run commands on nv4090.

- [ ] **Step 1: Build standalone optimized binary with debug symbols for profiling**

Run on nv4090:
```bash
cd ~/WORK/alphacpu/optimized
g++ -std=c++17 -O3 -march=native -mavx512f -mavx512dq -fopenmp -funroll-loops -ffast-math -g -I. alphaCPU_opt.cpp -o alphaCPU_opt_profile -lgomp -lpthread -lm
```

- [ ] **Step 2: Generate a 4096×4096 input matrix**

Run on nv4090:
```bash
cd ~/WORK/alphacpu
python3 baseline/generate_input.py 4096 4096 4096 --prefix baseline/matrix_perf --seed 42
```

- [ ] **Step 3: Run perf stat with comprehensive events on 4096³ GEMM**

Run on nv4090:
```bash
cd ~/WORK/alphacpu
perf stat -e instructions,cycles,FP_COMP_OPS_EXE.SSE_SCALAR_SINGLE,FP_COMP_OPS_EXE.SSE_PACKED_SINGLE,mem_load_retired.l1_hit,mem_load_retired.l1_miss,mem_load_retired.l2_hit,mem_load_retired.l2_miss,mem_load_retired.l3_hit,mem_load_retired.l3_miss,L1-dcache-loads,L1-dcache-load-misses,dtlb_load_misses.walk_pending,resource_stalls.any,uops_retired.stall_cycles,uops_issued.any -r 3 ./optimized/alphaCPU_opt_profile baseline/matrix_perf_A_4096x4096.csv 4096 4096 4096 2>&1
```

Expected: Perf output with event counts and elapsed time. Median time should match previous ~143ms for 4096³.

- [ ] **Step 4: Run perf stat with FMA-specific counters**

Run on nv4090:
```bash
cd ~/WORK/alphacpu
perf stat -e fp_arith_inst_retired.512b_packed_single,instructions,cycles,cpu_clk_unhalted.thread -r 3 ./optimized/alphaCPU_opt_profile baseline/matrix_perf_A_4096x4096.csv 4096 4096 4096 2>&1
```

- [ ] **Step 5: Run perf record for hotspot analysis**

Run on nv4090:
```bash
cd ~/WORK/alphacpu
perf record -g ./optimized/alphaCPU_opt_profile baseline/matrix_perf_A_4096x4096.csv 4096 4096 4096 2>&1
perf report --stdio --sort symbol | head -40
```

- [ ] **Step 6: Record perf results in benchmark_raw_data.md**

Append a new section "17. Perf Profiling Results (2026-05-26)" with all counter data.

- [ ] **Step 7: Commit results**

```bash
git add optimized/benchmark_raw_data.md
git commit -m "perf: profile standalone 4096^3 GEMM (section 17)

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>"
```

---

### Task 2: Analyze Perf Results, Decide Workstreams

**Files:**
- No code changes. Decision only.

- [ ] **Step 1: Compute key metrics from perf output**

From the perf data collected in Task 1, compute:
```
IPC = instructions / cycles
FMA efficiency = fp_arith_inst_retired.512b_packed_single * 16 / (cycles * 2)  # 2 FMA ports
L1 hit rate = mem_load_retired.l1_hit / (mem_load_retired.l1_hit + mem_load_retired.l1_miss)
Backend bound % = resource_stalls.any / cpu_clk_unhalted.thread * 100
Frontend bound % = uops_retired.stall_cycles / uops_issued.any (approx)
```

- [ ] **Step 2: Classify bottleneck**

```
if L1 hit rate < 95%:
    bottleneck = "cache" → VNNI layout (Task 4) could help via better access pattern
elif IPC > 2.0 and FMA efficiency > 40%:
    bottleneck = "compute" → near peak, limited headroom; ship block dispatch only
elif backend_bound > 50%:
    bottleneck = "port_pressure" → VNNI layout (Task 4) could balance ports
elif frontend_bound > 30%:
    bottleneck = "frontend" → restructure loops, reduce icache pressure
else:
    bottleneck = "mixed" → try both block dispatch and VNNI layout
```

- [ ] **Step 3: Decide which workstreams to pursue**

| Bottleneck | Task 3 (Block Dispatch) | Task 4 (VNNI Layout) |
|------------|----------------------|---------------------|
| cache | Skip | ✓ Pursue |
| compute | ✓ Pursue | Skip (no headroom) |
| port_pressure | Skip | ✓ Pursue |
| frontend | Skip | Skip (different fix needed) |
| mixed | ✓ Pursue | ✓ Pursue |

- [ ] **Step 4: Record decision and commit**

```bash
git add optimized/benchmark_raw_data.md
git commit -m "perf: bottleneck analysis and workstream decision

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>"
```

---

### Task 3: Block-Size Per-Shape Dispatch

**Files:**
- Modify: `llama.cpp-integration/alphacpu_kernels.hpp` — compile both block sizes
- Modify: `llama.cpp-integration/alphacpu_mul_mat.cpp` — runtime dispatch

**Prerequisite:** Task 2 decision says "pursue"

- [ ] **Step 1: Add template parameter for block size in fast_large_block_multiply**

In `alphacpu_kernels.hpp`, wrap the existing function in a template:
```cpp
template<int SB_ = ALPHACPU_SMALL_BLOCK_ROWS>
static inline void alphacpu_fast_large_block_multiply_impl(
    const float* A, const float* B, float* C)
{
    constexpr int SB = SB_;
    constexpr int LB = SB * ALPHACPU_LARGE_BLOCK_FACTOR;
    // ... existing body, but SB/LB from template params ...
}
```

Then provide both instantiations:
```cpp
// Default: block=32
static inline void alphacpu_fast_large_block_multiply(
    const float* A, const float* B, float* C)
{
    alphacpu_fast_large_block_multiply_impl<32>(A, B, C);
}

// Explicit block=64 version for dispatch
static inline void alphacpu_fast_large_block_multiply_64(
    const float* A, const float* B, float* C)
{
    alphacpu_fast_large_block_multiply_impl<64>(A, B, C);
}
```

- [ ] **Step 2: Add runtime dispatch in alphacpu_mul_mat_fast_path**

In `alphacpu_mul_mat.cpp`, after dimension extraction, select the GEMM function pointer:
```cpp
// After dimension extraction:
static constexpr int LB32 = 128;  // 32 * 4
const int64_t K_threshold = 8192;
const bool use_block64 = (K >= K_threshold);

if (use_block64) {
    static constexpr int LB64 = 256;  // 64 * 4
    // Use LB64 for N_blocks, K_blocks, M_blocks computation
    // Call alphacpu_fast_large_block_multiply_64 in inner loop
}
```

Note: The block size changes LB (large block dimension). With block=64, LB=256 instead of 128. This affects N_blocks, K_blocks, M_blocks, and total_chunks. The full dispatch logic needs to handle both paths.

- [ ] **Step 3: Implement both code paths with correct LB**

Both paths share the compute loop pattern; only LB and the GEMM function differ.
Use a function pointer selected at entry:

```cpp
extern "C" void alphacpu_mul_mat_fast_path(...)
{
    // ... dimension extraction (K, N, M unchanged) ...

    // Runtime block size selection based on K dimension
    const bool use_block64 = (K >= 8192);
    const int LB = use_block64 ? 256 : 128;

    const int N_blocks = (int)(N / LB);
    const int K_blocks = (int)(K / LB);
    const int M_blocks_full = (int)(M / LB);
    const int M_tail_rows  = (int)(M % LB);
    const int M_blocks_total = M_blocks_full + (M_tail_rows > 0 ? 1 : 0);
    const int total_chunks = M_blocks_total * N_blocks;

    // ... setup, barrier, chunk loop unchanged (uses LB) ...

    // In inner loop, dispatch GEMM based on block size:
    if (use_block64) {
        alphacpu_fast_large_block_multiply_64(A_flat, B_flat, C_accum);
    } else {
        alphacpu_fast_large_block_multiply(A_flat, B_flat, C_accum);
    }
}
```

The GEMM dispatch branch is hoisted outside the kk loop:
```cpp
if (use_block64) {
    for (int kk = 0; kk < K_blocks; ++kk) {
        // ... extract A/B (LB=256) ...
        alphacpu_fast_large_block_multiply_64(A_flat, B_flat, C_accum);
    }
} else {
    for (int kk = 0; kk < K_blocks; ++kk) {
        // ... extract A/B (LB=128) ...
        alphacpu_fast_large_block_multiply(A_flat, B_flat, C_accum);
    }
}
```

- [ ] **Step 4: Set up dual-compilation in CMake**

Ensure both `-DALPHACPU_SMALL_BLOCK_ROWS=32` and `-DALPHACPU_SMALL_BLOCK_ROWS=64` are compiled. The template approach handles this. Add a second object file for block=64:
```cmake
# In ggml/src/ggml-cpu/CMakeLists.txt:
if (GGML_ALPHACPU)
    target_compile_definitions(${GGML_CPU_NAME} PRIVATE GGML_USE_ALPHACPU)
    list(APPEND GGML_CPU_SOURCES
                ggml-cpu/alphacpu/alphacpu_mul_mat.cpp
                ggml-cpu/alphacpu/alphacpu_kernels.hpp)
endif()
```

The template approach doesn't need separate compilation — both instantiations are in the header.

- [ ] **Step 5: Build and run e2e sweep to measure effect**

```bash
scp llama.cpp-integration/alphacpu_kernels.hpp llama.cpp-integration/alphacpu_mul_mat.cpp nv4090:~/WORK/llama.cpp/ggml/src/ggml-cpu/alphacpu/
ssh nv4090 "cd ~/WORK/llama.cpp && cmake --build build_alphacpu -j\$(nproc) --target llama-bench"
ssh nv4090 "cd ~/WORK/llama.cpp && LD_LIBRARY_PATH=build_alphacpu/bin ./build_alphacpu/bin/llama-bench -m /data/shazihan/WORK/models/gguf/pruned-llama-2-7b-wanda_owl-fp16.gguf -p 4096 -n 1 -t 32 -r 3 --no-warmup -o md"
```

Expected: pp4096 t/s improves by 2-4%.

- [ ] **Step 6: Commit**

```bash
git add llama.cpp-integration/alphacpu_kernels.hpp llama.cpp-integration/alphacpu_mul_mat.cpp optimized/benchmark_raw_data.md
git commit -m "feat: runtime block-size dispatch for large-K shapes

Use block=64 for K >= 8192 (FFN down-projection), block=32 otherwise.
Template-based dual compilation, one branch at function entry.

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>"
```

---

### Task 4: VNNI-Friendly B Layout

**Files:**
- Modify: `llama.cpp-integration/alphacpu_kernels.hpp` — B extraction and micro-kernel access

**Prerequisite:** Task 2 decision says "pursue"

- [ ] **Step 1: Add interleaved B extraction helper**

Add a new extraction function that stores B in interleaved format instead of row-major:
```cpp
// Extract 128×128 B block in VNNI-friendly interleaved format.
// Instead of B_flat[r][c] (row-major), store as 16-column panels:
// For each 32×32 sub-block at grid position (br, bc):
//   Panel 0: columns bc*32+0..15,  interleaved across all 32 rows of K
//   Panel 1: columns bc*32+16..31, interleaved across all 32 rows of K
static inline void extract_B_vnni(
    const char * weight_data, size_t nb01, size_t nb00,
    int nj, int kk, bool is_f16, float * B_vnni)
{
    constexpr int LB = 128;
    if (is_f16) {
        for (int r = 0; r < LB; ++r) {
            const char * row_src = weight_data +
                    ((int64_t)nj * LB + r) * nb01 +
                    (int64_t)kk * LB * nb00;
            const uint16_t * f16_row = (const uint16_t *)row_src;
            for (int c = 0; c < LB; c += 16) {
                __m256i f16 = _mm256_loadu_si256((const __m256i *)&f16_row[c]);
                // Store: B_vnni[(c/16)*LB*16 + r*16 + (0..15)] — interleaved
                _mm512_storeu_ps(&B_vnni[(c/16)*LB*16 + r*16], _mm512_cvtph_ps(f16));
            }
        }
    } else {
        for (int r = 0; r < LB; ++r) {
            const float * src = (const float *)(weight_data +
                    ((int64_t)nj * LB + r) * nb01 +
                    (int64_t)kk * LB * nb00);
            for (int c = 0; c < LB; c += 16) {
                __m512 vals = _mm512_loadu_ps(&src[c]);
                _mm512_storeu_ps(&B_vnni[(c/16)*LB*16 + r*16], vals);
            }
        }
    }
}
```

The interleaved layout means: for each 16-column panel within 128 columns, store all 128 rows' data interleaved (row 0 col 0..15, row 1 col 0..15, ..., row 127 col 0..15). This makes the micro-kernel's B access stride-1 within each panel.

- [ ] **Step 2: Update alphacpu_linear_combination_stride for VNNI B layout**

The U/V linear combinations access B sub-blocks with a stride. For VNNI-interleaved B, the stride changes from LB (128) to 16 (interleaved panel width). Add a variant:
```cpp
static inline void alphacpu_linear_combination_stride_vnni(
    const float* blocks[], const float* coeffs,
    float* result, int rows, int cols, int panel_width)
{
    // Same as original but block_stride = panel_width (16) instead of 128
    // Access pattern: blocks[k][r * panel_width + c] for interleaved layout
}
```

- [ ] **Step 3: Create VNNI-aware fast_large_block_multiply variant**

```cpp
static inline void alphacpu_fast_large_block_multiply_vnni(
    const float* A, const float* B_vnni, float* C)
{
    constexpr int SB = ALPHACPU_SMALL_BLOCK_ROWS;
    constexpr int LB = ALPHACPU_LARGE_BLOCK_ROWS;

    const float* A_blocks[16];
    const float* B_blocks[16];

    // A blocks: same as before (row-major 128×128)
    for (int br = 0; br < 4; ++br)
        for (int bc = 0; bc < 4; ++bc)
            A_blocks[br*4+bc] = A + br * SB * LB + bc * SB;

    // B blocks: interleaved layout, panels are 16 columns wide
    // Each sub-block at (br, bc) in the interleaved layout:
    //   starts at B_vnni + (bc*2)*(LB*16) + br*SB*16
    //   (bc*2 because each 32-col sub-block has 2 panels of 16 cols)
    for (int br = 0; br < 4; ++br)
        for (int bc = 0; bc < 4; ++bc)
            B_blocks[br*4+bc] = B_vnni + (bc*2)*(LB*16) + br*SB*16;

    // Same 49-loop, but use alphacpu_linear_combination_stride_vnni for B
    // U-combo: unchanged (A is still row-major)
    // V-combo: use vnni variant with panel_width=16
    // GEMM: unchanged (A_ws, B_ws are both 32×32 row-major after linear combos)
    // W-scatter: unchanged
}
```

- [ ] **Step 4: Wire VNNI extraction into alphacpu_mul_mat_fast_path**

Add a `B_vnni` thread-local workspace alongside `B_flat`:
```cpp
static __thread float B_vnni alignas(64)[LB * LB];
```

Use `extract_B_vnni()` instead of the row-major extraction, and pass `B_vnni` to `alphacpu_fast_large_block_multiply_vnni()`.

- [ ] **Step 5: Build and benchmark**

```bash
scp llama.cpp-integration/alphacpu_kernels.hpp llama.cpp-integration/alphacpu_mul_mat.cpp nv4090:~/WORK/llama.cpp/ggml/src/ggml-cpu/alphacpu/
ssh nv4090 "cd ~/WORK/llama.cpp && cmake --build build_alphacpu -j\$(nproc) --target llama-bench"
ssh nv4090 "cd ~/WORK/llama.cpp && LD_LIBRARY_PATH=build_alphacpu/bin ./build_alphacpu/bin/llama-bench -m /data/shazihan/WORK/models/gguf/pruned-llama-2-7b-wanda_owl-fp16.gguf -p 4096 -n 1 -t 32 -r 3 --no-warmup -o md"
```

Expected: pp4096 t/s improves by 5-15% depending on bottleneck.

- [ ] **Step 6: Revert if no improvement, commit if beneficial**

If t/s < baseline (75.42): revert VNNI changes.
If t/s > baseline: commit with VNNI enabled.

- [ ] **Step 7: Commit (if beneficial)**

```bash
git add llama.cpp-integration/alphacpu_kernels.hpp llama.cpp-integration/alphacpu_mul_mat.cpp optimized/benchmark_raw_data.md
git commit -m "feat: VNNI-friendly interleaved B layout for micro-kernel

Interleave B by 16-column panels for stride-1 access in hot loop.
Separate linear_combination_stride_vnni for interleaved B blocks.

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>"
```

---

### Task 5: Final E2E Benchmark

**Files:**
- Modify: `optimized/benchmark_raw_data.md`

- [ ] **Step 1: Run full e2e sweep with all optimizations applied**

```bash
ssh nv4090 "cd ~/WORK/llama.cpp && for p in 512 1024 2048 4096; do echo \"--- pp\$p ---\" && LD_LIBRARY_PATH=build_alphacpu/bin ./build_alphacpu/bin/llama-bench -m /data/shazihan/WORK/models/gguf/pruned-llama-2-7b-wanda_owl-fp16.gguf -p \$p -n 1 -t 32 -r 3 --no-warmup -o md; done"
```

- [ ] **Step 2: Run stock baseline for fair comparison**

```bash
ssh nv4090 "cd ~/WORK/llama.cpp && for p in 512 1024 2048 4096; do echo \"--- pp\$p ---\" && LD_LIBRARY_PATH=build_baseline/bin ./build_baseline/bin/llama-bench -m /data/shazihan/WORK/models/gguf/pruned-llama-2-7b-wanda_owl-fp16.gguf -p \$p -n 1 -t 32 -r 3 --no-warmup -o md; done"
```

- [ ] **Step 3: Record final results in benchmark_raw_data.md section 18**

Compare against section 16 baseline. Record the cumulative progression:
```
| Milestone | pp512 | pp4096 | Notes |
|-----------|-------|--------|-------|
| No B-packing (sec 16) | 66-85 | 75.42 | 0.57-0.94× |
| + Block dispatch (sec 18) | ... | ... | ... |
| + VNNI layout (sec 18) | ... | ... | ... |
```

- [ ] **Step 4: Commit final results**

```bash
git add optimized/benchmark_raw_data.md
git commit -m "bench: final e2e results with kernel optimizations (section 18)

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>"
```
