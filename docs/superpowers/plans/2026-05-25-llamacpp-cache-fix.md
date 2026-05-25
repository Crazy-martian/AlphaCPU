# Multi-Entry B_packed Cache — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the single-entry B_packed cache with a multi-entry `unordered_map` to eliminate 8.6GB alloc/free traffic per forward pass, fixing the 9-10× e2e regression.

**Architecture:** Single-file change to `alphacpu_mul_mat.cpp`. Replace the `g_B_cache` struct+global with `std::unordered_map<const void*, float*>`. Cache population is serial (thread 0 only), cache reads are lock-free after the first forward pass completes. Packed buffers persist for process lifetime.

**Tech Stack:** C++17, `std::unordered_map`, ggml thread pool, AVX-512

---

### Task 1: Implement multi-entry cache in local integration source

**Files:**
- Modify: `llama.cpp-integration/alphacpu_mul_mat.cpp`

- [ ] **Step 1: Add `<unordered_map>` include**

At line 5 (after `#include <cstdlib>`), add:
```cpp
#include <unordered_map>
```

- [ ] **Step 2: Replace the single-entry cache struct and global**

Replace lines 16-20:
```cpp
// OLD:
struct B_packed_cache_entry {
    const void * key;   // src0->data
    float      * data;  // B_packed buffer (aligned_alloc)
};
static B_packed_cache_entry g_B_cache = {nullptr, nullptr};
```

With:
```cpp
// Multi-entry cache: key = src0->data pointer, value = packed B buffer.
// Populated lazily on first encounter of each weight tensor.
// Read-only after the first forward pass — no mutex needed.
static std::unordered_map<const void*, float*> g_B_packed;
```

- [ ] **Step 3: Update the cache hit/miss logic in thread 0 setup**

Replace lines 105-136 (the `if (ith == 0)` block through end of setup):
```cpp
// OLD (lines 105-137):
    if (ith == 0) {
        const void * cache_key = src0->data;

        if (g_B_cache.key == cache_key && g_B_cache.data != nullptr) {
            // Cache hit — same weight tensor as last call
        } else {
            // Cache miss — free old entry, pack new one
            free(g_B_cache.data);

            const bool   src0_is_f16 = (src0->type == GGML_TYPE_F16);
            const size_t nb01        = src0->nb[1];
            const size_t nb00        = src0->nb[0];
            const size_t total_bytes = (size_t)K_blocks * N_blocks * LB * LB * sizeof(float);

            float * B_packed = (float *)aligned_alloc(64, total_bytes);
            if (!B_packed) {
                ggml_abort(__FILE__, __LINE__, "AlphaCPU: B_packed alloc failed");
            }

            for (int kk = 0; kk < K_blocks; ++kk) {
                for (int nj = 0; nj < N_blocks; ++nj) {
                    float * B_dst = B_packed +
                            ((size_t)kk * N_blocks + nj) * LB * LB;
                    pack_B_block((const char *)src0->data, nb01, nb00,
                                 nj, kk, LB, src0_is_f16, B_dst);
                }
            }

            g_B_cache.key  = cache_key;
            g_B_cache.data = B_packed;
        }

        ggml_threadpool_chunk_set(params->threadpool, nth);
    }
```

With:
```cpp
    if (ith == 0) {
        const void * cache_key = src0->data;

        auto it = g_B_packed.find(cache_key);
        if (it == g_B_packed.end()) {
            // Cache miss — first time seeing this weight tensor
            const bool   src0_is_f16 = (src0->type == GGML_TYPE_F16);
            const size_t nb01        = src0->nb[1];
            const size_t nb00        = src0->nb[0];
            const size_t total_bytes = (size_t)K_blocks * N_blocks * LB * LB * sizeof(float);

            float * B_packed = (float *)aligned_alloc(64, total_bytes);
            if (!B_packed) {
                ggml_abort(__FILE__, __LINE__, "AlphaCPU: B_packed alloc failed");
            }

            for (int kk = 0; kk < K_blocks; ++kk) {
                for (int nj = 0; nj < N_blocks; ++nj) {
                    float * B_dst = B_packed +
                            ((size_t)kk * N_blocks + nj) * LB * LB;
                    pack_B_block((const char *)src0->data, nb01, nb00,
                                 nj, kk, LB, src0_is_f16, B_dst);
                }
            }

            g_B_packed[cache_key] = B_packed;
        }

        ggml_threadpool_chunk_set(params->threadpool, nth);
    }
```

- [ ] **Step 4: Update the B_packed pointer read after the barrier**

Replace line 142:
```cpp
// OLD:
    const float * B_packed = g_B_cache.data;
```

With:
```cpp
    const float * B_packed = g_B_packed.find(src0->data)->second;
```

Note: This runs after the barrier, so `ith` may not be 0. But `src0->data` is guaranteed to be in the map at this point because thread 0 populated it before the barrier. The `find()` is safe because all threads only read the map after thread 0 has finished all insertions for the current call.

- [ ] **Step 5: Verify the file compiles locally**

The local machine lacks AVX-512, so we only check syntax:
```bash
g++ -std=c++17 -fsyntax-only -I. llama.cpp-integration/alphacpu_mul_mat.cpp 2>&1
```
Expected: failure due to missing `ggml.h` and `ggml-cpu-impl.h` (expected — we're checking syntax only for the cache changes, not full compilation).

- [ ] **Step 6: Commit local changes**

```bash
git add llama.cpp-integration/alphacpu_mul_mat.cpp
git commit -m "feat: multi-entry B_packed cache in AlphaCPU mul_mat dispatch

Replace single-entry g_B_cache with std::unordered_map keyed by weight pointer.
Eliminates 8.6GB alloc/free traffic per forward pass (128 weights × 67MB each).
Packed buffers persist for process lifetime, populated lazily on first encounter.

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>"
```

---

### Task 2: Copy updated integration file to server and rebuild

**Files:**
- Copy: `llama.cpp-integration/alphacpu_mul_mat.cpp` → `nv4090:~/WORK/llama.cpp/ggml/src/ggml-cpu/alphacpu/alphacpu_mul_mat.cpp`

- [ ] **Step 1: Copy the updated file to the server**

```bash
scp llama.cpp-integration/alphacpu_mul_mat.cpp nv4090:~/WORK/llama.cpp/ggml/src/ggml-cpu/alphacpu/alphacpu_mul_mat.cpp
```

- [ ] **Step 2: Rebuild the AlphaCPU llama.cpp**

```bash
ssh nv4090 "cd ~/WORK/llama.cpp && cmake --build build_alphacpu -j\$(nproc) --target llama-bench 2>&1"
```
Expected: Build succeeds with no errors.

- [ ] **Step 3: Verify AlphaCPU symbols still present in the shared library**

```bash
ssh nv4090 "nm -D ~/WORK/llama.cpp/build_alphacpu/bin/libggml-cpu.so | grep alphacpu"
```
Expected output:
```
00000000000eb0d0 T alphacpu_can_handle
00000000000eb140 T alphacpu_mul_mat_fast_path
```

---

### Task 3: Run e2e benchmarks and verify the fix

**Files:**
- Modify: `optimized/benchmark_raw_data.md` (append results)

- [ ] **Step 1: Run AlphaCPU e2e sweep (pp512/1024/2048/4096, tg1)**

```bash
ssh nv4090 "cd ~/WORK/llama.cpp && for p in 512 1024 2048 4096; do echo \"--- pp\$p ---\" && LD_LIBRARY_PATH=build_alphacpu/bin:\$LD_LIBRARY_PATH ./build_alphacpu/bin/llama-bench -m /data/shazihan/WORK/models/gguf/pruned-llama-2-7b-wanda_owl-fp16.gguf -p \$p -n 1 -t 32 -r 3 --no-warmup -o md 2>&1; done"
```

- [ ] **Step 2: Run stock baseline e2e sweep for comparison**

```bash
ssh nv4090 "cd ~/WORK/llama.cpp && for p in 512 1024 2048 4096; do echo \"--- pp\$p ---\" && LD_LIBRARY_PATH=build_baseline/bin:\$LD_LIBRARY_PATH ./build_baseline/bin/llama-bench -m /data/shazihan/WORK/models/gguf/pruned-llama-2-7b-wanda_owl-fp16.gguf -p \$p -n 1 -t 32 -r 3 --no-warmup -o md 2>&1; done"
```

- [ ] **Step 3: Record results in benchmark_raw_data.md**

Append a new section 15 with the comparison table. Expected: AlphaCPU at least comparable to stock, ideally 1.1×+ on prefill.

If AlphaCPU is still significantly behind stock, do NOT record the results yet — investigate first (check if cache hits are happening, verify no other bottleneck was introduced).

- [ ] **Step 4: Deploy updated benchmark data back to local repo**

```bash
scp nv4090:~/WORK/alphacpu/optimized/benchmark_raw_data.md optimized/benchmark_raw_data.md
```

- [ ] **Step 5: Commit results**

```bash
git add optimized/benchmark_raw_data.md
git commit -m "bench: post-cache-fix e2e inference results (section 15)

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>"
```
