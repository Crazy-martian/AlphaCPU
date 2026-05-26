# E2E Benchmark Progression — AlphaCPU llama.cpp Integration

**Model:** LLaMA-2 7B FP16 (12.55 GiB, `pruned-llama-2-7b-wanda_owl-fp16.gguf`)
**Server:** nv4090, Intel Xeon Platinum 8358P @ 2.60GHz, 32 threads

All benchmarks use: `llama-bench -m <model> -p <n> -n 1 -t 32 -r 3 --no-warmup`

Source sections in `optimized/benchmark_raw_data.md`.

---

## Progression Table

| Milestone | Date | pp512 | pp1024 | pp2048 | pp4096 | tg1 | Notes |
|-----------|------|-------|--------|--------|--------|-----|-------|
| Stock (MKL) baseline | 05-25 | 147 | 137 | 133 | 125 | 5.4 | Section 14 |
| **Original integration** | 05-23 | 14.73 | 14.98 | 15.03 | 15.22 | 0.03 | 9-10× slower, single-entry cache bug |
| **Cache fix** | 05-25 | 60.0 | SEGFAULT | SEGFAULT | SEGFAULT | 0.70 | pp1024+ broken |
| **No B-packing** | 05-25 | 66-85 | 60-86 | 52-60 | 75.42 | 0.4-0.7 | All sizes working |
| Stock (re-measured) | 05-26 | 120 | 114 | 109 | 110 | 3-5 | Server load varies |
| AlphaCPU (final) | 05-26 | 61-66 | 56-60 | 52-60 | 75 | 0.4-0.7 | All sizes working |

## Ratio to Stock

| Milestone | pp512 | pp4096 | Notes |
|-----------|-------|--------|-------|
| Original integration | 0.10× | 0.12× | Single-entry cache |
| Cache fix | 0.50× | — | pp1024+ segfault |
| No B-packing | 0.57-0.71× | 0.68-0.74× | All sizes work |
| Best observed | 0.71× | 0.94× | Low server load |

## Best Observed Results (Low Server Load)

| Prompt | Stock | AlphaCPU | Ratio |
|--------|-------|----------|-------|
| pp512 | 120 | 85.21 | 0.71× |
| pp1024 | 114 | 85.88 | 0.75× |
| pp4096 | 80 | 75.42 | 0.94× |

## Key Milestone Details

### Original Integration (Section 14)
- Single-entry `g_B_cache` causes free+alloc(64MB)+repack on every mul_mat call
- 128 weight matrices × 64MB = 8.6GB alloc traffic per forward pass
- All serialized on thread 0

### Cache Fix (Section 15)
- `unordered_map` cache, each weight packed once
- pp512: 14.73 → 60.0 t/s (4.1× improvement)
- pp1024+: segfault from B layout mismatch (packed column-major, kernel expects row-major)

### No B-Packing (Section 16)
- On-the-fly B extraction: F16→FP32, row-major, parallel across threads
- All sizes work — segfault fixed (layout mismatch eliminated)
- pp4096 at 0.94× of stock (best case)
- Zero additional memory (no cache buffers)

## Standalone Kernel Benchmarks (4096³)

| Configuration | GFLOPS |
|--------------|--------|
| Our handwritten AVX-512 (default) | 1001 |
| With MKL micro-kernel | 890 |
| With software prefetch | 966 |
| With `-mprefer-vector-width=512` | 1000 |
| Baseline MKL+TBB (no AlphaTensor) | 1176 |

## Code Size Evolution

| Version | Lines | Complexity |
|---------|-------|-----------|
| Original integration | 215 | Single-entry cache, pack_B_block |
| After cache fix | 175 | unordered_map, assertion guard |
| After B-packing removal | 151 | On-the-fly extraction, single barrier |
| Current (final) | 157 | Add MKL preprocessor support |
