# AlphaCPU Optimization Benchmark Results

## Block/Grid Exploration (2026-05-07)

Hardware: Intel Xeon Platinum 8358P @ 2.60GHz, AVX-512F + AVX-512DQ
Build: g++ -O3 -march=native -mavx512f -mavx512dq -fopenmp

### Target LLM Shapes

| Shape | Block=16 | Block=32 | Block=64 | Winner |
|-------|----------|----------|----------|--------|
| 512×4096×4096 (7B attn) | 34.36 ms, 500 GFLOPS | **23.65 ms, 726 GFLOPS** | 34.07 ms, 504 GFLOPS | **32** |
| 512×4096×11008 (7B FFN up) | 80.79 ms, 571 GFLOPS | 51.66 ms, 894 GFLOPS | **40.05 ms, 1153 GFLOPS** | **64** |
| 512×11008×4096 (7B FFN down) | 78.20 ms, 590 GFLOPS | **48.19 ms, 958 GFLOPS** | 82.99 ms, 556 GFLOPS | **32** |
| 512×8192×8192 (70B attn) | 114.18 ms, 602 GFLOPS | **68.87 ms, 998 GFLOPS** | 70.25 ms, 978 GFLOPS | **32** |
| 512×8192×28672 (70B FFN up) | 426.17 ms, 564 GFLOPS | 246.94 ms, 974 GFLOPS | **226.00 ms, 1064 GFLOPS** | **64** |

### Analysis

- **Block=16** never wins. Too much overhead per tile (too many small macro-blocks).
- **Block=32** wins on 3/5 shapes: attention projections and FFN down.
- **Block=64** wins on 2/5 shapes: FFN up projections (large K dimension).
- The optimal block size depends on the matrix shape, particularly the K dimension.
- For FFN up projections where K is large (11008, 28672), block=64 amortizes the per-tile overhead better.
- **Recommendation:** Keep **block=32 as default** (best compromise), with optional block=64 for large-K shapes.

### Baseline Comparison (1024×1024×1024)

| Version | Time | GFLOPS | Deps |
|---------|------|--------|------|
| Baseline (MKL+TBB) | ~16.8 ms actual | ~128 | MKL, TBB, libnuma |
| Optimized (block=32) | **6.0 ms** | **358** | None |
| Speedup | **2.8×** | **2.8×** | **-3 deps** |

### Edge Handling Validation

Tested M values: 1, 31, 33, 127, 129, 511, 513 (N=K=4096)
All passed with max diff < 5e-4.

### INT8 Feasibility Study

**Method:** Random 128×128 A/B in [-1, 1], quantized to int8 with scale=127, run AlphaTensor int32 decomposition, dequantize with 1/127², compare to fp32 naive reference.

**Results:**
- AlphaTensor int32 vs naive int32: **max_int32_diff = 0** (exact integer arithmetic)
- Dequantized vs fp32 reference: **max_diff ≈ 0.084**, **max_abs_ref ≈ 17.2**
- Relative error spikes on near-zero elements; absolute error is ~0.5% of output range

**Conclusion:**
- The 49-multiplication decomposition is **exactly correct in int32 arithmetic**.
- Quantization error is bounded and acceptable for typical LLM activation magnitudes.
- Current int8 path is scalar-only; vectorization (AVX-512 int8/DP instructions) would be needed for performance parity with fp32.
- **Feasible for llama.cpp deployment**, pending AVX-512 int8 micro-kernel and optimized linear combination kernels.
