# Optimized Baseline (frozen)

Clean fp32 baseline of the optimized AlphaCPU implementation.
Git tag: `optimized-baseline` → commit `23c7278`.

## Contents

- OpenMP parallelism (replaces TBB + pthread affinity from original baseline)
- Handwritten AVX-512 FP32 GEMM micro-kernels (16×16, 32×32, 64×64)
- AlphaTensor 49-multiplication macro-block decomposition
- Edge handling for arbitrary M dimensions
- Block-size sweep harness
- No external dependencies beyond OpenMP and libm

## Build

```bash
cd optimized-baseline
./compile_opt.sh
```

Requires: g++ with AVX-512F + AVX-512DQ support.

## Relationship

- `baseline/` — Original MKL + TBB implementation (preserved)
- `optimized-baseline/` — First optimized rewrite (this folder, frozen)
- `optimized/` — Active development with further optimizations

## Frozen

This folder is a snapshot of the initial optimized rewrite. It is not
modified — all further optimization work happens in `optimized/`.
