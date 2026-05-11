#!/bin/bash
set -euo pipefail

CXX=${CXX:-g++}
CXXFLAGS="-std=c++17 -O3 -march=native -mtune=native -mavx512f -mavx512dq"
CXXFLAGS="$CXXFLAGS -fopenmp -funroll-loops -ffast-math"
# Note: -DUSE_BF16_GEMM requires -mavx512bf16 and CPU support (not available on 8358P)

# No MKL, no TBB, no NUMA
LIBS="-lgomp -lpthread -lm"

echo "Building optimized AlphaCPU..."
$CXX $CXXFLAGS -I. alphaCPU_opt.cpp -o alphaCPU_opt $LIBS

echo "Build successful: optimized/alphaCPU_opt"
