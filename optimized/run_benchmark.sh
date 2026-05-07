#!/bin/bash
set -euo pipefail

REMOTE_DIR="/data/shazihan/WORK/alphacpu"

cd "$REMOTE_DIR/optimized"

SHAPES=(
    "512 4096 4096"
    "512 4096 11008"
    "512 11008 4096"
    "512 8192 8192"
    "512 8192 28672"
)

BLOCK_SIZES=(16 32 64)

for shape in "${SHAPES[@]}"; do
    read -r M N K <<< "$shape"
    echo "========================================"
    echo "Shape: M=$M N=$N K=$K"
    for bs in "${BLOCK_SIZES[@]}"; do
        CXXFLAGS="-std=c++17 -O3 -march=native -mavx512f -mavx512dq -fopenmp -funroll-loops -ffast-math"
        g++ $CXXFLAGS -DSMALL_BLOCK_ROWS=$bs -DSMALL_BLOCK_COLS=$bs -I. alphaCPU_opt.cpp -o alphaCPU_opt -lgomp -lpthread -lm
        python3 "$REMOTE_DIR/baseline/generate_input.py" $M $N $K > /dev/null 2>&1 || true
        result=$(./alphaCPU_opt "$REMOTE_DIR/baseline/matrix_A_${M}x${N}.csv" $M $N $K | grep "median=")
        echo "  Block=$bs -> $result"
    done
done
