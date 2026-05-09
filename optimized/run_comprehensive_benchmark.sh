#!/bin/bash
# Comprehensive shape/block benchmark for AlphaTensor FP32 kernel.
# Tests multiple model shapes, M values, and block sizes.
# Output: benchmark_comprehensive.csv
#
# Usage: bash run_comprehensive_benchmark.sh
# Prerequisites: g++ with AVX-512, Python 3, the remote server must be reachable.
set -eu

OUTPUT_CSV="benchmark_comprehensive.csv"
CXX="g++"
CXXFLAGS_BASE="-std=c++17 -O3 -march=native -mtune=native -mavx512f -mavx512dq -fopenmp -funroll-loops -ffast-math -I."
LIBS="-lgomp -lpthread -lm"
WARMUP=3
REPS=15

BLOCK_SIZES="16 32 64"

# (label, N, K) — names and dimensions for each model layer
SHAPES=(
    # Llama-2 7B
    "llama2_7b_attn       4096  4096"
    "llama2_7b_ffn_up     4096  11008"
    "llama2_7b_ffn_down   11008 4096"
    # Llama-2 70B
    "llama2_70b_attn      8192  8192"
    "llama2_70b_ffn_up    8192  28672"
    "llama2_70b_ffn_down  28672 8192"
    # Qwen-2.5 7B
    "qwen25_7b_attn       3584  3584"
    "qwen25_7b_ffn_up     3584  18944"
    "qwen25_7b_ffn_down   18944 3584"
    # Qwen-2.5 14B
    "qwen25_14b_attn      5120  5120"
    "qwen25_14b_ffn_up    5120  13824"
    "qwen25_14b_ffn_down  13824 5120"
    # Qwen-2.5 72B
    "qwen25_72b_attn      8192  8192"
    "qwen25_72b_ffn_up    8192  29568"
    "qwen25_72b_ffn_down  29568 8192"
)

# M values: decode (1), small batch (128), typical prefill (256, 512)
M_VALUES="1 128 256 512"

# -------------------------------------------------------------------
# CSV header
# -------------------------------------------------------------------
echo "block_size,M,N,K,label,median_ms,min_ms,max_ms,gflops,validation" > "$OUTPUT_CSV"

# -------------------------------------------------------------------
# Build once per block size, then run all shapes
# -------------------------------------------------------------------
for BS in $BLOCK_SIZES; do
    echo "=== Building with SMALL_BLOCK_ROWS=$BS SMALL_BLOCK_COLS=$BS ==="
    BINARY="./alphaCPU_opt_bs${BS}"
    $CXX $CXXFLAGS_BASE -DSMALL_BLOCK_ROWS=$BS -DSMALL_BLOCK_COLS=$BS \
        alphaCPU_opt.cpp -o "$BINARY" $LIBS

    for shape in "${SHAPES[@]}"; do
        read -r LABEL N K <<< "$shape"
        echo "  shape=$LABEL N=$N K=$K"

        # Generate CSV for matrix A (max M × N).  Use one CSV per N to avoid
        # regenerating for different M values.
        MAX_M=$(echo "$M_VALUES" | tr ' ' '\n' | sort -n | tail -1)
        CSV_FILE="bench_A_${N}.csv"
        if [ ! -f "$CSV_FILE" ]; then
            python3 -c "
import random, sys
random.seed(12345)
M=$MAX_M
N=$N
for r in range(M):
    print(','.join(str(random.uniform(0,1)) for _ in range(N)))
" > "$CSV_FILE"
        fi

        for M in $M_VALUES; do
            # run benchmark, capture output (binary exits 1 on validation failure — ignore)
            out=$("$BINARY" "$CSV_FILE" "$M" "$N" "$K" 2>&1) || true
            median=$(echo "$out" | grep -o 'median=[0-9.]*' | cut -d= -f2)
            min_t=$(echo "$out"  | grep -o 'min=[0-9.]*'    | cut -d= -f2)
            max_t=$(echo "$out"  | grep -o 'max=[0-9.]*'    | cut -d= -f2)
            gflops=$(echo "$out" | grep -o 'gflops=[0-9.]*' | cut -d= -f2)
            valid=$(echo "$out"  | grep -o '[0-9.e+-]\+$' | tail -1 || echo "N/A")

            echo "$BS,$M,$N,$K,$LABEL,$median,$min_t,$max_t,$gflops,$valid" >> "$OUTPUT_CSV"
            echo "    M=$M  median=${median}ms  gflops=$gflops"
        done
    done

    rm -f "$BINARY"
done

# Keep CSV files for inspection, they'll be gitignored
echo ""
echo "Done. Results in $OUTPUT_CSV"
wc -l "$OUTPUT_CSV"
