#!/bin/bash
set -euo pipefail

REMOTE_HOST="nv4090"
REMOTE_DIR="~/WORK/alphacpu"

if [ $# -lt 4 ]; then
    echo "Usage: $0 <matrix_a_csv_path> <M> <N> <K>"
    echo "  matrix_a_csv_path: path relative to project root (e.g. baseline/matrix_A_1024x1024.csv)"
    exit 1
fi

MATRIX_PATH="$1"
M="$2"
N="$3"
K="$4"

echo "Building on ${REMOTE_HOST} ..."
ssh "${REMOTE_HOST}" "cd ${REMOTE_DIR}/baseline && ./compile.sh"

echo "Running AlphaCPU ..."
ssh "${REMOTE_HOST}" "cd ${REMOTE_DIR}/baseline && ./alphaCPU ${MATRIX_PATH} ${M} ${N} ${K}"
