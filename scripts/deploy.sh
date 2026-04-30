#!/bin/bash
set -euo pipefail

REMOTE_HOST="nv4090"
REMOTE_DIR="~/WORK/alphacpu"

echo "Syncing local workspace to ${REMOTE_HOST}:${REMOTE_DIR} ..."
rsync -avz --delete \
  --exclude='.git' \
  --exclude='.claude' \
  --exclude='*.csv' \
  --exclude='baseline/alphaCPU' \
  --exclude='__pycache__' \
  --exclude='*.o' \
  ./ "${REMOTE_HOST}:${REMOTE_DIR}/"

echo "Done."
