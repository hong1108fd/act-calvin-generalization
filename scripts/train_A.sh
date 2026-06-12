#!/usr/bin/env bash
# Experiment 1: base policy trained on scene A only (run on the H100 machine).
# Usage: bash scripts/train_A.sh [DATA_ROOT]
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT=${1:-/aqi/yishihong/hw3}
# datasets-library cache on fast local disk (the first run converts the parquet
# files to arrow once; networked filesystems can also break its file locking)
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-/tmp/hf_datasets_cache}
# all data is local; never fall back to the HuggingFace Hub
export HF_HUB_OFFLINE=1
# avoid writing .pyc files (hangs on some networked filesystems)
export PYTHONDONTWRITEBYTECODE=1
export SWANLAB_API_KEY=${SWANLAB_API_KEY:?please export SWANLAB_API_KEY first}

python src/train.py \
    --data-root "${DATA_ROOT}" \
    --scenes A \
    --run-name act_A \
    --steps 100000 \
    --batch-size 64 \
    --num-workers 16
