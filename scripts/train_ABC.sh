#!/usr/bin/env bash
# Experiment 2: joint policy trained on scenes A+B+C with the *same*
# architecture and hyperparameters as experiment 1 (run on the H100 machine).
# Usage: bash scripts/train_ABC.sh [DATA_ROOT]
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT=${1:-/aqi/yishihong/hw3}
export SWANLAB_API_KEY=${SWANLAB_API_KEY:?please export SWANLAB_API_KEY first}

python src/train.py \
    --data-root "${DATA_ROOT}" \
    --scenes A B C \
    --run-name act_ABC \
    --steps 100000 \
    --batch-size 64 \
    --num-workers 16
