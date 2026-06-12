#!/usr/bin/env bash
# Experiment 3: zero-shot evaluation of both trained policies on the unseen
# scene D, plus an in-domain reference on held-out scene-A episodes.
# Usage: bash scripts/eval_D.sh [DATA_ROOT]
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT=${1:-/aqi/yishihong/hw3}

for run in act_A act_ABC; do
    # zero-shot on the *unseen* scene D
    python src/eval_offline.py \
        --checkpoint "outputs/${run}/best" \
        --data-root "${DATA_ROOT}" \
        --scenes D \
        --n-episodes 500 \
        --run-name "${run}"

    # in-domain reference: held-out validation episodes of scene A
    python src/eval_offline.py \
        --checkpoint "outputs/${run}/best" \
        --data-root "${DATA_ROOT}" \
        --scenes A \
        --in-domain-val \
        --n-episodes 200 \
        --run-name "${run}"
done

python src/plot_eval.py --eval-dir outputs/eval --out assets/eval
