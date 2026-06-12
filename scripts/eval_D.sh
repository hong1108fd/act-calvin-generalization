#!/usr/bin/env bash
# Experiment 3: zero-shot evaluation of both trained policies on the unseen
# scene D, plus an in-domain reference on held-out scene-A episodes.
# Usage: bash scripts/eval_D.sh [DATA_ROOT]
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
