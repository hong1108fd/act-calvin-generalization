#!/usr/bin/env bash
# One-shot environment setup (works on both CPU and GPU machines).
# Usage: bash scripts/setup_env.sh
set -euo pipefail

ENV_NAME=${ENV_NAME:-lerobot_act}

source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda env list | grep -q "^${ENV_NAME} "; then
    conda create -n "${ENV_NAME}" python=3.10 -y
fi
conda activate "${ENV_NAME}"

pip install -r "$(dirname "$0")/../requirements.txt"

python - <<'EOF'
import torch, lerobot, swanlab
print("torch", torch.__version__, "cuda:", torch.cuda.is_available())
print("lerobot", lerobot.__version__)
print("swanlab", swanlab.__version__)
EOF
echo "[setup] done. Activate with: conda activate ${ENV_NAME}"
