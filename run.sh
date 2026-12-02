#!/usr/bin/env bash
set -euo pipefail

CONFIG=${CONFIG:-configs/train_config.py:aegis}
SCRIPT=${SCRIPT:-launcher/examples/train_offline.py}

ENV_IDS=(
  0 4 8 12
  17 19 20
  22 26 23 24 21
)
SEEDS=(0 1 2)

for env_id in "${ENV_IDS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    echo "Running env_id=${env_id}, seed=${seed}"
    python "$SCRIPT" \
      --env_id "$env_id" \
      --config "$CONFIG" \
      --config.seed="$seed"
  done
done
