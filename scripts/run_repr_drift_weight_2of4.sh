#!/usr/bin/env bash
set -euo pipefail

tasks=(sst2 mrpc rte qnli)

for task in "${tasks[@]}"; do
  echo "Running repr_drift_weight_2of4 on ${task}"
  CUDA_VISIBLE_DEVICES=1 python -m src.training.train \
    --model bert-base-uncased \
    --task "${task}" \
    --method repr_drift_weight_2of4 \
    --target_layers mlp \
    --drift_warmup_epochs 1 \
    --epochs 3 \
    --output_dir "outputs/repr_drift_weight_2of4/${task}"
done
