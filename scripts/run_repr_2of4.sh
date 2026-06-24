#!/usr/bin/env bash
set -euo pipefail

tasks=(sst2 mrpc rte qnli)

for task in "${tasks[@]}"; do
  echo "Running repr_2of4 on ${task}"
  CUDA_VISIBLE_DEVICES=3 python -m src.training.train \
    --model bert-base-uncased \
    --task "${task}" \
    --method repr_2of4 \
    --repr_module efficientred.representation \
    --repr_score activation_l1 \
    --target_layers mlp \
    --epochs 3 \
    --output_dir "outputs/repr_2of4/${task}"
done
