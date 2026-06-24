#!/usr/bin/env bash
set -euo pipefail

tasks=(sst2 mrpc rte qnli)

for task in "${tasks[@]}"; do
  echo "Running ffn_output_weight_2of4 on ${task}"
  CUDA_VISIBLE_DEVICES=1 python -m src.training.train \
    --model bert-base-uncased \
    --task "${task}" \
    --method ffn_output_weight_2of4 \
    --target_layers mlp \
    --epochs 3 \
    --output_dir "outputs/ffn_output_weight_2of4/${task}"
done
