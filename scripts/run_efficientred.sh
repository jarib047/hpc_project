#!/usr/bin/env bash
set -euo pipefail

tasks=(sst2 mrpc rte qnli)

for task in "${tasks[@]}"; do
  echo "Running efficientred on ${task}"
  CUDA_VISIBLE_DEVICES=1 python -m src.training.train \
    --model bert-base-uncased \
    --task "${task}" \
    --method efficientred \
    --target_layers mlp \
    --epochs 3 \
    --output_dir "outputs/efficientred/${task}"
done
