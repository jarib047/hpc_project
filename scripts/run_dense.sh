#!/usr/bin/env bash
set -euo pipefail

tasks=(sst2 mrpc rte qnli)
# tasks=(mnli cola qqp rte)

for task in "${tasks[@]}"; do
  echo "Running dense baseline on ${task}"
  CUDA_VISIBLE_DEVICES=1 python -m src.training.train \
    --model bert-base-uncased \
    --task "${task}" \
    --method dense \
    --target_layers mlp \
    --epochs 3 \
    --output_dir "outputs/dense/${task}"
done
