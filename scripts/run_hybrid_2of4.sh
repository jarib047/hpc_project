#!/usr/bin/env bash
set -euo pipefail

tasks=(sst2 mrpc rte qnli)

for task in "${tasks[@]}"; do
  echo "Running hybrid_2of4 on ${task}"
  CUDA_VISIBLE_DEVICES=1 python -m src.training.train \
    --model bert-base-uncased \
    --task "${task}" \
    --method hybrid_2of4 \
    --repr_module efficientred.representation \
    --repr_score activation_l1 \
    --weight_score magnitude \
    --hybrid_rule normalized_sum \
    --target_layers mlp \
    --epochs 3 \
    --output_dir "outputs/hybrid_2of4/${task}"
done
