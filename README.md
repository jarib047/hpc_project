# Representation-Guided 2:4 Sparsification

Research prototype for comparing dense, weight-guided, representation-guided, and hybrid 2:4 semi-structured sparsification for transformer linear layers.

The first target is BERT-style GLUE fine-tuning with strict 2:4 masks on MLP linear layers. Representation scoring is intentionally delegated to the preexisting EfficientRED module instead of duplicating that implementation in this repo.

## Quick Start

```bash
pip install -r requirements.txt

python -m src.training.train \
  --model bert-base-uncased \
  --task mrpc \
  --method weight_2of4 \
  --target_layers mlp \
  --epochs 1 \
  --split_scheme efficientred \
  --output_dir outputs/weight_mrpc_efficientred_split
```

For representation-guided masking, point the CLI at your EfficientRED scorer module:

```bash
python -m src.training.train \
  --model bert-base-uncased \
  --task mrpc \
  --method repr_2of4 \
  --repr_module efficientred.representation \
  --repr_score activation_l1 \
  --target_layers mlp \
  --epochs 1 \
  --split_scheme efficientred \
  --output_dir outputs/repr_mrpc_efficientred_split
```

The module should expose either:

```python
score_hidden_dims(model, layer_name, dataloader, method="activation_l1") -> torch.Tensor
```

or:

```python
score_layer(model, layer_name, dataloader, method="activation_l1") -> torch.Tensor
```

The local sibling `EfficientRED/representation.py` provides this API for calibration-time
input-activation scores (`activation_l1` and `activation_var`). The trajectory metrics in
`EfficientRED/scoring_utils.py` (`displacement`, `displacement_l2`, `velocity`) still require
checkpoint/reference hidden-state snapshots and are intentionally kept separate from the
one-shot hpc_project mask builder.

To compare against EfficientRED-style validation/test numbers, use its deterministic split of
the GLUE validation set for each method:

```bash
python -m src.training.train \
  --model bert-base-uncased \
  --task mrpc \
  --method weight_2of4 \
  --target_layers mlp \
  --epochs 1 \
  --split_scheme efficientred \
  --output_dir outputs/weight_mrpc_efficientred_split

python -m src.training.train \
  --model bert-base-uncased \
  --task mrpc \
  --method repr_2of4 \
  --repr_module efficientred.representation \
  --repr_score activation_l1 \
  --target_layers mlp \
  --epochs 1 \
  --split_scheme efficientred \
  --output_dir outputs/repr_mrpc_efficientred_split
```

For the EfficientRED-style frozen-backbone baseline, use:

```bash
python -m src.training.train \
  --model bert-base-uncased \
  --task mrpc \
  --method efficientred \
  --target_layers mlp \
  --epochs 1 \
  --split_scheme efficientred \
  --output_dir outputs/efficientred_mrpc_efficientred_split
```

Experimental activation sparsification over FFN outputs is also available:

```bash
python -m src.training.train \
  --model bert-base-uncased \
  --task mrpc \
  --method ffn_output_2of4 \
  --target_layers mlp \
  --epochs 1 \
  --output_dir outputs/ffn_output_2of4_mrpc
```

This masks the 768-dimensional tensor entering each FFN `output.LayerNorm`.
It is an activation-sparsity experiment; it does not by itself convert the
following layer's weights into a sparse Tensor Core execution path.

To use the same FFN-output mask on the rows of each FFN output projection
weight matrix, use:

```bash
python -m src.training.train \
  --model bert-base-uncased \
  --task mrpc \
  --method ffn_output_weight_2of4 \
  --target_layers mlp \
  --epochs 1 \
  --output_dir outputs/ffn_output_weight_2of4_mrpc
```

This zeros selected rows of `bert.encoder.layer.N.output.dense.weight` and
their matching bias terms. It is output-channel sparsity, not the usual
input-axis 2:4 layout used by NVIDIA sparse Tensor Core GEMM kernels.

For a soft-threshold representation 2:4 variant, use:

```bash
python -m src.training.train \
  --model bert-base-uncased \
  --task mrpc \
  --method repr_soft_2of4 \
  --repr_module efficientred.representation \
  --repr_score activation_l1 \
  --target_layers mlp \
  --epochs 1 \
  --output_dir outputs/repr_soft_2of4_mrpc
```

This subtracts the 2nd-smallest representation score inside each group of 4
and clamps negatives to zero, giving a continuous sparse mask with two active
entries per 4-block when scores are distinct.

For an activation-aware per-weight 2:4 mask, use:

```bash
python -m src.training.train \
  --model bert-base-uncased \
  --task mrpc \
  --method repr_weight_2of4 \
  --repr_module efficientred.representation \
  --repr_score activation_l1 \
  --target_layers mlp \
  --epochs 1 \
  --output_dir outputs/repr_weight_2of4_mrpc
```

This scores each weight as `abs(weight[i,j]) * activation_l1[j]`, then keeps
the top 2 weights in every group of 4 per output row.

For a weight 2:4 run with FFN GELU replaced by squared ReLU, use:

```bash
python -m src.training.train \
  --model bert-base-uncased \
  --task mrpc \
  --method weight_2of4_relu2 \
  --target_layers mlp \
  --epochs 1 \
  --output_dir outputs/weight_2of4_relu2_mrpc
```

This uses ordinary weight-magnitude 2:4 masks and replaces each BERT
`intermediate_act_fn` with `relu(x)^2`.

For a warmup drift-based representation mask, use:

```bash
python -m src.training.train \
  --model bert-base-uncased \
  --task mrpc \
  --method repr_drift_2of4 \
  --target_layers mlp \
  --drift_warmup_epochs 1 \
  --epochs 1 \
  --output_dir outputs/repr_drift_2of4_mrpc
```

This trains a frozen-backbone reference model for the warmup epoch, trains a
normal target model for the warmup epoch, computes per-layer L1 input-activation
drift on calibration batches, builds strict 2:4 masks from that drift, and then
continues fine-tuning the masked target model.

For a per-weight drift mask, use:

```bash
python -m src.training.train \
  --model bert-base-uncased \
  --task mrpc \
  --method repr_drift_weight_2of4 \
  --target_layers mlp \
  --drift_warmup_epochs 1 \
  --epochs 1 \
  --output_dir outputs/repr_drift_weight_2of4_mrpc
```

This scores each weight as `abs(weight[i,j]) * activation_drift_l1[j]`, where
the drift score comes from EfficientRED's L1 pairwise hidden-state scorer.

## Layout

- `src/pruning/block_utils.py`: strict 2:4 grouping and validity checks.
- `src/pruning/weight_scores.py`: local weight saliency baselines.
- `src/pruning/mask_builders.py`: weight, EfficientRED-backed representation, and hybrid mask builders.
- `src/models/sparse_wrappers.py`: masked linear wrapper and model patching utilities.
- `src/training/train.py`: config/CLI-driven GLUE fine-tuning entry point.
- `src/systems/benchmark_dense.py`: task-level latency benchmark.
- `src/systems/benchmark_sparse.py`: masked dense and optional PyTorch semi-structured benchmark path.

## Current Scope

This scaffold prioritizes correctness and reproducibility:

- strict 2:4 validation
- saved masks and scores
- CSV experiment logging
- modular layer selection
- representation scoring imported from EfficientRED rather than reimplemented

The vendor sparse execution path is isolated under `src/systems/` and safely falls back when the runtime lacks NVIDIA/PyTorch support.
