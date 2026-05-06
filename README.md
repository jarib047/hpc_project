# Representation-Guided 2:4 Sparsification

Research prototype for comparing dense, weight-guided, representation-guided, and hybrid 2:4 semi-structured sparsification for transformer linear layers.

The first target is BERT-style GLUE fine-tuning with strict 2:4 masks on MLP linear layers. Representation scoring is intentionally delegated to the preexisting EfficientRED module instead of duplicating that implementation in this repo.

## Quick Start

```bash
pip install -r requirements.txt

python -m src.training.train ^
  --model bert-base-uncased ^
  --task sst2 ^
  --method weight_2of4 ^
  --target_layers mlp ^
  --epochs 1 ^
  --output_dir outputs/weight_sst2
```

For representation-guided masking, point the CLI at your EfficientRED scorer module:

```bash
python -m src.training.train ^
  --method repr_2of4 ^
  --repr_module efficientred.representation ^
  --repr_score displacement_l1
```

The module should expose either:

```python
score_hidden_dims(model, layer_name, dataloader, method="activation_l1") -> torch.Tensor
```

or:

```python
score_layer(model, layer_name, dataloader, method="activation_l1") -> torch.Tensor
```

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
