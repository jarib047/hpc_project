# HPC Project Handoff

## Current Project Understanding

This repo is a research prototype for comparing dense fine-tuning, weight-guided 2:4 sparsification, and representation/activation-guided 2:4 sparsification for BERT-style GLUE fine-tuning.

The core question is whether data-dependent representation signals can choose better hardware-valid 2:4 masks than ordinary weight magnitude pruning.

Important distinction:

- The current training path is a masked dense PyTorch path for correctness/accuracy experiments.
- It does not yet provide sparse Tensor Core acceleration.
- Hardware acceleration requires valid 2:4 weight matrices plus conversion/execution through a supported sparse GEMM path.

## Environment Notes

The working folder is:

```bash
/home/bsilwal/hpc_project
```

There is also a sibling EfficientRED folder:

```bash
/home/bsilwal/EfficientRED
```

The project venv is:

```bash
/home/bsilwal/hpc_project/venv
```

Observed CUDA warning:

```text
NVIDIA driver too old (found version 12020)
```

Interpretation: installed PyTorch CUDA build is newer than the system driver supports. This is an environment mismatch, not a project code bug. Fix by either updating the driver or installing a PyTorch build compatible with the current driver.

## Data Splits

Initially, `hpc_project` only used GLUE train/validation.

Added:

```bash
--split_scheme efficientred
```

This reproduces EfficientRED's deterministic split of the GLUE validation/dev set into validation and test subsets.

For tasks `sst2`, `cola`, `stsb`, `mrpc`, `rte`:

- validation/dev set is split in half using the seed.

For `qnli`, `qqp`, `mnli`:

- EfficientRED-style validation uses 1000 examples, remaining examples become test.

The training script now logs both validation and test metrics when a test loader exists. It also prints final test metrics such as:

```text
Final test metrics: test_acc=... test_f1=...
```

## Supported Tasks

The current `hpc_project` loader safely supports:

```text
sst2, mrpc, rte, qnli
```

EfficientRED supports more GLUE tasks, but `hpc_project` would need additional task-key and metric handling for all of them.

## Methods Implemented

### dense

Normal full-model fine-tuning. The base BERT model is not frozen.

Command example:

```bash
python -m src.training.train \
  --model bert-base-uncased \
  --task mrpc \
  --method dense \
  --target_layers mlp \
  --epochs 1 \
  --output_dir outputs/dense_mrpc
```

### weight_2of4

One-shot weight magnitude 2:4 pruning followed by fine-tuning.

For each selected linear layer, score:

```text
score[i,j] = abs(weight[i,j])
```

Then keep the top 2 scores in every contiguous group of 4 along the input-feature axis.

This is the standard magnitude-based 2:4 baseline.

### repr_2of4

Current representation method is activation-L1 guided, not RED drift.

For each selected linear layer:

1. Capture the input activation to that layer on calibration data.
2. Compute per-input-dimension score:

```text
score[j] = mean(abs(activation[..., j]))
```

3. Expand `[in_features]` scores across weight rows to `[out_features, in_features]`.
4. Apply hard top-2-of-4 masking along input columns.

Important implication:

- This creates a column-patterned mask.
- Every output row keeps the same columns in each group.
- It is local per layer, not averaged across BERT's 12 layers.

### repr_soft_2of4

New soft-threshold representation variant.

For each group of 4 representation-expanded scores:

```text
soft_mask = relu(score - second_smallest_score)
```

Example:

```text
scores:    [1, 2, 3, 4]
threshold: 2
mask:      [0, 0, 1, 2]
```

This yields a continuous sparse mask with two active entries per 4-block when scores are distinct.

Command:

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

### hybrid_2of4

Combines representation scores and weight scores. Existing options include:

```text
normalized_sum
repr_then_weight
weight_then_repr
```

This path existed in the scaffold and remains available.

### efficientred

Added EfficientRED-style frozen-backbone baseline.

This is not a 2:4 method.

It:

- Loads base model with `AutoModel`.
- Freezes the backbone.
- Inserts RED-style scale/bias adapters around transformer output dense layers.
- Trains only RED parameters plus classifier head.

Command:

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

### ffn_output_2of4

Experimental activation sparsification.

It:

- Captures tensor entering each FFN `output.LayerNorm`.
- Scores each 768-dim FFN output dimension by mean absolute activation.
- Creates a 2:4 mask over those 768 dimensions.
- Wraps LayerNorm so it receives:

```python
LayerNorm(x * mask)
```

This does not create sparse weight matrices or automatic hardware acceleration.

Command:

```bash
python -m src.training.train \
  --model bert-base-uncased \
  --task mrpc \
  --method ffn_output_2of4 \
  --target_layers mlp \
  --epochs 1 \
  --output_dir outputs/ffn_output_2of4_mrpc
```

### ffn_output_weight_2of4

Uses the same pre-LayerNorm FFN output mask, but applies it to rows of each FFN output projection:

```text
bert.encoder.layer.N.output.dense.weight
shape [768, 3072]
```

The 768-dim mask is expanded:

```text
[768] -> [768, 3072]
```

and multiplied elementwise with the weight. Matching bias entries are also zeroed.

Important caveat:

- This is output-channel/row sparsity.
- It is not the usual input-axis 2:4 layout expected by NVIDIA sparse Tensor Core GEMM kernels.

Command:

```bash
python -m src.training.train \
  --model bert-base-uncased \
  --task mrpc \
  --method ffn_output_weight_2of4 \
  --target_layers mlp \
  --epochs 1 \
  --output_dir outputs/ffn_output_weight_2of4_mrpc
```

## EfficientRED Adapter

Added:

```text
/home/bsilwal/EfficientRED/representation.py
```

It exposes:

```python
score_hidden_dims(model, layer_name, dataloader, method="activation_l1")
score_layer(model, layer_name, dataloader, method="activation_l1")
```

Supported methods:

```text
activation_l1
activation_var
```

Explicitly rejected for this adapter:

```text
displacement
displacement_l1
displacement_l2
velocity
```

because those require checkpoint/reference hidden-state trajectories.

`hpc_project` can resolve:

```text
efficientred.representation
```

to the sibling package:

```text
EfficientRED.representation
```

## Scripts

Updated scripts:

```text
scripts/run_dense.sh
scripts/run_weight_2of4.sh
scripts/run_repr_2of4.sh
```

Each loops over:

```text
sst2 mrpc rte qnli
```

and writes to grouped output folders:

```text
outputs/dense/<task>
outputs/weight_2of4/<task>
outputs/repr_2of4/<task>
```

These scripts do not use the EfficientRED split.

## Results So Far

Accuracy table generated from:

```text
outputs/dense
outputs/weight_2of4
outputs/repr_2of4
outputs/ffn_output_2of4_mrpc
outputs/ffn_output_weight_2of4_mrpc
```

Saved files:

```text
outputs/accuracy_comparison.md
outputs/accuracy_comparison.csv
```

Current accuracy table:

| Task | Dense | Weight 2:4 | Repr 2:4 | FFN Output 2:4 | FFN Output Weight 2:4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MRPC | 0.8456 | 0.8603 | 0.8235 | 0.7034 | 0.7721 |
| QNLI | 0.9171 | 0.9074 | 0.8655 | - | - |
| RTE | 0.6462 | 0.6282 | 0.6318 | - | - |
| SST2 | 0.9289 | 0.9174 | 0.8911 | - | - |

Note:

- `ffn_output_weight_2of4_mrpc/summary.csv` had two appended rows; the latest row was used.
- `mnli` folders exist under some method folders but no `summary.csv` was present, so MNLI was excluded.

## Important Conceptual Clarifications

### Base model frozen?

For these methods, the base model is not frozen:

```text
dense
weight_2of4
repr_2of4
repr_soft_2of4
hybrid_2of4
ffn_output_2of4
ffn_output_weight_2of4
```

The optimizer uses:

```python
AdamW(model.parameters())
```

Masked weights are kept at zero after optimizer steps, but active weights are trainable.

Only `efficientred` freezes the backbone.

### What does 2:4 mean?

Every contiguous group of 4 eligible values has exactly 2 active/nonzero entries.

For standard weight methods, grouping is along the input-feature axis:

```text
weight.shape = [out_features, in_features]
group along in_features
```

### Why masked dense path is not accelerated

Current masked linear does:

```python
F.linear(x, weight * mask, bias)
```

This still calls a dense GEMM kernel. Zeros are present but not skipped by hardware.

Hardware acceleration requires:

1. exact NVIDIA-compatible 2:4 weight layout
2. conversion to semi-structured sparse format
3. execution through a supported sparse GEMM path, such as PyTorch semi-structured sparse, cuSPARSELt, CUTLASS, or custom Triton/CUDA.

### Representation vs activation vs embedding

In this project:

- `activation` is the precise current signal: tensor entering a layer.
- `representation` is the broad term for hidden activations.
- `embedding` should mean the initial BERT token/position embedding output, not arbitrary hidden states.

Current `repr_2of4` uses local layer input activations, not initial embeddings.

## Validation Checks Run

Recent checks passed:

```text
pytest: 6 passed
py_compile: passed
train --help: shows all methods
```

## Suggested Next Steps

1. Run `repr_soft_2of4` for MRPC and add it to the accuracy table.
2. Run `ffn_output_2of4` and `ffn_output_weight_2of4` on QNLI/RTE/SST-2 if still interesting.
3. Add a per-weight representation method:

```text
score[i,j] = abs(weight[i,j]) * activation_l1[j]
```

This would avoid the current column-patterned limitation of `repr_2of4`.

4. Run multiple seeds, especially for MRPC:

```text
101, 102, 103, 104, 105
```

5. Add a sparse execution benchmark path after accuracy-preserving masks are identified.

