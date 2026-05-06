# CONTEXT.md

## Project title
Representation-Guided and Weight-Guided 2:4 Sparsification for Efficient Transformer Execution on NVIDIA GPUs

## Project goal
Build a research prototype that studies whether NVIDIA-friendly 2:4 sparsity for transformer linear layers should be chosen using:

1. weight importance only
2. representation importance only
3. a hybrid of both

The project must support:
- sparse training or sparse fine-tuning under a fixed 2:4 constraint
- inference benchmarking on NVIDIA GPUs
- an execution path using vendor-supported sparse routines where possible
- optional extension to a custom kernel for one critical sparse GEMM case

This is not just a pruning repo. It is a model-systems co-design repo.

---

## Core research question
Given a transformer model and a fixed 2:4 semi-structured sparsity constraint, which pruning rule gives the best tradeoff among:
- task quality
- training stability
- inference latency
- throughput
- memory usage

Main comparison:
- weight-guided 2:4
- representation-guided 2:4
- hybrid 2:4

Secondary question:
Can a representation-aware sparse rule reveal a better active subspace than standard weight saliency while still mapping to hardware-executable sparse kernels?

---

## Main idea
NVIDIA acceleration works best for 2:4 sparsity, meaning in each block of 4 eligible values, exactly 2 survive.

We want to reinterpret that hardware rule in two ways:

### Weight-guided view
For each 4-element block in an eligible weight tensor, keep the best 2 entries using a weight score:
- magnitude
- first-order saliency
- gradient * weight
- Hessian approximation if feasible later

### Representation-guided view
For each quartet of hidden dimensions associated with a layer, score the dimensions using representation statistics:
- mean activation magnitude
- variance
- sensitivity to masking
- displacement from baseline model
- drift during fine-tuning
- importance to downstream loss

Then preserve the best 2 dimensions out of each 4, and map this choice back to a valid 2:4 mask on the corresponding weight tensor.

### Hybrid view
Use representation scores to identify important quartets or dimensions first, then use weight saliency to decide the final 2 survivors per 4-block.

---

## Proposed scope
Keep scope tight and finishable.

### Phase 1
Build the full training + masking + evaluation pipeline in PyTorch for one model and one task.

### Phase 2
Benchmark dense vs sparse inference using supported sparse execution.

### Phase 3
Add one deeper systems contribution:
- either a custom Triton kernel
- or a CUTLASS/CUDA sparse GEMM experiment
- but only for one targeted operation

Do not try to build a full sparse compiler stack.

---

## Recommended first model/task choices
Choose one small-to-medium transformer first.

Preferred initial model:
- BERT-base
- DistilBERT
- RoBERTa-base

Preferred initial tasks:
- SST-2
- MRPC
- RTE
- QNLI

Reason:
These are cheap enough to iterate on and still meaningful for pruning and fine-tuning experiments.

Optional later extension:
- a small decoder LM
- a tiny Llama-style model if hardware permits

---

## Layers to target
Do not sparsify everything at once initially.

Start with:
- feed-forward / MLP linear layers
- possibly output projections after that

Delay attention projections until the pipeline is stable.

Need per-layer toggles such as:
- --sparsify-mlp-only
- --sparsify-attn-only
- --sparsify-all-linears

---

## Sparse pattern definition
The hardware target is 2:4 semi-structured sparsity.

Assume:
- eligible tensors are partitioned into contiguous groups of 4 along a chosen axis
- exactly 2 values survive in each group
- masks must be valid for vendor-supported sparse execution when using supported kernels

We may later experiment with:
- different grouping axes
- quartet assignment schemes
- transpose-stable groupings
- tile-based constraints

But the baseline must be strict 2:4.

---

## Representation-guided mask design
This is the part most aligned with the research novelty.

For a chosen linear layer:
1. collect hidden representations entering or leaving the layer
2. partition hidden dimensions into quartets
3. compute a score per dimension
4. keep the best 2 dimensions in each quartet
5. induce a compatible sparse mask on the corresponding weights

Possible dimension scores:
- average absolute activation
- variance across dataset
- gradient of loss w.r.t. hidden dimension
- effect of temporary masking on validation loss
- RED-style displacement relative to dense baseline
- training-time drift across epochs

Need a modular API:
```python
score_hidden_dims(model, layer_name, dataloader, method="activation_l1")
```

Need the option to aggregate scores:
- per batch
- over full calibration set
- over training checkpoints

---

## Weight-guided mask design
Need a standard strong baseline.

Possible scores:
- abs(weight)
- abs(weight * grad)
- first-order Taylor saliency
- movement during fine-tuning

Need a modular API:
```python
score_weight_blocks(model, layer_name, method="magnitude")
```

Masking should always enforce exact 2:4 validity.

---

## Hybrid mask design
The hybrid design should be a first-class method, not an afterthought.

Possible strategies:
1. score quartets in representation space, then use weight saliency inside each quartet
2. average normalized weight and representation scores
3. constrain candidate survivors using representation scores, break ties with weight scores

Need:
```python
build_hybrid_mask(weight_scores, repr_scores, rule="repr_then_weight")
```

---

## Sparse training / fine-tuning behavior
Support both:
- one-shot prune then recover
- train/fine-tune with masks updated periodically

Required modes:
1. dense baseline training/fine-tuning
2. static sparse mask after warmup
3. dynamic mask update every N steps or every epoch
4. final freeze of mask for evaluation

Need experiments to compare:
- fixed mask
- dynamic mask
- hybrid dynamic mask

Important:
mask updates must preserve valid 2:4 structure at every update step.

---

## Execution path
Need two execution paths:

### Path A: research path
Regular PyTorch masked tensors or dense tensors with zeros.
This path is for correctness and training experiments.

### Path B: systems path
Convert eligible tensors to a format that can be used by NVIDIA sparse execution libraries where possible.
This path is for real latency / throughput benchmarking.

Keep these paths separate in code.

---

## Optional systems contribution
After the baseline repo works, add ONE focused systems extension.

Pick one:
1. Triton kernel for one sparse linear / GEMM case
2. CUTLASS-based sparse GEMM experiment
3. transpose-stable 2:4 variant for training convenience
4. custom benchmark harness comparing dense GEMM, cuSPARSELt sparse GEMM, and custom kernel

Do not attempt all four.

My preferred extension:
custom kernel or Triton prototype for one MLP projection shape that is common in the target model.

---

## Metrics
Track the following for every run:

### Model quality
- accuracy / F1 / task metric
- loss curves
- recovery after pruning
- stability across seeds

### Sparsity metrics
- total sparsity
- per-layer sparsity
- mask turnover across epochs
- overlap between weight-guided and representation-guided masks

### Systems metrics
- latency
- throughput
- peak memory
- parameter count
- effective compressed storage if implemented
- kernel-level benchmark results if available

Need CSV logging and summary tables.

---

## Ablations
Codex should build the repo to make these ablations easy:

1. weight-guided vs representation-guided vs hybrid
2. MLP-only vs all linear layers
3. static masks vs dynamic masks
4. score type:
   - activation
   - sensitivity
   - displacement
   - drift
   - magnitude
   - grad*weight
5. sparsity application timing:
   - before fine-tuning
   - after warmup
   - iterative updates
6. group axis / grouping strategy if possible

---

## Repository structure
Use something close to:

```text
project/
  README.md
  CONTEXT.md
  requirements.txt
  configs/
    base.yaml
    bert_sst2_dense.yaml
    bert_sst2_weight_2of4.yaml
    bert_sst2_repr_2of4.yaml
    bert_sst2_hybrid_2of4.yaml
  src/
    data/
      loaders.py
    models/
      model_factory.py
      sparse_wrappers.py
    pruning/
      block_utils.py
      weight_scores.py
      repr_scores.py
      hybrid_scores.py
      mask_builders.py
      mask_updaters.py
    training/
      train.py
      eval.py
      hooks.py
      checkpointing.py
    systems/
      benchmark_dense.py
      benchmark_sparse.py
      conversion.py
      triton_kernels.py
    utils/
      config.py
      logging.py
      seed.py
      profiling.py
  scripts/
    run_dense.sh
    run_weight_2of4.sh
    run_repr_2of4.sh
    run_hybrid_2of4.sh
    benchmark.sh
  outputs/
  notebooks/
    analysis.ipynb
  tests/
```

---

## Key implementation requirements
- use PyTorch
- use Hugging Face for model/task loading if helpful
- keep training code simple and reproducible
- all masking logic must be modular
- no hidden magic in notebooks
- every experiment should run from CLI + config
- save masks to disk
- save layerwise scores to disk
- support deterministic seeds where possible
- add unit tests for mask validity

---

## Required CLI arguments
Need a train script with flags like:

```bash
python -m src.training.train \
  --model bert-base-uncased \
  --task sst2 \
  --method repr_2of4 \
  --repr_score activation_l1 \
  --weight_score magnitude \
  --mask_update_freq epoch \
  --target_layers mlp \
  --epochs 5 \
  --output_dir outputs/run1
```

Suggested methods:
- dense
- weight_2of4
- repr_2of4
- hybrid_2of4

---

## Mask validity rules
Codex must implement explicit checks:
- every eligible block has exactly 2 active entries out of 4
- masks are reproducible from saved score tensors
- invalid blocks raise errors early
- mask summary printed per layer

Need:
```python
assert_valid_2of4_mask(mask, axis=-1)
```

---

## Representation collection hooks
Need forward hooks or wrapper modules to collect activations.

Support:
- input activations to linear layer
- output activations from linear layer
- optional gradient-based importance if backward hooks are enabled

Need careful memory handling:
- support calibration subset
- optionally stream statistics instead of storing all activations

Possible API:
```python
collector = RepresentationCollector(layer_names, stats=["l1_mean", "var"])
collector.attach(model)
collector.finalize()
```

---

## First deliverable
Codex should first make the repo run this minimal experiment:

1. fine-tune dense BERT-base on SST-2
2. create a strict weight-guided 2:4 mask on MLP layers
3. fine-tune/recover the sparse model
4. create a representation-guided 2:4 mask on the same layers
5. fine-tune/recover that model
6. compare validation accuracy and latency
7. save results in one CSV

Only after this works should it add the hybrid condition.

---

## Second deliverable
Add:
- hybrid mask pipeline
- dynamic mask updates
- per-layer analysis plots
- overlap analysis between methods

---

## Third deliverable
Pick one systems extension:
- sparse benchmarking through supported sparse path
- or custom Triton kernel for one targeted sparse GEMM

This should be isolated under `src/systems/`.

---

## Benchmarking requirements
Need separate scripts for:
- task-level benchmarking
- microbenchmarking of linear layers / GEMMs

For microbenchmarks, compare:
- dense baseline
- zero-masked dense execution
- supported sparse execution
- optional custom kernel

Need warmup, repeated runs, median/mean/std.

---

## Coding style requirements
- clean, typed Python where practical
- small functions
- docstrings on public APIs
- no giant monolithic training file
- dataclass or yaml config support
- readable logging
- comments only where they add value

---

## What not to do
- do not build a massive framework
- do not start with attention sparsity
- do not assume all sparse masks give speedups
- do not hardcode one model architecture
- do not mix research logic and benchmark logic in one file
- do not use notebooks as the primary execution path

---

## Suggested milestones
1. dense training baseline
2. weight-guided 2:4 masking
3. representation collection and repr-guided masking
4. hybrid masking
5. dynamic masks
6. sparse benchmarking
7. optional custom kernel

---

## Expected outputs
By the end, the repo should produce:
- trained checkpoints
- saved masks
- layerwise score tensors
- experiment CSV summaries
- benchmark CSV summaries
- plots comparing dense / weight-guided / repr-guided / hybrid
- a short report notebook for analysis

---

## Nice-to-have analysis
- mask overlap heatmaps
- per-layer sensitivity ranking
- representational drift before vs after pruning
- correlation between weight saliency and representation saliency
- whether the same hidden dimensions survive across seeds

---

## Final instruction to Codex
Start simple, get one end-to-end experiment working, then extend. Prioritize correctness, modularity, and reproducibility over premature optimization. The first success criterion is a clean comparison of dense vs weight-guided 2:4 vs representation-guided 2:4 on one transformer and one task. After that, add the hybrid method and one systems-level benchmark path.
