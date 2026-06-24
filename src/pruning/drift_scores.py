from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import importlib
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.pruning.block_utils import topk_2of4_mask
from src.pruning.hybrid_scores import expand_repr_scores_to_weight
from src.pruning.mask_builders import iter_named_linears


def _load_efficientred_pairwise_scorer():
    repo_root = Path(__file__).resolve().parents[2]
    workspace_root = repo_root.parent
    if str(workspace_root) not in sys.path:
        sys.path.insert(0, str(workspace_root))
    scoring_utils = importlib.import_module("EfficientRED.scoring_utils")
    return scoring_utils.build_pairwise_hidden_score


def _prepare_batch(batch: Any, device: torch.device) -> dict[str, torch.Tensor]:
    if not isinstance(batch, Mapping):
        raise TypeError(f"Expected a mapping-like batch, got {type(batch).__name__}.")
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


@contextmanager
def _capture_linear_input(module: nn.Module):
    captured: list[torch.Tensor] = []

    def hook(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
        if not inputs or not torch.is_tensor(inputs[0]):
            raise TypeError("Linear layer did not receive a tensor input.")
        captured.append(inputs[0].detach().cpu())

    handle = module.register_forward_pre_hook(hook)
    try:
        yield captured
    finally:
        handle.remove()


def score_activation_drift_l1(
    reference_model: nn.Module,
    target_model: nn.Module,
    layer_name: str,
    dataloader,
    device: torch.device,
) -> torch.Tensor:
    """Score input dimensions by L1 activation drift from reference to target."""
    reference_modules = dict(reference_model.named_modules())
    target_modules = dict(target_model.named_modules())
    reference_layer = reference_modules.get(layer_name)
    target_layer = target_modules.get(layer_name)
    if not isinstance(reference_layer, nn.Linear) or not isinstance(target_layer, nn.Linear):
        raise ValueError(f"Layer '{layer_name}' must be an nn.Linear in both models.")

    reference_was_training = reference_model.training
    target_was_training = target_model.training
    reference_model.eval()
    target_model.eval()
    pairwise_hidden_score = _load_efficientred_pairwise_scorer()
    total: torch.Tensor | None = None
    count = 0
    try:
        with _capture_linear_input(reference_layer) as reference_inputs:
            with _capture_linear_input(target_layer) as target_inputs:
                with torch.no_grad():
                    for batch in dataloader:
                        prepared = _prepare_batch(batch, device)
                        reference_inputs.clear()
                        target_inputs.clear()
                        reference_model(**prepared)
                        target_model(**prepared)
                        if not reference_inputs or not target_inputs:
                            raise RuntimeError(f"Layer '{layer_name}' was not reached in both models.")
                        reference_activation = reference_inputs[0].float()
                        target_activation = target_inputs[0].float()
                        if reference_activation.shape != target_activation.shape:
                            raise ValueError(
                                f"Activation shape mismatch for '{layer_name}': "
                                f"{tuple(reference_activation.shape)} vs {tuple(target_activation.shape)}"
                            )
                        batch_score = pairwise_hidden_score(
                            (target_activation,),
                            (reference_activation,),
                            norm_type="l1",
                        )[0]
                        token_count = target_activation.reshape(-1, target_activation.shape[-1]).shape[0]
                        batch_score = batch_score * token_count
                        total = batch_score if total is None else total + batch_score
                        count += token_count
    finally:
        reference_model.train(reference_was_training)
        target_model.train(target_was_training)

    if total is None or count == 0:
        raise ValueError("Calibration dataloader produced no batches.")
    return total / count


def build_activation_drift_masks(
    reference_model: nn.Module,
    target_model: nn.Module,
    dataloader,
    target_layers: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Build strict 2:4 masks from activation drift between two models."""
    masks: dict[str, torch.Tensor] = {}
    for name, layer in iter_named_linears(target_model, target_layers):
        drift_scores = score_activation_drift_l1(reference_model, target_model, name, dataloader, device)
        expanded = expand_repr_scores_to_weight(drift_scores, layer.weight.shape).to(layer.weight.device)
        masks[name] = topk_2of4_mask(expanded, axis=-1).to(layer.weight.device)
    return masks


def build_activation_drift_weight_masks(
    reference_model: nn.Module,
    target_model: nn.Module,
    dataloader,
    target_layers: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Build per-weight 2:4 masks from activation drift times weight magnitude."""
    masks: dict[str, torch.Tensor] = {}
    for name, layer in iter_named_linears(target_model, target_layers):
        drift_scores = score_activation_drift_l1(reference_model, target_model, name, dataloader, device)
        expanded = expand_repr_scores_to_weight(drift_scores, layer.weight.shape).to(layer.weight.device)
        scores = layer.weight.detach().abs() * expanded
        masks[name] = topk_2of4_mask(scores, axis=-1).to(layer.weight.device)
    return masks
