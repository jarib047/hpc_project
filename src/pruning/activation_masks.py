from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn

from src.pruning.block_utils import topk_2of4_mask


def iter_ffn_output_layernorms(model: nn.Module) -> Iterable[tuple[str, nn.LayerNorm]]:
    """Yield BERT-style FFN output LayerNorms.

    In Hugging Face BERT, ``bert.encoder.layer.N.output.LayerNorm`` receives
    the FFN block output plus residual immediately before normalization.
    """
    for name, module in model.named_modules():
        if isinstance(module, nn.LayerNorm) and ".output.LayerNorm" in name:
            yield name, module


def _model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def _prepare_batch(batch: Any, device: torch.device) -> dict[str, torch.Tensor]:
    if not hasattr(batch, "items"):
        raise TypeError(f"Expected a mapping-like batch, got {type(batch).__name__}.")
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


@contextmanager
def _capture_layernorm_inputs(layer_norm: nn.LayerNorm):
    captured: list[torch.Tensor] = []

    def hook(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
        if not inputs or not torch.is_tensor(inputs[0]):
            raise TypeError("LayerNorm did not receive a tensor input.")
        captured.append(inputs[0].detach().cpu())

    handle = layer_norm.register_forward_pre_hook(hook)
    try:
        yield captured
    finally:
        handle.remove()


def score_layernorm_input_l1(model: nn.Module, layer_name: str, dataloader) -> torch.Tensor:
    modules = dict(model.named_modules())
    layer_norm = modules.get(layer_name)
    if not isinstance(layer_norm, nn.LayerNorm):
        raise ValueError(f"Layer '{layer_name}' is not an nn.LayerNorm.")

    device = _model_device(model)
    was_training = model.training
    model.eval()
    total: torch.Tensor | None = None
    count = 0
    try:
        with _capture_layernorm_inputs(layer_norm) as captured:
            with torch.no_grad():
                for batch in dataloader:
                    captured.clear()
                    model(**_prepare_batch(batch, device))
                    if not captured:
                        raise RuntimeError(f"Layer '{layer_name}' was not reached during the forward pass.")
                    activations = captured[0].float().reshape(-1, captured[0].shape[-1])
                    batch_score = activations.abs().sum(dim=0)
                    total = batch_score if total is None else total + batch_score
                    count += activations.shape[0]
    finally:
        model.train(was_training)

    if total is None or count == 0:
        raise ValueError("Calibration dataloader produced no batches.")
    return total / count


def build_ffn_output_activation_masks(model: nn.Module, dataloader) -> dict[str, torch.Tensor]:
    """Build 2:4 masks over FFN block outputs immediately before LayerNorm."""
    masks: dict[str, torch.Tensor] = {}
    for name, layer_norm in iter_ffn_output_layernorms(model):
        hidden_size = int(layer_norm.normalized_shape[-1])
        if hidden_size % 4 != 0:
            continue
        scores = score_layernorm_input_l1(model, name, dataloader)
        masks[name] = topk_2of4_mask(scores, axis=-1).to(layer_norm.weight.device)
    return masks


def build_ffn_output_weight_row_masks(model: nn.Module, dataloader) -> dict[str, torch.Tensor]:
    """Build row masks for FFN output projections from pre-LayerNorm scores.

    The 768-dim mask is expanded over rows of ``output.dense.weight``:
    ``[out_features] -> [out_features, in_features]``.
    """
    modules = dict(model.named_modules())
    masks: dict[str, torch.Tensor] = {}
    for layernorm_name, layer_norm in iter_ffn_output_layernorms(model):
        dense_name = layernorm_name.rsplit(".", 1)[0] + ".dense"
        dense = modules.get(dense_name)
        if not isinstance(dense, nn.Linear):
            raise ValueError(f"Expected FFN output dense layer '{dense_name}' for '{layernorm_name}'.")
        scores = score_layernorm_input_l1(model, layernorm_name, dataloader)
        row_mask = topk_2of4_mask(scores, axis=-1).to(dense.weight.device)
        masks[dense_name] = row_mask.reshape(-1, 1).expand_as(dense.weight)
    return masks
