from __future__ import annotations

import importlib
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.pruning.block_utils import assert_valid_2of4_mask, soft_threshold_2of4_mask, summarize_mask, topk_2of4_mask
from src.pruning.hybrid_scores import build_hybrid_scores, expand_repr_scores_to_weight
from src.pruning.weight_scores import score_weight_blocks


def iter_named_linears(model: nn.Module, target_layers: str = "mlp") -> Iterable[tuple[str, nn.Linear]]:
    """Yield linear layers selected by a coarse transformer target policy."""
    target_layers = target_layers.lower()
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        lname = name.lower()
        is_attention_output = "attention.output.dense" in lname or "attn.output.dense" in lname
        is_mlp = (
            "intermediate" in lname
            or ("output.dense" in lname and not is_attention_output)
            or "ffn" in lname
            or "mlp" in lname
        )
        is_attn = any(token in lname for token in ("attention", "attn", "query", "key", "value"))
        if target_layers == "mlp" and not is_mlp:
            continue
        if target_layers == "attn" and not is_attn:
            continue
        if target_layers == "all":
            pass
        elif target_layers not in {"mlp", "attn"}:
            raise ValueError(f"Unknown target layer selector: {target_layers}")
        if module.weight.shape[-1] % 4 == 0:
            yield name, module


def load_efficientred_scorer(module_name: str) -> Any:
    """Import the external EfficientRED representation scorer module."""
    repo_root = Path(__file__).resolve().parents[2]
    workspace_root = repo_root.parent
    if str(workspace_root) not in sys.path:
        sys.path.insert(0, str(workspace_root))
    candidates = [module_name]
    if module_name.startswith("efficientred."):
        candidates.append("EfficientRED." + module_name.split(".", 1)[1])
    if module_name == "efficientred":
        candidates.append("EfficientRED")
    last_exc: ImportError | None = None
    for candidate in candidates:
        try:
            return importlib.import_module(candidate)
        except ImportError as exc:
            last_exc = exc
            continue
    raise ImportError(
        f"Could not import representation scorer module '{module_name}'. "
        "Set --repr_module to your EfficientRED module path or add it to PYTHONPATH. "
        f"Tried: {', '.join(candidates)}"
    ) from last_exc


def score_hidden_dims_external(
    model: nn.Module,
    layer_name: str,
    dataloader: Any,
    module_name: str,
    method: str,
) -> torch.Tensor:
    """Call the preexisting EfficientRED representation scorer."""
    scorer = load_efficientred_scorer(module_name)
    if hasattr(scorer, "score_hidden_dims"):
        scores = scorer.score_hidden_dims(model, layer_name, dataloader, method=method)
    elif hasattr(scorer, "score_layer"):
        scores = scorer.score_layer(model, layer_name, dataloader, method=method)
    else:
        raise AttributeError(
            f"Module '{module_name}' must expose score_hidden_dims(...) or score_layer(...)."
        )
    if not isinstance(scores, torch.Tensor):
        scores = torch.as_tensor(scores)
    return scores.detach().float().flatten()


def build_weight_masks(model: nn.Module, target_layers: str, method: str) -> dict[str, torch.Tensor]:
    masks: dict[str, torch.Tensor] = {}
    for name, layer in iter_named_linears(model, target_layers):
        scores = score_weight_blocks(layer.weight, layer.weight.grad, method=method)
        masks[name] = topk_2of4_mask(scores, axis=-1).to(layer.weight.device)
    return masks


def build_repr_masks(
    model: nn.Module,
    dataloader: Any,
    target_layers: str,
    repr_module: str,
    method: str,
) -> dict[str, torch.Tensor]:
    masks: dict[str, torch.Tensor] = {}
    for name, layer in iter_named_linears(model, target_layers):
        repr_scores = score_hidden_dims_external(model, name, dataloader, repr_module, method)
        expanded = expand_repr_scores_to_weight(repr_scores, layer.weight.shape).to(layer.weight.device)
        masks[name] = topk_2of4_mask(expanded, axis=-1)
    return masks


def build_repr_soft_masks(
    model: nn.Module,
    dataloader: Any,
    target_layers: str,
    repr_module: str,
    method: str,
) -> dict[str, torch.Tensor]:
    masks: dict[str, torch.Tensor] = {}
    for name, layer in iter_named_linears(model, target_layers):
        repr_scores = score_hidden_dims_external(model, name, dataloader, repr_module, method)
        expanded = expand_repr_scores_to_weight(repr_scores, layer.weight.shape).to(layer.weight.device)
        masks[name] = soft_threshold_2of4_mask(expanded, axis=-1)
    return masks


def build_repr_weight_masks(
    model: nn.Module,
    dataloader: Any,
    target_layers: str,
    repr_module: str,
    method: str,
) -> dict[str, torch.Tensor]:
    """Build per-weight 2:4 masks from activation saliency times weight magnitude."""
    masks: dict[str, torch.Tensor] = {}
    for name, layer in iter_named_linears(model, target_layers):
        repr_scores = score_hidden_dims_external(model, name, dataloader, repr_module, method)
        expanded = expand_repr_scores_to_weight(repr_scores, layer.weight.shape).to(layer.weight.device)
        scores = layer.weight.detach().abs() * expanded
        masks[name] = topk_2of4_mask(scores, axis=-1).to(layer.weight.device)
    return masks


def build_hybrid_masks(
    model: nn.Module,
    dataloader: Any,
    target_layers: str,
    repr_module: str,
    repr_method: str,
    weight_method: str,
    rule: str,
) -> dict[str, torch.Tensor]:
    masks: dict[str, torch.Tensor] = {}
    for name, layer in iter_named_linears(model, target_layers):
        weight_scores = score_weight_blocks(layer.weight, layer.weight.grad, method=weight_method)
        repr_scores = score_hidden_dims_external(model, name, dataloader, repr_module, repr_method)
        hybrid = build_hybrid_scores(weight_scores, repr_scores, rule=rule)
        masks[name] = topk_2of4_mask(hybrid, axis=-1).to(layer.weight.device)
    return masks


def validate_and_save_masks(masks: dict[str, torch.Tensor], output_dir: str | Path, axis: int = -1) -> list[dict[str, object]]:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    clean: dict[str, torch.Tensor] = {}
    rows: list[dict[str, object]] = []
    for name, mask in masks.items():
        assert_valid_2of4_mask(mask, axis=axis)
        clean[name] = mask.detach().cpu()
        summary = summarize_mask(name, mask)
        rows.append(
            {
                "layer": summary.name,
                "shape": "x".join(map(str, summary.shape)),
                "active": summary.active,
                "total": summary.total,
                "sparsity": summary.sparsity,
            }
        )
    torch.save(clean, path / "masks.pt")
    return rows
