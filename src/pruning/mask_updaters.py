from __future__ import annotations

from dataclasses import dataclass

from torch import nn

from src.models.sparse_wrappers import apply_masks_to_model
from src.pruning.mask_builders import (
    build_hybrid_masks,
    build_repr_masks,
    build_repr_soft_masks,
    build_repr_weight_masks,
    build_weight_masks,
)


@dataclass
class MaskUpdateConfig:
    method: str
    target_layers: str
    weight_score: str = "magnitude"
    repr_score: str = "activation_l1"
    repr_module: str = "efficientred.representation"
    hybrid_rule: str = "normalized_sum"


def maybe_update_masks(
    model: nn.Module,
    dataloader,
    config: MaskUpdateConfig,
    step_or_epoch: int,
    update_freq: str,
) -> dict[str, object] | None:
    """Update masks when dynamic sparse training is enabled."""
    if update_freq in {"none", "", None}:
        return None
    if update_freq == "epoch" and step_or_epoch < 0:
        return None
    method = config.method.lower()
    if method in {"weight_2of4", "weight_2of4_relu2"}:
        masks = build_weight_masks(model, config.target_layers, config.weight_score)
    elif method == "repr_2of4":
        masks = build_repr_masks(model, dataloader, config.target_layers, config.repr_module, config.repr_score)
    elif method == "repr_soft_2of4":
        masks = build_repr_soft_masks(model, dataloader, config.target_layers, config.repr_module, config.repr_score)
    elif method == "repr_weight_2of4":
        masks = build_repr_weight_masks(model, dataloader, config.target_layers, config.repr_module, config.repr_score)
    elif method in {"repr_drift_2of4", "repr_drift_weight_2of4"}:
        return None
    elif method == "hybrid_2of4":
        masks = build_hybrid_masks(
            model,
            dataloader,
            config.target_layers,
            config.repr_module,
            config.repr_score,
            config.weight_score,
            config.hybrid_rule,
        )
    else:
        return None
    apply_masks_to_model(model, masks)
    return masks
