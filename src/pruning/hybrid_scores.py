from __future__ import annotations

import torch


def normalize_scores(scores: torch.Tensor) -> torch.Tensor:
    scores = scores.float()
    lo = scores.amin()
    hi = scores.amax()
    if torch.isclose(hi, lo):
        return torch.zeros_like(scores)
    return (scores - lo) / (hi - lo)


def expand_repr_scores_to_weight(repr_scores: torch.Tensor, weight_shape: torch.Size, axis: int = -1) -> torch.Tensor:
    """Broadcast hidden-dimension scores to a weight tensor."""
    if axis not in {-1, 1}:
        raise ValueError("Only input-dimension grouping is currently supported for representation scores.")
    if repr_scores.numel() != weight_shape[-1]:
        raise ValueError(f"Representation score length {repr_scores.numel()} does not match weight input dim {weight_shape[-1]}.")
    return repr_scores.reshape(1, -1).expand(weight_shape)


def build_hybrid_scores(weight_scores: torch.Tensor, repr_scores: torch.Tensor, rule: str = "normalized_sum") -> torch.Tensor:
    """Combine local weight scores and EfficientRED representation scores."""
    rule = rule.lower()
    repr_expanded = expand_repr_scores_to_weight(repr_scores.to(weight_scores.device), weight_scores.shape)
    if rule == "normalized_sum":
        return normalize_scores(weight_scores) + normalize_scores(repr_expanded)
    if rule == "repr_then_weight":
        return 10.0 * normalize_scores(repr_expanded) + normalize_scores(weight_scores)
    if rule == "weight_then_repr":
        return 10.0 * normalize_scores(weight_scores) + normalize_scores(repr_expanded)
    raise ValueError(f"Unknown hybrid rule: {rule}")
