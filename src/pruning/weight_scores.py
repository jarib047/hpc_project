from __future__ import annotations

import torch


def score_weight_blocks(weight: torch.Tensor, grad: torch.Tensor | None = None, method: str = "magnitude") -> torch.Tensor:
    """Return per-weight scores for local weight-guided 2:4 pruning baselines."""
    method = method.lower()
    if method in {"magnitude", "abs", "l1"}:
        return weight.detach().abs()
    if method in {"grad_weight", "grad*weight", "taylor"}:
        if grad is None:
            raise ValueError("grad*weight scoring requires gradients. Run a calibration backward pass first.")
        return (weight.detach() * grad.detach()).abs()
    if method == "movement":
        raise NotImplementedError("Movement scoring needs an initial checkpoint tensor and is not wired yet.")
    raise ValueError(f"Unknown weight score method: {method}")
