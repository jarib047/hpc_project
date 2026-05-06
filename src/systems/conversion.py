from __future__ import annotations

import torch


def to_torch_semi_structured(weight: torch.Tensor):
    """Convert a CUDA weight to PyTorch semi-structured sparse when available."""
    try:
        from torch.sparse import to_sparse_semi_structured
    except ImportError as exc:
        raise RuntimeError("This PyTorch build does not expose to_sparse_semi_structured.") from exc
    if weight.device.type != "cuda":
        raise RuntimeError("Semi-structured sparse tensors require CUDA.")
    return to_sparse_semi_structured(weight)
