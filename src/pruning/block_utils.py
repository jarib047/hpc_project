from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MaskSummary:
    name: str
    shape: tuple[int, ...]
    active: int
    total: int

    @property
    def sparsity(self) -> float:
        return 1.0 - (self.active / max(self.total, 1))


def move_axis_last(tensor: torch.Tensor, axis: int) -> tuple[torch.Tensor, int]:
    """Move a grouping axis to the end and return the normalized axis."""
    axis = axis % tensor.ndim
    return tensor.movedim(axis, -1), axis


def restore_axis(tensor: torch.Tensor, axis: int) -> torch.Tensor:
    """Undo move_axis_last for tensors with the same rank."""
    return tensor.movedim(-1, axis)


def assert_groupable_2of4(tensor: torch.Tensor, axis: int = -1) -> None:
    if tensor.ndim == 0:
        raise ValueError("2:4 masks require at least one dimension.")
    size = tensor.shape[axis % tensor.ndim]
    if size % 4 != 0:
        raise ValueError(f"Axis {axis} length must be divisible by 4, got {size}.")


def assert_valid_2of4_mask(mask: torch.Tensor, axis: int = -1) -> None:
    """Raise if every 4-value block does not contain exactly two active entries."""
    assert_groupable_2of4(mask, axis=axis)
    work, _ = move_axis_last(mask != 0, axis)
    blocks = work.reshape(*work.shape[:-1], work.shape[-1] // 4, 4)
    counts = blocks.to(torch.int64).sum(dim=-1)
    if not torch.all(counts == 2):
        bad = torch.nonzero(counts != 2, as_tuple=False)
        first = bad[0].tolist() if bad.numel() else []
        raise ValueError(f"Invalid 2:4 mask: block {first} has {counts[tuple(first)].item()} active entries.")


def topk_2of4_mask(scores: torch.Tensor, axis: int = -1) -> torch.Tensor:
    """Create a strict 2:4 mask by keeping the top two scores in every quartet."""
    assert_groupable_2of4(scores, axis=axis)
    work, normalized_axis = move_axis_last(scores, axis)
    blocks = work.reshape(*work.shape[:-1], work.shape[-1] // 4, 4)
    top_idx = torch.topk(blocks, k=2, dim=-1).indices
    block_mask = torch.zeros_like(blocks, dtype=torch.bool)
    block_mask.scatter_(-1, top_idx, True)
    mask = block_mask.reshape_as(work)
    restored = restore_axis(mask, normalized_axis)
    assert_valid_2of4_mask(restored, axis=axis)
    return restored


def soft_threshold_2of4_mask(scores: torch.Tensor, axis: int = -1) -> torch.Tensor:
    """Create a sparse continuous mask by subtracting each quartet's 2nd-smallest score.

    For a 4-block ``x``, this returns ``relu(x - kth_smallest(x, 2))``.
    With distinct scores, the two smallest entries become zero and the two
    largest remain positive, preserving a 2:4 nonzero pattern.
    """
    assert_groupable_2of4(scores, axis=axis)
    work, normalized_axis = move_axis_last(scores.float(), axis)
    blocks = work.reshape(*work.shape[:-1], work.shape[-1] // 4, 4)
    threshold = torch.kthvalue(blocks, k=2, dim=-1, keepdim=True).values
    soft_blocks = torch.clamp(blocks - threshold, min=0.0)
    mask = soft_blocks.reshape_as(work)
    restored = restore_axis(mask, normalized_axis)
    assert_valid_2of4_mask(restored, axis=axis)
    return restored


def summarize_mask(name: str, mask: torch.Tensor) -> MaskSummary:
    active = int(mask.to(torch.bool).sum().item())
    total = mask.numel()
    return MaskSummary(name=name, shape=tuple(mask.shape), active=active, total=total)


def mask_overlap(mask_a: torch.Tensor, mask_b: torch.Tensor) -> float:
    a = mask_a.to(torch.bool)
    b = mask_b.to(torch.bool)
    denom = torch.logical_or(a, b).sum().item()
    if denom == 0:
        return 1.0
    return torch.logical_and(a, b).sum().item() / denom
