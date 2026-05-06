from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


class MaskedLinear(nn.Module):
    """Linear layer that applies a fixed mask to weights at every forward pass."""

    def __init__(self, linear: nn.Linear, mask: torch.Tensor) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias
        self.register_buffer("mask", mask.to(dtype=self.weight.dtype, device=self.weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.mask, self.bias)

    def apply_mask_to_weight(self) -> None:
        with torch.no_grad():
            self.weight.mul_(self.mask)


@dataclass
class PatchResult:
    patched_layers: list[str]


def _set_module(root: nn.Module, dotted_name: str, module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], module)


def apply_masks_to_model(model: nn.Module, masks: dict[str, torch.Tensor]) -> PatchResult:
    patched: list[str] = []
    modules = dict(model.named_modules())
    for name, mask in masks.items():
        module = modules.get(name)
        if isinstance(module, MaskedLinear):
            module.mask.copy_(mask.to(module.mask.device, dtype=module.mask.dtype))
            module.apply_mask_to_weight()
            patched.append(name)
        elif isinstance(module, nn.Linear):
            wrapped = MaskedLinear(module, mask)
            wrapped.apply_mask_to_weight()
            _set_module(model, name, wrapped)
            patched.append(name)
        else:
            raise ValueError(f"Cannot apply mask to non-linear module '{name}'.")
    return PatchResult(patched_layers=patched)


def enforce_masks(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, MaskedLinear):
            module.apply_mask_to_weight()
