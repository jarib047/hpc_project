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
        if self.bias is not None:
            row_active = mask.to(dtype=torch.bool, device=self.weight.device).reshape(mask.shape[0], -1).any(dim=-1)
            self.register_buffer("bias_mask", row_active.to(dtype=self.bias.dtype, device=self.bias.device))
        else:
            self.bias_mask = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = self.bias
        if bias is not None and self.bias_mask is not None:
            bias = bias * self.bias_mask
        return F.linear(x, self.weight * self.mask, bias)

    def apply_mask_to_weight(self) -> None:
        with torch.no_grad():
            self.weight.mul_(self.mask)
            if self.bias is not None and self.bias_mask is not None:
                self.bias.mul_(self.bias_mask)


class MaskedLayerNormInput(nn.Module):
    """LayerNorm wrapper that applies a fixed mask to its input activations."""

    def __init__(self, layer_norm: nn.LayerNorm, mask: torch.Tensor) -> None:
        super().__init__()
        self.layer_norm = layer_norm
        self.register_buffer("mask", mask.to(dtype=layer_norm.weight.dtype, device=layer_norm.weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer_norm(x * self.mask)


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
            if module.bias is not None and module.bias_mask is not None:
                row_active = mask.to(dtype=torch.bool, device=module.weight.device).reshape(mask.shape[0], -1).any(dim=-1)
                module.bias_mask.copy_(row_active.to(module.bias_mask.device, dtype=module.bias_mask.dtype))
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


def apply_activation_masks_to_layernorms(model: nn.Module, masks: dict[str, torch.Tensor]) -> PatchResult:
    patched: list[str] = []
    modules = dict(model.named_modules())
    for name, mask in masks.items():
        module = modules.get(name)
        if isinstance(module, MaskedLayerNormInput):
            module.mask.copy_(mask.to(module.mask.device, dtype=module.mask.dtype))
            patched.append(name)
        elif isinstance(module, nn.LayerNorm):
            wrapped = MaskedLayerNormInput(module, mask)
            _set_module(model, name, wrapped)
            patched.append(name)
        else:
            raise ValueError(f"Cannot apply activation mask to non-LayerNorm module '{name}'.")
    return PatchResult(patched_layers=patched)


def enforce_masks(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, MaskedLinear):
            module.apply_mask_to_weight()
