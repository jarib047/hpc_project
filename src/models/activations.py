from __future__ import annotations

import torch
from torch import nn


class SquaredReLU(nn.Module):
    """Squared ReLU activation: relu(x)^2."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x).pow(2)


def replace_gelu_with_squared_relu(model: nn.Module) -> list[str]:
    """Replace Hugging Face BERT-style FFN GELU activations with squared ReLU."""
    replaced: list[str] = []
    for name, module in model.named_modules():
        if hasattr(module, "intermediate_act_fn"):
            setattr(module, "intermediate_act_fn", SquaredReLU())
            replaced.append(f"{name}.intermediate_act_fn")
    return replaced

