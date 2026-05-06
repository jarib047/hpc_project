from __future__ import annotations

from collections import defaultdict

import torch


class RepresentationCollector:
    """Forward-hook collector for simple activation statistics."""

    def __init__(self, layer_names: list[str], stats: list[str] | None = None) -> None:
        self.layer_names = set(layer_names)
        self.stats = stats or ["l1_mean", "var"]
        self._handles = []
        self._sum_abs = defaultdict(float)
        self._sum = defaultdict(float)
        self._sum_sq = defaultdict(float)
        self._count = defaultdict(int)

    def attach(self, model) -> None:
        for name, module in model.named_modules():
            if name in self.layer_names:
                self._handles.append(module.register_forward_hook(self._hook(name)))

    def _hook(self, name: str):
        def hook(_module, inputs, _output):
            x = inputs[0].detach().float()
            dims = tuple(range(x.ndim - 1))
            count = int(x.numel() / x.shape[-1])
            self._sum_abs[name] += x.abs().sum(dim=dims).cpu()
            self._sum[name] += x.sum(dim=dims).cpu()
            self._sum_sq[name] += (x * x).sum(dim=dims).cpu()
            self._count[name] += count

        return hook

    def finalize(self) -> dict[str, dict[str, torch.Tensor]]:
        result = {}
        for name in self.layer_names:
            count = max(self._count[name], 1)
            mean = self._sum[name] / count
            result[name] = {"l1_mean": self._sum_abs[name] / count}
            if "var" in self.stats:
                result[name]["var"] = self._sum_sq[name] / count - mean.square()
        self.close()
        return result

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
