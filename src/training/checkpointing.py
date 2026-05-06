from __future__ import annotations

from pathlib import Path

import torch


def save_checkpoint(model, tokenizer, output_dir: str | Path, name: str = "checkpoint") -> Path:
    path = Path(output_dir) / name
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


def save_scores(scores: dict[str, torch.Tensor], output_dir: str | Path, name: str = "scores.pt") -> None:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in scores.items()}, path / name)
