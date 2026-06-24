from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.models.activations import replace_gelu_with_squared_relu
from src.models.model_factory import num_labels_for_task
from src.utils.profiling import time_callable


def iter_run_dirs(outputs_dir: Path, methods: set[str] | None, tasks: set[str] | None):
    for method_dir in sorted(path for path in outputs_dir.iterdir() if path.is_dir()):
        method = method_dir.name
        if methods is not None and method not in methods:
            continue
        for task_dir in sorted(path for path in method_dir.iterdir() if path.is_dir()):
            task = task_dir.name
            if tasks is not None and task not in tasks:
                continue
            checkpoint_dir = task_dir / "final"
            if checkpoint_dir.is_dir():
                yield method, task, checkpoint_dir


def load_checkpoint(checkpoint_dir: Path, task: str, method: str, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_dir,
        num_labels=num_labels_for_task(task),
    )
    if method == "weight_2of4_relu2":
        replace_gelu_with_squared_relu(model)
    model.eval().to(device)
    return model, tokenizer


def build_synthetic_batch(tokenizer, batch_size: int, seq_len: int, device: torch.device) -> dict[str, torch.Tensor]:
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    return {
        "input_ids": torch.full((batch_size, seq_len), int(pad_id), dtype=torch.long, device=device),
        "attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long, device=device),
    }


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method",
        "task",
        "checkpoint",
        "device",
        "batch_size",
        "seq_len",
        "warmup",
        "repeats",
        "mean_ms",
        "median_ms",
        "std_ms",
        "examples_per_second_mean",
        "note",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_filter(value: str) -> set[str] | None:
    if value.lower() in {"all", "*"}:
        return None
    return {item.strip() for item in value.split(",") if item.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark saved hpc_project output checkpoints across methods and tasks."
    )
    parser.add_argument("--outputs_dir", default="outputs")
    parser.add_argument("--methods", default="all", help="Comma-separated methods or 'all'.")
    parser.add_argument("--tasks", default="all", help="Comma-separated tasks or 'all'.")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--output_csv", default="outputs/latency_comparison.csv")
    args = parser.parse_args()

    outputs_dir = Path(args.outputs_dir)
    methods = parse_filter(args.methods)
    tasks = parse_filter(args.tasks)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, object]] = []

    for method, task, checkpoint_dir in iter_run_dirs(outputs_dir, methods, tasks):
        try:
            model, tokenizer = load_checkpoint(checkpoint_dir, task, method, device)
            batch = build_synthetic_batch(tokenizer, args.batch_size, args.seq_len, device)
            with torch.no_grad():
                timing = time_callable(lambda: model(**batch), device, args.warmup, args.repeats)
            mean_ms = float(timing["mean_ms"])
            rows.append(
                {
                    "method": method,
                    "task": task,
                    "checkpoint": str(checkpoint_dir),
                    "device": str(device),
                    "batch_size": args.batch_size,
                    "seq_len": args.seq_len,
                    "warmup": args.warmup,
                    "repeats": args.repeats,
                    **timing,
                    "examples_per_second_mean": (args.batch_size * 1000.0 / mean_ms) if mean_ms > 0 else 0.0,
                    "note": "checkpoint inference; masked methods run through dense PyTorch kernels unless the saved model itself uses a sparse backend",
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "method": method,
                    "task": task,
                    "checkpoint": str(checkpoint_dir),
                    "device": str(device),
                    "batch_size": args.batch_size,
                    "seq_len": args.seq_len,
                    "warmup": args.warmup,
                    "repeats": args.repeats,
                    "mean_ms": "",
                    "median_ms": "",
                    "std_ms": "",
                    "examples_per_second_mean": "",
                    "note": f"error: {exc}",
                }
            )

    write_rows(Path(args.output_csv), rows)
    print(f"Wrote {len(rows)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()
