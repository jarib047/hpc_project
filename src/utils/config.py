from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


def load_yaml_config(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    parent = data.pop("inherits", None)
    if parent:
        base = load_yaml_config(parent)
        base.update(data)
        return base
    return data


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument(
        "--method",
        choices=[
            "dense",
            "efficientred",
            "weight_2of4",
            "weight_2of4_relu2",
            "repr_2of4",
            "repr_soft_2of4",
            "repr_weight_2of4",
            "repr_drift_2of4",
            "repr_drift_weight_2of4",
            "hybrid_2of4",
            "ffn_output_2of4",
            "ffn_output_weight_2of4",
        ],
        default=None,
    )
    parser.add_argument("--repr_module", type=str, default=None)
    parser.add_argument("--repr_score", type=str, default=None)
    parser.add_argument("--weight_score", type=str, default=None)
    parser.add_argument("--hybrid_rule", type=str, default=None)
    parser.add_argument("--mask_update_freq", type=str, default=None)
    parser.add_argument("--target_layers", choices=["mlp", "attn", "all"], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--warmup_ratio", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--calibration_batches", type=int, default=None)
    parser.add_argument("--split_scheme", choices=["glue", "efficientred"], default=None)
    parser.add_argument("--drift_warmup_epochs", type=int, default=None)


def merge_args(defaults: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    config = dict(defaults)
    config.update(load_yaml_config(args.config))
    for key, value in vars(args).items():
        if key != "config" and value is not None:
            config[key] = value
    Path(config["output_dir"]).mkdir(parents=True, exist_ok=True)
    return config
