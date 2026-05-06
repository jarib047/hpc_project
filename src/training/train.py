from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.optim import AdamW
from tqdm import tqdm
from transformers import get_scheduler

from src.data.loaders import build_glue_loaders
from src.models.model_factory import load_model_and_tokenizer
from src.models.sparse_wrappers import apply_masks_to_model, enforce_masks
from src.pruning.mask_builders import build_hybrid_masks, build_repr_masks, build_weight_masks, validate_and_save_masks
from src.pruning.mask_updaters import MaskUpdateConfig, maybe_update_masks
from src.training.checkpointing import save_checkpoint
from src.training.eval import evaluate_model
from src.utils.config import add_common_args, merge_args
from src.utils.logging import append_csv, write_csv
from src.utils.seed import set_seed


DEFAULTS = {
    "model": "bert-base-uncased",
    "task": "sst2",
    "method": "dense",
    "repr_module": "efficientred.representation",
    "repr_score": "activation_l1",
    "weight_score": "magnitude",
    "hybrid_rule": "normalized_sum",
    "mask_update_freq": "none",
    "target_layers": "mlp",
    "epochs": 3,
    "batch_size": 16,
    "learning_rate": 2.0e-5,
    "max_length": 128,
    "warmup_ratio": 0.06,
    "seed": 13,
    "output_dir": "outputs/run",
    "calibration_batches": 16,
}


def build_masks_for_method(model, loaders, cfg):
    method = cfg["method"]
    if method == "dense":
        return {}
    if method == "weight_2of4":
        return build_weight_masks(model, cfg["target_layers"], cfg["weight_score"])
    if method == "repr_2of4":
        return build_repr_masks(model, loaders.calibration, cfg["target_layers"], cfg["repr_module"], cfg["repr_score"])
    if method == "hybrid_2of4":
        return build_hybrid_masks(
            model,
            loaders.calibration,
            cfg["target_layers"],
            cfg["repr_module"],
            cfg["repr_score"],
            cfg["weight_score"],
            cfg["hybrid_rule"],
        )
    raise ValueError(f"Unknown method: {method}")


def train(cfg: dict) -> dict[str, float]:
    set_seed(int(cfg["seed"]))
    output_dir = Path(cfg["output_dir"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_model_and_tokenizer(cfg["model"], cfg["task"])
    loaders = build_glue_loaders(tokenizer, cfg["task"], cfg["batch_size"], cfg["max_length"], cfg["calibration_batches"])
    model.to(device)

    masks = build_masks_for_method(model, loaders, cfg)
    if masks:
        rows = validate_and_save_masks(masks, output_dir)
        write_csv(output_dir / "mask_summary.csv", rows)
        apply_masks_to_model(model, masks)

    optimizer = AdamW(model.parameters(), lr=float(cfg["learning_rate"]))
    steps = len(loaders.train) * int(cfg["epochs"])
    scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=int(steps * float(cfg["warmup_ratio"])),
        num_training_steps=steps,
    )

    for epoch in range(int(cfg["epochs"])):
        model.train()
        progress = tqdm(loaders.train, desc=f"epoch {epoch + 1}")
        for batch in progress:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            outputs.loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            enforce_masks(model)
            progress.set_postfix(loss=float(outputs.loss.detach().cpu()))

        metrics = evaluate_model(model, loaders.validation, cfg["task"], device)
        append_csv(output_dir / "metrics.csv", {"epoch": epoch + 1, "method": cfg["method"], **metrics})
        if cfg["mask_update_freq"] == "epoch" and cfg["method"] != "dense":
            update_cfg = MaskUpdateConfig(
                method=cfg["method"],
                target_layers=cfg["target_layers"],
                weight_score=cfg["weight_score"],
                repr_score=cfg["repr_score"],
                repr_module=cfg["repr_module"],
                hybrid_rule=cfg["hybrid_rule"],
            )
            updated_masks = maybe_update_masks(model, loaders.calibration, update_cfg, epoch, "epoch")
            if updated_masks:
                rows = validate_and_save_masks(updated_masks, output_dir / f"epoch_{epoch + 1}_masks")
                write_csv(output_dir / f"mask_summary_epoch_{epoch + 1}.csv", rows)

    final_metrics = evaluate_model(model, loaders.validation, cfg["task"], device)
    append_csv(output_dir / "summary.csv", {"method": cfg["method"], **final_metrics})
    save_checkpoint(model, tokenizer, output_dir, "final")
    return final_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune dense or strict 2:4 sparse transformer models.")
    add_common_args(parser)
    cfg = merge_args(DEFAULTS, parser.parse_args())
    train(cfg)


if __name__ == "__main__":
    main()
