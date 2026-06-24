from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.optim import AdamW
from tqdm import tqdm
from transformers import get_scheduler

from src.data.loaders import build_glue_loaders
from src.models.activations import replace_gelu_with_squared_relu
from src.models.efficientred_baseline import load_efficientred_model_and_tokenizer
from src.models.model_factory import load_model_and_tokenizer
from src.models.sparse_wrappers import apply_activation_masks_to_layernorms, apply_masks_to_model, enforce_masks
from src.pruning.activation_masks import build_ffn_output_activation_masks, build_ffn_output_weight_row_masks
from src.pruning.drift_scores import build_activation_drift_masks, build_activation_drift_weight_masks
from src.pruning.mask_builders import (
    build_hybrid_masks,
    build_repr_masks,
    build_repr_soft_masks,
    build_repr_weight_masks,
    build_weight_masks,
    validate_and_save_masks,
)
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
    "split_scheme": "efficientred",
    "drift_warmup_epochs": 1,
}


def build_masks_for_method(model, loaders, cfg):
    method = cfg["method"]
    if method in {
        "dense",
        "efficientred",
        "ffn_output_2of4",
        "ffn_output_weight_2of4",
        "repr_drift_2of4",
        "repr_drift_weight_2of4",
    }:
        return {}
    if method in {"weight_2of4", "weight_2of4_relu2"}:
        return build_weight_masks(model, cfg["target_layers"], cfg["weight_score"])
    if method == "repr_2of4":
        return build_repr_masks(model, loaders.calibration, cfg["target_layers"], cfg["repr_module"], cfg["repr_score"])
    if method == "repr_soft_2of4":
        return build_repr_soft_masks(model, loaders.calibration, cfg["target_layers"], cfg["repr_module"], cfg["repr_score"])
    if method == "repr_weight_2of4":
        return build_repr_weight_masks(model, loaders.calibration, cfg["target_layers"], cfg["repr_module"], cfg["repr_score"])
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


def parameter_summary(model) -> dict[str, float]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {
        "total_parameters": float(total),
        "trainable_parameters": float(trainable),
        "trainable_fraction": float(trainable / max(total, 1)),
    }


def freeze_backbone_for_reference(model) -> None:
    """Freeze the underlying encoder while leaving classifier parameters trainable."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    for name, parameter in model.named_parameters():
        if name.startswith("classifier"):
            parameter.requires_grad = True


def train_one_epoch(model, dataloader, optimizer, scheduler, device: torch.device, desc: str) -> None:
    model.train()
    progress = tqdm(dataloader, desc=desc)
    for batch in progress:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        outputs.loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        enforce_masks(model)
        progress.set_postfix(loss=float(outputs.loss.detach().cpu()))


def build_optimizer_and_scheduler(model, loaders, cfg, epochs: int):
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise ValueError("Model has no trainable parameters.")
    optimizer = AdamW(trainable_parameters, lr=float(cfg["learning_rate"]))
    steps = len(loaders.train) * epochs
    scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=int(steps * float(cfg["warmup_ratio"])),
        num_training_steps=steps,
    )
    return optimizer, scheduler


def train(cfg: dict) -> dict[str, float]:
    set_seed(int(cfg["seed"]))
    output_dir = Path(cfg["output_dir"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cfg["method"] == "efficientred":
        model, tokenizer = load_efficientred_model_and_tokenizer(cfg["model"], cfg["task"], cfg["target_layers"])
    else:
        model, tokenizer = load_model_and_tokenizer(cfg["model"], cfg["task"])
    if cfg["method"] == "weight_2of4_relu2":
        replaced = replace_gelu_with_squared_relu(model)
        if not replaced:
            raise ValueError("No GELU-like intermediate activations were replaced.")
    loaders = build_glue_loaders(
        tokenizer,
        cfg["task"],
        cfg["batch_size"],
        cfg["max_length"],
        cfg["calibration_batches"],
        cfg["split_scheme"],
        int(cfg["seed"]),
    )
    model.to(device)

    if cfg["method"] in {"repr_drift_2of4", "repr_drift_weight_2of4"}:
        warmup_epochs = int(cfg["drift_warmup_epochs"])
        reference_model, _ = load_model_and_tokenizer(cfg["model"], cfg["task"])
        freeze_backbone_for_reference(reference_model)
        reference_model.to(device)
        reference_optimizer, reference_scheduler = build_optimizer_and_scheduler(reference_model, loaders, cfg, warmup_epochs)
        for epoch in range(warmup_epochs):
            train_one_epoch(
                reference_model,
                loaders.train,
                reference_optimizer,
                reference_scheduler,
                device,
                desc=f"frozen reference epoch {epoch + 1}",
            )

        warmup_optimizer, warmup_scheduler = build_optimizer_and_scheduler(model, loaders, cfg, warmup_epochs)
        for epoch in range(warmup_epochs):
            train_one_epoch(
                model,
                loaders.train,
                warmup_optimizer,
                warmup_scheduler,
                device,
                desc=f"drift target warmup epoch {epoch + 1}",
            )

        if cfg["method"] == "repr_drift_weight_2of4":
            masks = build_activation_drift_weight_masks(reference_model, model, loaders.calibration, cfg["target_layers"], device)
        else:
            masks = build_activation_drift_masks(reference_model, model, loaders.calibration, cfg["target_layers"], device)
        rows = validate_and_save_masks(masks, output_dir)
        write_csv(output_dir / "mask_summary.csv", rows)
        apply_masks_to_model(model, masks)
        del reference_model, reference_optimizer, reference_scheduler, warmup_optimizer, warmup_scheduler

    masks = build_masks_for_method(model, loaders, cfg)
    if masks:
        rows = validate_and_save_masks(masks, output_dir)
        write_csv(output_dir / "mask_summary.csv", rows)
        apply_masks_to_model(model, masks)

    activation_masks = {}
    if cfg["method"] == "ffn_output_2of4":
        activation_masks = build_ffn_output_activation_masks(model, loaders.calibration)
        rows = validate_and_save_masks(activation_masks, output_dir)
        write_csv(output_dir / "activation_mask_summary.csv", rows)
        apply_activation_masks_to_layernorms(model, activation_masks)
    elif cfg["method"] == "ffn_output_weight_2of4":
        masks = build_ffn_output_weight_row_masks(model, loaders.calibration)
        rows = validate_and_save_masks(masks, output_dir, axis=0)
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

        val_metrics = evaluate_model(model, loaders.validation, cfg["task"], device)
        row = {"epoch": epoch + 1, "method": cfg["method"], **{f"val_{k}": v for k, v in val_metrics.items()}}
        if loaders.test is not None:
            test_metrics = evaluate_model(model, loaders.test, cfg["task"], device)
            row.update({f"test_{k}": v for k, v in test_metrics.items()})
        append_csv(output_dir / "metrics.csv", row)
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
    summary = {
        "method": cfg["method"],
        **parameter_summary(model),
        **{f"val_{k}": v for k, v in final_metrics.items()},
    }
    if loaders.test is not None:
        test_metrics = evaluate_model(model, loaders.test, cfg["task"], device)
        summary.update({f"test_{k}": v for k, v in test_metrics.items()})
    append_csv(output_dir / "summary.csv", summary)
    if loaders.test is not None:
        printable = []
        if "test_accuracy" in summary:
            printable.append(f"test_acc={summary['test_accuracy']:.6f}")
        if "test_f1" in summary:
            printable.append(f"test_f1={summary['test_f1']:.6f}")
        if printable:
            print("Final test metrics: " + " ".join(printable))
    save_checkpoint(model, tokenizer, output_dir, "final")
    return final_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune dense or strict 2:4 sparse transformer models.")
    add_common_args(parser)
    cfg = merge_args(DEFAULTS, parser.parse_args())
    train(cfg)


if __name__ == "__main__":
    main()
