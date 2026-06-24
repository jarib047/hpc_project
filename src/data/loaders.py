from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding


TASK_TO_KEYS = {
    "sst2": ("sentence", None),
    "mrpc": ("sentence1", "sentence2"),
    "rte": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
}


@dataclass
class GlueLoaders:
    train: DataLoader
    validation: DataLoader
    test: DataLoader | None
    calibration: DataLoader


def _efficientred_validation_test_split(encoded, task: str, seed: int):
    validation_name = "validation_matched" if task == "mnli" else "validation"
    validation_dataset = encoded[validation_name]
    indices = np.random.RandomState(seed=seed).permutation(len(validation_dataset)).tolist()
    if task in {"mnli", "qnli", "qqp"}:
        split_size = min(1000, len(validation_dataset))
    elif task in {"sst2", "cola", "stsb", "mrpc", "rte"}:
        split_size = len(validation_dataset) // 2
    else:
        raise ValueError(f"Unsupported EfficientRED split task: {task}")

    if task == "cola":
        test_indices = indices[:split_size]
        validation_indices = indices[split_size:]
    else:
        validation_indices = indices[:split_size]
        test_indices = indices[split_size:]
    return validation_dataset.select(validation_indices), validation_dataset.select(test_indices)


def build_glue_loaders(
    tokenizer,
    task: str,
    batch_size: int,
    max_length: int,
    calibration_batches: int = 16,
    split_scheme: str = "glue",
    seed: int = 13,
) -> GlueLoaders:
    task = task.lower()
    split_scheme = split_scheme.lower()
    raw = load_dataset("glue", task)
    key1, key2 = TASK_TO_KEYS[task]

    def preprocess(batch):
        args = (batch[key1],) if key2 is None else (batch[key1], batch[key2])
        result = tokenizer(*args, truncation=True, max_length=max_length)
        result["labels"] = batch["label"]
        return result

    encoded = raw.map(preprocess, batched=True, remove_columns=raw["train"].column_names)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train = DataLoader(encoded["train"], batch_size=batch_size, shuffle=True, collate_fn=collator)
    if split_scheme == "glue":
        validation_dataset = encoded["validation"]
        test_dataset = None
    elif split_scheme == "efficientred":
        validation_dataset, test_dataset = _efficientred_validation_test_split(encoded, task, seed)
    else:
        raise ValueError(f"Unknown split scheme: {split_scheme}")
    validation = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)
    test = None if test_dataset is None else DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)
    cal_size = min(len(encoded["train"]), batch_size * calibration_batches)
    calibration = DataLoader(encoded["train"].select(range(cal_size)), batch_size=batch_size, shuffle=False, collate_fn=collator)
    return GlueLoaders(train=train, validation=validation, test=test, calibration=calibration)
