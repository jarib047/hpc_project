from __future__ import annotations

from dataclasses import dataclass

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
    calibration: DataLoader


def build_glue_loaders(tokenizer, task: str, batch_size: int, max_length: int, calibration_batches: int = 16) -> GlueLoaders:
    task = task.lower()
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
    validation = DataLoader(encoded["validation"], batch_size=batch_size, shuffle=False, collate_fn=collator)
    cal_size = min(len(encoded["train"]), batch_size * calibration_batches)
    calibration = DataLoader(encoded["train"].select(range(cal_size)), batch_size=batch_size, shuffle=False, collate_fn=collator)
    return GlueLoaders(train=train, validation=validation, calibration=calibration)
