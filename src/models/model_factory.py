from __future__ import annotations

from transformers import AutoModelForSequenceClassification, AutoTokenizer


def num_labels_for_task(task: str) -> int:
    task = task.lower()
    if task == "stsb":
        return 1
    return 2 if task in {"sst2", "mrpc", "rte", "qnli"} else 2


def load_model_and_tokenizer(model_name: str, task: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels_for_task(task))
    return model, tokenizer
