from __future__ import annotations

import argparse

import torch

from src.models.model_factory import load_model_and_tokenizer
from src.utils.profiling import time_callable


def main() -> None:
    parser = argparse.ArgumentParser(description="Dense task-level transformer latency benchmark.")
    parser.add_argument("--model", default="bert-base-uncased")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model_and_tokenizer(args.model, "sst2")
    model.eval().to(device)
    batch = {
        "input_ids": torch.ones(args.batch_size, args.seq_len, dtype=torch.long, device=device),
        "attention_mask": torch.ones(args.batch_size, args.seq_len, dtype=torch.long, device=device),
    }

    with torch.no_grad():
        result = time_callable(lambda: model(**batch), device, args.warmup, args.repeats)
    print(result)


if __name__ == "__main__":
    main()
