from __future__ import annotations

import argparse

import torch
from torch import nn

from src.pruning.block_utils import topk_2of4_mask
from src.systems.conversion import to_torch_semi_structured
from src.utils.profiling import time_callable


def main() -> None:
    parser = argparse.ArgumentParser(description="Microbenchmark dense vs zero-masked vs supported semi-structured linear.")
    parser.add_argument("--m", type=int, default=1024)
    parser.add_argument("--k", type=int, default=3072)
    parser.add_argument("--n", type=int, default=768)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(args.m, args.k, device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)
    dense = nn.Linear(args.k, args.n, bias=False, device=device, dtype=x.dtype).eval()
    mask = topk_2of4_mask(dense.weight.detach().abs(), axis=-1).to(device=device, dtype=x.dtype)
    masked_weight = dense.weight.detach() * mask

    with torch.no_grad():
        rows = {"dense": time_callable(lambda: dense(x), device, args.warmup, args.repeats)}
        rows["zero_masked_dense"] = time_callable(lambda: torch.nn.functional.linear(x, masked_weight), device, args.warmup, args.repeats)
        try:
            sparse_weight = to_torch_semi_structured(masked_weight)
            rows["torch_semi_structured"] = time_callable(lambda: torch.nn.functional.linear(x, sparse_weight), device, args.warmup, args.repeats)
        except RuntimeError as exc:
            rows["torch_semi_structured"] = {"error": str(exc)}
    print(rows)


if __name__ == "__main__":
    main()
