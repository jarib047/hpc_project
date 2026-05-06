from __future__ import annotations

import statistics
import time

import torch


def sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_callable(fn, device: torch.device, warmup: int = 10, repeats: int = 50) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    sync_if_cuda(device)
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        sync_if_cuda(device)
        timings.append((time.perf_counter() - start) * 1000.0)
    return {
        "mean_ms": statistics.mean(timings),
        "median_ms": statistics.median(timings),
        "std_ms": statistics.pstdev(timings) if len(timings) > 1 else 0.0,
    }
