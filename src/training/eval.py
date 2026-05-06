from __future__ import annotations

import evaluate
import torch
from tqdm import tqdm


@torch.no_grad()
def evaluate_model(model, dataloader, task: str, device: torch.device) -> dict[str, float]:
    metric = evaluate.load("glue", task)
    model.eval()
    losses: list[float] = []
    for batch in tqdm(dataloader, desc="eval", leave=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        losses.append(float(outputs.loss.detach().cpu()))
        preds = outputs.logits.argmax(dim=-1)
        metric.add_batch(predictions=preds.detach().cpu(), references=batch["labels"].detach().cpu())
    result = metric.compute()
    result["loss"] = sum(losses) / max(len(losses), 1)
    return {k: float(v) for k, v in result.items()}
