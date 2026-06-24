from __future__ import annotations

import re

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
from transformers.modeling_outputs import SequenceClassifierOutput

from src.models.model_factory import num_labels_for_task


class ClassifierHead(nn.Module):
    """RoBERTa/BERT-style classifier head over the CLS token."""

    def __init__(self, hidden_size: int, num_labels: int) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout()
        self.out_proj = nn.Linear(hidden_size, num_labels)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states[:, 0, :]
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        return self.out_proj(x)


class REDLayer(nn.Module):
    """EfficientRED activation transform around a frozen linear layer."""

    def __init__(self, wrapped: nn.Module, hidden_size: int) -> None:
        super().__init__()
        self.wrapped = wrapped
        self.scaling_var = nn.Parameter(torch.ones(1, hidden_size))
        self.bias_var = nn.Parameter(torch.zeros(1, hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden_states = self.wrapped(x)
        return hidden_states * self.scaling_var + self.bias_var


class EfficientREDBaseline(nn.Module):
    """Frozen-backbone EfficientRED baseline for sequence classification."""

    def __init__(self, base_model: nn.Module, num_labels: int, target_layers: str = "mlp") -> None:
        super().__init__()
        self.base_model = base_model
        self.num_labels = num_labels
        self.target_layers = target_layers
        self.hidden_size = int(base_model.config.hidden_size)
        self.freeze_base_model()
        self.replace_layers(target_layers)
        self.classifier = ClassifierHead(self.hidden_size, num_labels)

    def freeze_base_model(self) -> None:
        for parameter in self.base_model.parameters():
            parameter.requires_grad = False

    def _should_replace(self, name: str, target_layers: str) -> bool:
        lname = name.lower()
        if target_layers == "mlp":
            return bool(re.search(r"\d+\.output\.dense$", lname))
        if target_layers == "attn":
            return "attention.output.dense" in lname or "attn.output.dense" in lname
        if target_layers == "all":
            return lname.endswith("output.dense")
        raise ValueError(f"Unknown target layer selector for EfficientRED baseline: {target_layers}")

    def replace_layers(self, target_layers: str) -> None:
        names = [name for name, module in self.base_model.named_modules() if isinstance(module, nn.Linear)]
        for name in names:
            if not self._should_replace(name, target_layers):
                continue
            parent_name, child_name = name.rsplit(".", 1)
            parent = self.base_model.get_submodule(parent_name)
            wrapped = getattr(parent, child_name)
            setattr(parent, child_name, REDLayer(wrapped, self.hidden_size))

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        logits = self.classifier(outputs.last_hidden_state)
        loss = None
        if labels is not None:
            if self.num_labels == 1:
                loss = nn.functional.mse_loss(logits.squeeze(), labels.squeeze())
            else:
                loss = nn.functional.cross_entropy(logits.view(-1, self.num_labels), labels.view(-1))
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def save_pretrained(self, output_dir: str) -> None:
        torch.save(self.state_dict(), f"{output_dir}/pytorch_model.bin")
        self.base_model.config.save_pretrained(output_dir)


def load_efficientred_model_and_tokenizer(model_name: str, task: str, target_layers: str = "mlp"):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    base_model = AutoModel.from_pretrained(model_name)
    model = EfficientREDBaseline(
        base_model=base_model,
        num_labels=num_labels_for_task(task),
        target_layers=target_layers,
    )
    return model, tokenizer

