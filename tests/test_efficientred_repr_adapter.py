import torch
from torch import nn
from torch.utils.data import DataLoader

from src.pruning.mask_builders import load_efficientred_scorer, score_hidden_dims_external


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 2, bias=False)

    def forward(self, input_ids):
        return self.proj(input_ids.float())


def test_loads_sibling_efficientred_representation_module():
    scorer = load_efficientred_scorer("efficientred.representation")
    assert hasattr(scorer, "score_hidden_dims")


def test_scores_linear_input_dimensions_from_calibration_loader():
    model = TinyModel()
    dataloader = DataLoader(
        [
            {"input_ids": torch.tensor([[1.0, -2.0, 3.0, -4.0]])},
            {"input_ids": torch.tensor([[2.0, -4.0, 6.0, -8.0]])},
        ],
        batch_size=None,
    )

    scores = score_hidden_dims_external(
        model,
        "proj",
        dataloader,
        "efficientred.representation",
        "activation_l1",
    )

    assert torch.allclose(scores, torch.tensor([1.5, 3.0, 4.5, 6.0]))

