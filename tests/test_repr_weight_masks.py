import torch
from torch import nn
from torch.utils.data import DataLoader

from src.pruning.mask_builders import build_repr_weight_masks


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Linear(4, 2, bias=False)
        with torch.no_grad():
            self.mlp.weight.copy_(
                torch.tensor(
                    [
                        [10.0, 1.0, 1.0, 1.0],
                        [1.0, 10.0, 1.0, 1.0],
                    ]
                )
            )

    def forward(self, input_ids):
        return self.mlp(input_ids.float())


def test_repr_weight_mask_combines_activation_and_weight_per_row():
    model = TinyModel()
    dataloader = DataLoader(
        [{"input_ids": torch.tensor([[1.0, 1.0, 3.0, 4.0]])}],
        batch_size=None,
    )

    masks = build_repr_weight_masks(
        model,
        dataloader,
        target_layers="mlp",
        repr_module="efficientred.representation",
        method="activation_l1",
    )

    assert masks["mlp"].tolist() == [
        [True, False, False, True],
        [False, True, False, True],
    ]

