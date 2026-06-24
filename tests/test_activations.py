import torch
from torch import nn

from src.models.activations import SquaredReLU, replace_gelu_with_squared_relu


class TinyIntermediate(nn.Module):
    def __init__(self):
        super().__init__()
        self.intermediate_act_fn = nn.GELU()


def test_squared_relu():
    activation = SquaredReLU()
    values = torch.tensor([-2.0, 0.0, 3.0])
    assert torch.equal(activation(values), torch.tensor([0.0, 0.0, 9.0]))


def test_replace_gelu_with_squared_relu():
    model = nn.Module()
    model.intermediate = TinyIntermediate()

    replaced = replace_gelu_with_squared_relu(model)

    assert replaced == ["intermediate.intermediate_act_fn"]
    assert isinstance(model.intermediate.intermediate_act_fn, SquaredReLU)

