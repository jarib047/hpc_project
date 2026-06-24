import pytest
import torch

from src.pruning.block_utils import assert_valid_2of4_mask, mask_overlap, soft_threshold_2of4_mask, topk_2of4_mask


def test_topk_2of4_mask_is_valid():
    scores = torch.tensor([[1.0, 2.0, 3.0, 4.0, 4.0, 1.0, 3.0, 2.0]])
    mask = topk_2of4_mask(scores, axis=-1)
    assert_valid_2of4_mask(mask, axis=-1)
    assert mask.tolist() == [[False, False, True, True, True, False, True, False]]


def test_invalid_mask_raises():
    mask = torch.tensor([[1, 1, 1, 0]])
    with pytest.raises(ValueError):
        assert_valid_2of4_mask(mask, axis=-1)


def test_soft_threshold_2of4_mask_is_valid():
    scores = torch.tensor([[1.0, 2.0, 3.0, 4.0, 4.0, 1.0, 3.0, 2.0]])
    mask = soft_threshold_2of4_mask(scores, axis=-1)
    assert_valid_2of4_mask(mask, axis=-1)
    assert mask.tolist() == [[0.0, 0.0, 1.0, 2.0, 2.0, 0.0, 1.0, 0.0]]


def test_mask_overlap_jaccard():
    a = torch.tensor([1, 1, 0, 0], dtype=torch.bool)
    b = torch.tensor([1, 0, 1, 0], dtype=torch.bool)
    assert mask_overlap(a, b) == pytest.approx(1 / 3)
