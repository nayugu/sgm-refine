import math

import pytest
import torch

from models.losses import laplacian_nll


@pytest.fixture
def inputs():
    B, H, W = 2, 4, 4
    torch.manual_seed(0)

    refined = torch.randn(B, 1, H, W)
    log_b = torch.randn(B, 1, H, W)
    gt = torch.randn(B, 1, H, W)
    mask = torch.randn(B, 1, H, W) > 0
    return refined, log_b, gt, mask


def test_zero_weights(inputs):
    # All-zero weights give a finite loss of 0 (no division by zero).
    refined, log_b, gt, mask = inputs
    weight = torch.zeros_like(refined)
    loss = laplacian_nll(refined, log_b, gt, mask, weight)
    assert torch.isfinite(loss)
    assert loss == 0


def test_different_shapes(inputs):
    # Should throw if any of refined, log_b, gt, or mask are different shapes.
    refined, log_b, gt, mask = inputs
    gt = gt[:, 0]
    with pytest.raises(AssertionError):
        laplacian_nll(refined, log_b, gt, mask)


def test_clamp_prevents_overflow(inputs):
    # Without the clamp, exp(-log_b) = exp(50) would overflow to inf.
    refined, log_b, gt, mask = inputs
    log_b = torch.full_like(log_b, -50.0)
    loss = laplacian_nll(refined, log_b, gt, mask)
    assert torch.isfinite(loss)


def test_minimum_at_log_abs_error():
    # For a fixed error e, the loss is smallest when log_b = log(|e|).
    gt = torch.zeros(1, 1, 2, 2)
    refined = gt + 2.0  # every pixel off by exactly 2
    mask = torch.ones(1, 1, 2, 2, dtype=torch.bool)

    def loss_at(value):
        log_b = torch.full_like(gt, value)
        return laplacian_nll(refined, log_b, gt, mask)

    best = math.log(2.0)
    assert loss_at(best) < loss_at(best - 0.5)
    assert loss_at(best) < loss_at(best + 0.5)


def test_invalid_pixels_ignored(inputs):
    # Huge errors on pixels without ground truth must not change the loss.
    refined, log_b, gt, mask = inputs
    loss = laplacian_nll(refined, log_b, gt, mask)

    corrupted = torch.where(mask, refined, torch.tensor(1e6))
    loss_corrupted = laplacian_nll(corrupted, log_b, gt, mask)

    assert torch.allclose(loss, loss_corrupted)


def test_weighting():
    # Two pixels with errors 1 and 3, and b = 1 (log_b = 0).
    # Unweighted: (1 + 3) / 2 = 2.
    # Weights [2, 1]: (2*1 + 1*3) / (2 + 1) = 5/3.
    gt = torch.zeros(1, 1, 1, 2)
    refined = torch.tensor([[[[1.0, 3.0]]]])
    log_b = torch.zeros_like(gt)
    mask = torch.ones_like(gt, dtype=torch.bool)

    assert torch.isclose(laplacian_nll(refined, log_b, gt, mask), torch.tensor(2.0))

    weight = torch.tensor([[[[2.0, 1.0]]]])
    loss = laplacian_nll(refined, log_b, gt, mask, weight)
    assert torch.isclose(loss, torch.tensor(5.0 / 3.0))


def test_log_b_zero_is_mean_absolute_error(inputs):
    # With b = 1, the per-pixel loss is |error| * 1 + 0 = |error|.
    refined, _, gt, mask = inputs
    log_b = torch.zeros_like(gt)
    loss = laplacian_nll(refined, log_b, gt, mask)

    expected = torch.abs(refined - gt)[mask].mean()
    assert torch.isclose(loss, expected)


def test_no_valid_pixels():
    # A crop with no ground truth must give a finite loss, not nan.
    gt = torch.zeros(1, 1, 2, 2)
    refined = torch.ones_like(gt)
    log_b = torch.zeros_like(gt)
    mask = torch.zeros_like(gt, dtype=torch.bool)

    loss = laplacian_nll(refined, log_b, gt, mask)
    assert torch.isfinite(loss)
    assert loss == 0
