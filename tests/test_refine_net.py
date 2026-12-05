import pytest
import torch

from models.refine_net import DISP_SCALE, RefineNet


def make_input(batch=2, height=64, width=128):
    """Random input in the expected ranges: disparity/128, mask, RGB in [0, 1]."""
    disp = torch.rand(batch, 1, height, width)
    mask = (torch.rand(batch, 1, height, width) > 0.1).float()
    rgb = torch.rand(batch, 3, height, width)
    return torch.cat([disp * mask, mask, rgb], dim=1)


def test_output_shapes():
    x = make_input()
    refined, log_b = RefineNet()(x)
    assert refined.shape == (2, 1, 64, 128)
    assert log_b.shape == (2, 1, 64, 128)


def test_untrained_network_returns_sgm():
    # Zero-initialized head: refined == SGM disparity, and b = 1 (log b = 0).
    x = make_input()
    refined, log_b = RefineNet()(x)
    assert torch.equal(refined, x[:, 0:1] * DISP_SCALE)
    assert torch.equal(log_b, torch.zeros_like(log_b))


@pytest.mark.parametrize("channels", [8, 16, 32])
def test_width_argument(channels):
    model = RefineNet(channels=channels)
    refined, _ = model(make_input())
    assert refined.shape == (2, 1, 64, 128)


def test_narrower_network_has_fewer_params():
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(RefineNet(channels=16)) < count(RefineNet(channels=32))


def test_full_kitti_size():
    # Fully convolutional: works on a whole KITTI image, not just crops.
    x = make_input(batch=1, height=375, width=1242)
    refined, log_b = RefineNet()(x)
    assert refined.shape == (1, 1, 375, 1242)
    assert log_b.shape == (1, 1, 375, 1242)
