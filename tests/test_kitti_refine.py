from pathlib import Path
import pytest
import torch

from dataloaders.kitti_refine import KittiRefineDataset, random_crop

DATASETS = Path(__file__).resolve().parents[2] / "datasets"  # the datasets folder next to this repo

KITTI_ROOT = str(DATASETS / "kitti/data_scene_flow/training")
SGM_DIR = str(DATASETS / "kitti_sgm_raw")
SCENES = [0, 1, 157]
CROP = (256, 512)


@pytest.fixture
def cropped():
    return KittiRefineDataset(KITTI_ROOT, SGM_DIR, SCENES, crop_size=CROP)


@pytest.fixture
def full():
    return KittiRefineDataset(KITTI_ROOT, SGM_DIR, SCENES, crop_size=None)


def test_length(cropped):
    assert len(cropped) == len(SCENES)


def test_cropped_shapes(cropped):
    x, gt, mask, scene_idx = cropped[0]
    assert x.shape == (5, *CROP)
    assert gt.shape == (1, *CROP)
    assert mask.shape == (1, *CROP)
    assert scene_idx == SCENES[0]


def test_full_image_shapes(full):
    # Without cropping, everything matches the image's own size.
    x, gt, mask, _ = full[0]
    _, h, w = x.shape
    assert x.shape[0] == 5
    assert gt.shape == (1, h, w)
    assert mask.shape == (1, h, w)
    assert h > CROP[0] and w > CROP[1]


def test_dtypes(full):
    x, gt, mask, _ = full[0]
    assert x.dtype == torch.float32
    assert gt.dtype == torch.float32
    assert mask.dtype == torch.bool


def test_input_scaling(full):
    # Disparity divided by DISP_SCALE (128): values mostly within [0, 1].
    # Mask is exactly 0 or 1. RGB divided by 255: within [0, 1].
    x, _, _, _ = full[0]
    disp, sgm_mask, rgb = x[0], x[1], x[2:]

    assert disp.min() >= 0
    assert disp.max() <= 2.0  # far below raw disparities (~100)
    assert torch.all((sgm_mask == 0) | (sgm_mask == 1))
    assert rgb.min() >= 0 and rgb.max() <= 1


def test_holes_are_zero(full):
    # Where SGM gave no estimate, the disparity channel must be 0.
    x, _, _, _ = full[0]
    disp, sgm_mask = x[0], x[1]
    assert torch.all(disp[sgm_mask == 0] == 0)


def test_random_crop_keeps_tensors_aligned():
    # Each value encodes its own position, so identical crops mean the
    # same location was cut from both tensors.
    a = torch.arange(20 * 30).reshape(1, 20, 30)
    b = a.clone()
    for _ in range(10):
        ca, cb = random_crop((8, 12), a, b)
        assert ca.shape == (1, 8, 12)
        assert torch.equal(ca, cb)


def test_random_crop_varies():
    # Repeated crops should land at different locations.
    torch.manual_seed(0)
    a = torch.arange(20 * 30).reshape(1, 20, 30)
    corners = {random_crop((8, 12), a)[0][0, 0, 0].item() for _ in range(20)}
    assert len(corners) > 1
