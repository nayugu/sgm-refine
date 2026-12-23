from pathlib import Path
import numpy as np
import pytest

from dataloaders.kitti import load

DATASETS = Path(__file__).resolve().parents[2] / "datasets"  # the datasets folder next to this repo

KITTI_ROOT = str(DATASETS / "kitti/data_scene_flow/training")
SAMPLE = 1


@pytest.fixture
def scene():
    return load(KITTI_ROOT, SAMPLE)


def test_same_shapes(scene):
    left, right, disp, mask = scene
    assert left.shape == right.shape, "Left and right shapes must match"
    assert left.shape[:2] == disp.shape, "Left and disparity shapes must match"
    assert left.shape[:2] == mask.shape, "Left and mask shapes must match"


def test_invalid_disparities_are_zero(scene):
    _left, _right, disp, mask = scene
    assert (disp[~mask] == 0).all(), (
        "Expected disparity map to have zeros for non-existant ground truth"
    )


def test_noc_is_subset_of_occ():
    _, _, _, occ_mask = load(KITTI_ROOT, SAMPLE, occ=True)
    _, _, _, noc_mask = load(KITTI_ROOT, SAMPLE, occ=False)

    assert ((occ_mask & noc_mask) == noc_mask).all(), (
        "Expected non-occluded ground truth to be subset of all ground truths"
    )


def test_dtypes(scene):
    left, right, disp, mask = scene
    assert left.dtype == np.uint8
    assert right.dtype == np.uint8
    assert disp.dtype == np.float32
    assert mask.dtype == np.bool_


from dataloaders.kitti import read_disparity
from scripts.run_sgm import save_kitti_disparity


def test_save_read_round_trip(tmp_path):
    disp = np.array([[10.25, 0.0, 63.5], [1.0, 127.75, 5.0]], dtype=np.float32)
    mask = np.array([[True, False, True], [True, True, False]])

    path = tmp_path / "disp.png"
    save_kitti_disparity(path, disp, mask)
    disp_read, mask_read = read_disparity(path)

    assert np.array_equal(mask_read, mask)
    # The format stores 1/256-pixel steps, so allow that rounding.
    assert np.allclose(disp_read[mask], disp[mask], atol=1 / 256)
    assert np.all(disp_read[~mask] == 0)


def test_valid_zero_disparity_stays_valid(tmp_path):
    # A valid disparity of 0 must not be read back as invalid, since the
    # KITTI format uses a stored 0 to mean "invalid".
    disp = np.array([[0.0, 0.001, 10.0]], dtype=np.float32)
    mask = np.array([[True, True, True]])

    path = tmp_path / "disp.png"
    save_kitti_disparity(path, disp, mask)
    disp_read, mask_read = read_disparity(path)

    assert mask_read.all()
    # Stored as the smallest nonzero value, 1/256 px, within format precision.
    assert np.allclose(disp_read, disp, atol=1 / 256)
