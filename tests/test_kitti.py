import numpy as np
import pytest

from dataloaders.kitti import load

KITTI_ROOT = "/Users/jellybean/Downloads/neu/_cs/cs5330/project/datasets/kitti/data_scene_flow/training"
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
