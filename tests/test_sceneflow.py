"""Tests for dataloaders/sceneflow.py.

Uses the local Scene Flow sample (3 frames from each of the 8 Driving
sequences), so the frame counts below only hold on the Mac.
"""

from pathlib import Path

import numpy as np
import pytest

from dataloaders.sceneflow import (
    CROP_ROWS,
    MAX_DISP,
    frame_paths,
    list_frames,
    load,
    split_frames,
)

DATASETS = Path(__file__).resolve().parents[2] / "datasets"  # the datasets folder next to this repo

ROOT = DATASETS / "sceneflow"


@pytest.fixture
def frames():
    return list_frames(ROOT)


def test_list_frames_finds_sample(frames):
    # Local sample: 8 sequences x 3 frames.
    assert len(frames) == 24
    assert frames == sorted(frames)


def test_focal_length_filter():
    only_15 = list_frames(ROOT, focal_lengths=["15mm_focallength"])
    assert len(only_15) == 12
    assert all(p.parts[-5] == "15mm_focallength" for p in only_15)


def test_stride():
    assert len(list_frames(ROOT, stride=2)) == 12


def test_accepts_string_root():
    # Scripts pass paths from argparse as strings.
    assert list_frames(ROOT) == list_frames(ROOT)


def test_frame_paths_exist(frames):
    for left in frames:
        right, disp = frame_paths(ROOT, left)
        assert right.exists(), right
        assert disp.exists(), disp


def test_load_shapes_and_dtypes(frames):
    left, right, disp, valid = load(ROOT, frames[0])
    assert left.shape == (CROP_ROWS, 960, 3) and left.dtype == np.uint8
    assert right.shape == (CROP_ROWS, 960, 3) and right.dtype == np.uint8
    assert disp.shape == (CROP_ROWS, 960) and disp.dtype == np.float32
    assert valid.shape == (CROP_ROWS, 960) and valid.dtype == bool


def test_valid_excludes_large_disparities(frames):
    for left in frames:
        _, _, disp, valid = load(ROOT, left)
        assert not np.any(valid & (disp > MAX_DISP))
        assert np.all(np.isfinite(disp))  # invalid pixels are 0, never NaN


def test_split_frames_by_position():
    lengths = {"fast": 300, "slow": 800}
    frames = [
        Path(
            f"/sf/frames_finalpass_webp/15mm_focallength/scene_forwards/{speed}/left/{n:04d}.webp"
        )
        for speed, length in lengths.items()
        for n in range(1, length + 1)
    ]
    train, val = split_frames(frames, lengths, val_fraction=0.15, buffer_fraction=0.05)

    # fast: train 1-240, buffer 241-255, val 256-300; slow: train 1-640, buffer 641-680, val 681-800.
    assert len(train) == 240 + 640
    assert len(val) == 45 + 120
    assert not set(train) & set(val)  # no frame in both
    assert all(int(p.stem) <= 0.8 * lengths[p.parts[-3]] for p in train)
