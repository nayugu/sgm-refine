"""Load Scene Flow (Driving) frames: images and ground-truth disparity."""

from pathlib import Path

import numpy as np
from PIL import Image

CROP_ROWS = 384  # Keep the top rows; the near road below exceeds SGM's range
MAX_DISP = 128.0  # SGM's disparity range; larger ground truth is masked out


def read_pfm_disparity(path):
    """Read a Scene Flow ground-truth disparity map (.pfm).

    Args:
        path: Path to the .pfm file.

    Returns:
        (disp, valid): (H, W) float32 NumPy array, disparity in pixels, with \
        invalid (non-finite) pixels set to 0; and (H, W) bool NumPy array, \
        True where the disparity is valid.\
    """
    disp = np.array(Image.open(path), dtype=np.float32)
    valid = np.isfinite(disp)
    disp = np.where(valid, disp, 0.0).astype(np.float32)
    return disp, valid


def frame_paths(root: Path, left_path: Path):
    """Paths of a frame's right image and ground-truth disparity, given its left image."""
    root = Path(root)
    left_path = Path(left_path)

    rel = left_path.relative_to(root / "frames_finalpass_webp")
    right_path = root / "frames_finalpass_webp" / rel.parent.parent / "right" / rel.name
    disp_path = (root / "disparity" / rel).with_suffix(".pfm")

    return right_path, disp_path


def load(root: Path, left_path: Path, crop=CROP_ROWS, max_disp=MAX_DISP):
    """Load one Scene Flow frame, cropped to the top `crop` rows.

    Args:
        root: Scene Flow root folder (containing frames_finalpass_webp/ and disparity/).
        left_path: Path to the frame's left image.
        crop: Number of rows to keep from the top.
        max_disp: Ground truth above this disparity is marked invalid.

    Returns:
        (left, right, disp, valid): left and right are (crop, W, 3) uint8 NumPy \
        arrays. disp is (crop, W) float32 ground-truth disparity in pixels, \
        and valid is (crop, W) bool, True where the ground truth is finite \
        and at most max_disp. \
    """
    root = Path(root)
    left_path = Path(left_path)
    right_path, disp_path = frame_paths(root, left_path)

    left = np.array(Image.open(left_path).convert("RGB"))
    right = np.array(Image.open(right_path).convert("RGB"))
    disp, valid = read_pfm_disparity(disp_path)
    valid &= disp <= max_disp

    return left[:crop], right[:crop], disp[:crop], valid[:crop]


def list_frames(root: Path, focal_lengths=None, stride=1):
    """List the left images of all Scene Flow frames, in a fixed order.

    Args:
        root: Scene Flow root folder.
        focal_lengths: Optional list of focal-length folder names to keep, \
            e.g. ["15mm_focallength"]. None keeps all.
        stride: Keep every `stride`-th frame (1 keeps all).

    Returns:
        Sorted list of left-image paths.
    """
    root = Path(root)
    frames = sorted(root.glob("frames_finalpass_webp/*/*/*/left/*.webp"))
    if focal_lengths is not None:
        frames = [p for p in frames if p.parts[-5] in focal_lengths]
    return frames[::stride]


def split_frames(frames, sequence_lengths, val_fraction, buffer_fraction):
    """Split frames into (train, val) by position along the drive.

    All Scene Flow Driving sequences render the same continuous drive, so a
    frame's position in its sequence (frame number / sequence length) says
    where along the drive it is. Validation holds out the last `val_fraction`
    of every sequence, and the `buffer_fraction` just before it is dropped, so
    near-duplicate frames at the cutoff can't end up in both sets.

    Args:
        frames: Left-image paths, e.g. from list_frames.
        sequence_lengths: Frames per sequence, by speed folder, e.g.
            {"fast": 300, "slow": 800}.
        val_fraction: Fraction at the end of each sequence held out for
            validation, e.g. 0.15.
        buffer_fraction: Fraction just before the validation part that is
            dropped from both sets, e.g. 0.05.

    Returns:
        (train, val): lists of left-image paths, in the order given.
    """
    val_start = 1 - val_fraction
    buffer_start = val_start - buffer_fraction

    train, val = [], []
    for p in frames:
        p = Path(p)
        length = sequence_lengths[p.parts[-3]]  # speed folder: "fast" or "slow"
        position = (int(p.stem) - 1) / length  # 0 for the first frame
        if position >= val_start:
            val.append(p)
        elif position < buffer_start:
            train.append(p)
        # Otherwise the frame is in the buffer, and dropped.
    return train, val
