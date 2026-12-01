"""Precompute SGM disparities for KITTI 2015 training scenes.

Saves one disparity map per scene in KITTI's own format (16-bit PNG,
disparity * 256, 0 = invalid), plus the SGM settings and per-scene timing.

Usage (from the repo root):
    python -m scripts.run_sgm \
        --root /path/to/kitti/data_scene_flow/training \
        --out /path/to/datasets/kitti_sgm
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from dataloaders.kitti import load
from stereo.sgm import make_raw_sgm, padded_stereo


def save_kitti_disparity(path, disp, mask):
    """Save a disparity map in KITTI's format.

    Args:
        path: Output .png path.
        disp: (H, W) float32 NumPy array, disparity in pixels.
        mask: (H, W) bool NumPy array, True where disp is valid.
    """
    # KITTI stores disparity * 256 as uint16, so the maximum is about 255.99.
    encoded = np.round(np.clip(disp, 0, 255.99) * 256.0).astype(np.uint16)
    encoded[~mask] = 0
    cv2.imwrite(str(path), encoded)


def sgm_settings(stereo):
    """Record the matcher's settings, so every output folder says how it was made."""
    return {
        "opencv_version": cv2.__version__,
        "minDisparity": stereo.getMinDisparity(),
        "numDisparities": stereo.getNumDisparities(),
        "blockSize": stereo.getBlockSize(),
        "P1": stereo.getP1(),
        "P2": stereo.getP2(),
        "disp12MaxDiff": stereo.getDisp12MaxDiff(),
        "uniquenessRatio": stereo.getUniquenessRatio(),
        "speckleWindowSize": stereo.getSpeckleWindowSize(),
        "speckleRange": stereo.getSpeckleRange(),
        "mode": stereo.getMode(),
        "padding": "left by numDisparities, then cropped",
    }


def main():
    parser = argparse.ArgumentParser(
        description="Precompute SGM disparities for KITTI."
    )
    parser.add_argument("--root", required=True, help="KITTI training folder.")
    parser.add_argument(
        "--out", required=True, help="Output folder for disparity PNGs."
    )
    parser.add_argument(
        "--scenes",
        type=int,
        nargs="*",
        default=None,
        help="Scene IDs to process (default: all 200).",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    stereo = make_raw_sgm()
    scene_ids = args.scenes if args.scenes else list(range(200))

    with open(out_dir / "settings.json", "w") as f:
        json.dump(sgm_settings(stereo), f, indent=2)

    times = {}
    for scene_idx in scene_ids:
        left, right, _, _ = load(args.root, scene_idx)

        start = time.perf_counter()
        disp, mask = padded_stereo(stereo, left, right)
        times[scene_idx] = time.perf_counter() - start

        save_kitti_disparity(out_dir / f"{scene_idx:06d}_10.png", disp, mask)
        print(f"Scene {scene_idx:03d}: {times[scene_idx]:.2f} s")

    with open(out_dir / "timing.json", "w") as f:
        json.dump(times, f, indent=2)

    print(f"Done. Mean SGM time: {np.mean(list(times.values())):.3f} s per image")


if __name__ == "__main__":
    main()
