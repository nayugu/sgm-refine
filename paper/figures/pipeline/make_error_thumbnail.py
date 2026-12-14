"""Render raw SGM's error map with the same crop as make_thumbnails.py.

Usage (from the repo root):
    DATA=../datasets python paper/figures/pipeline/make_error_thumbnail.py

Matches the "Raw SGM" row of errors_grid.pdf (notebooks/figures.ipynb): holes
filled as in evaluate.py, error relative to the D1 threshold in KITTI's devkit
colors (> 1 is an outlier), shown at ground-truth pixels (dilated by 1 px for
visibility). Elsewhere it shows the left image in dimmed grayscale (errors_grid
uses black there). Writes sgm_error.png next to this script.
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

from dataloaders.kitti import load, read_disparity  # noqa: E402
from eval.interpolate import vectorized_interpolate_background  # noqa: E402
from eval.metrics import ABS_THRESH, REL_THRESH  # noqa: E402

DATA = Path(os.environ["DATA"])
KITTI = DATA / "kitti" / "data_scene_flow" / "training"
SGM_RAW = DATA / "kitti_sgm_raw"

# Same scene and crop as make_thumbnails.py.
SCENE = int(os.environ.get("SCENE", 170))
COLS = slice(int(os.environ.get("X0", 250)), int(os.environ.get("X1", 1000)))

# KITTI devkit error colors, as in notebooks/figures.ipynb.
KITTI_BOUNDS = [0, 0.0625, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, np.inf]
KITTI_COLORS = np.array(
    [
        [49, 54, 149],
        [69, 117, 180],
        [116, 173, 209],
        [171, 217, 233],
        [224, 243, 248],
        [254, 224, 144],
        [253, 174, 97],
        [244, 109, 67],
        [215, 48, 39],
        [165, 0, 38],
    ],
    dtype=np.uint8,
)


def main():
    left, _, gt, gt_valid = load(KITTI, SCENE)
    sgm, sgm_valid = read_disparity(SGM_RAW / f"{SCENE:06d}_10.png")
    filled, _ = vectorized_interpolate_background(
        torch.from_numpy(sgm), torch.from_numpy(sgm_valid)
    )
    filled = filled.numpy()

    # Error relative to the D1 threshold, at ground-truth pixels, dilated by 1 px.
    thresh = np.maximum(ABS_THRESH, REL_THRESH * gt)
    rel = np.where(gt_valid, np.abs(filled - gt) / thresh, 0).astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    rel = cv2.dilate(rel, kernel)
    shown = cv2.dilate(gt_valid.astype(np.uint8), kernel) > 0

    # Bin into the devkit's color classes. Where there's no ground truth (e.g. the
    # top of the image, above the laser scanner's reach), show the left image in
    # dimmed grayscale instead, so the whole scene stays visible.
    bins = np.clip(np.digitize(rel, KITTI_BOUNDS[1:-1]), 0, len(KITTI_COLORS) - 1)
    rgb = KITTI_COLORS[bins]
    gray = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
    background = (0.55 * gray).astype(np.uint8)[..., None].repeat(3, axis=2)
    rgb[~shown] = background[~shown]
    rgb = np.ascontiguousarray(rgb[:, COLS])
    cv2.imwrite(str(HERE / "sgm_error.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    outlier = (np.abs(filled - gt) > thresh) & gt_valid
    print(
        f"scene {SCENE}: raw SGM D1 {outlier.sum() / gt_valid.sum():.1%} (whole image), "
        f"wrote {HERE / 'sgm_error.png'} {rgb.shape[1]}x{rgb.shape[0]}"
    )


if __name__ == "__main__":
    main()
