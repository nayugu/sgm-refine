"""Render SGM's validity mask as holes over the image, with the same crop as make_thumbnails.py.

Usage (from the repo root):
    DATA=../datasets python paper/figures/pipeline/make_mask_overlay.py

Pixels where SGM produced a disparity (m_sgm = 1) show the left image in
grayscale; holes (m_sgm = 0) are painted solid red, the SGM color of the paper's
palette. Grayscale keeps red objects in the scene from looking like holes.
Writes mask_overlay.png next to this script.
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

from dataloaders.kitti import load, read_disparity  # noqa: E402

DATA = Path(os.environ["DATA"])
KITTI = DATA / "kitti" / "data_scene_flow" / "training"
SGM_RAW = DATA / "kitti_sgm_raw"

# Same scene and crop as make_thumbnails.py.
SCENE = int(os.environ.get("SCENE", 170))
COLS = slice(int(os.environ.get("X0", 250)), int(os.environ.get("X1", 1000)))

HOLE_COLOR = np.array([0xC8, 0x55, 0x3D], np.uint8)  # PALETTE["sgm"]
BRIGHTNESS = 0.8  # Slightly dimmed, so the red stands out


def main():
    left, _, _, _ = load(KITTI, SCENE)
    _, sgm_valid = read_disparity(SGM_RAW / f"{SCENE:06d}_10.png")

    gray = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
    rgb = (BRIGHTNESS * gray).astype(np.uint8)[..., None].repeat(3, axis=2)
    rgb[~sgm_valid] = HOLE_COLOR

    rgb = np.ascontiguousarray(rgb[:, COLS])
    cv2.imwrite(str(HERE / "mask_overlay.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    print(
        f"scene {SCENE}: {1 - sgm_valid[:, COLS].mean():.1%} holes in the crop, "
        f"wrote {HERE / 'mask_overlay.png'} {rgb.shape[1]}x{rgb.shape[0]}"
    )


if __name__ == "__main__":
    main()
