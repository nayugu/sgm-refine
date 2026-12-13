"""Render the image thumbnails used by the pipeline diagram (pipeline.tex).

Usage (from the repo root):
    DATA=../datasets python paper/figures/pipeline/make_thumbnails.py

Writes PNGs next to this script. Colormaps match notebooks/figures.ipynb:
inferno on a log scale (0.1 to 10 px) for b, and magma for disparity, where
SGM's invalid pixels are 0 and so show as black, exactly as the network sees them.
"""

import os
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

from dataloaders.kitti import load, read_disparity  # noqa: E402

DATA = Path(os.environ["DATA"])
KITTI = DATA / "kitti" / "data_scene_flow" / "training"
SGM_RAW = DATA / "kitti_sgm_raw"
PRED = DATA / "pred" / "sceneflow_kitti_c32_bw_crop320"  # main run

SCENE = int(os.environ.get("SCENE", 170))  # validation scene, also in errors_grid
COLS = slice(int(os.environ.get("X0", 250)), int(os.environ.get("X1", 1000)))
DISP_MAX = 80.0  # shared disparity color scale, px


def save_rgb(path, rgb):
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def colorize(values, cmap, norm):
    rgba = plt.get_cmap(cmap)(norm(values))
    return (255 * rgba[..., :3]).astype(np.uint8)


def main():
    name = f"{SCENE:06d}_10"
    left, right, gt, gt_valid = load(KITTI, SCENE)
    sgm, sgm_valid = read_disparity(SGM_RAW / f"{name}.png")
    refined, _ = read_disparity(PRED / f"{name}.png")
    b = np.load(PRED / f"{name}_b.npy")

    disp_norm = plt.Normalize(0, DISP_MAX)
    crop = lambda a: np.ascontiguousarray(a[:, COLS])  # noqa: E731

    save_rgb(HERE / "left.png", crop(left))
    save_rgb(HERE / "right.png", crop(right))
    save_rgb(HERE / "sgm.png", colorize(crop(np.where(sgm_valid, sgm, 0)), "magma", disp_norm))
    mask = crop(sgm_valid).astype(np.uint8) * 255
    save_rgb(HERE / "mask.png", np.repeat(mask[..., None], 3, axis=2))
    save_rgb(HERE / "refined.png", colorize(crop(refined), "magma", disp_norm))
    save_rgb(HERE / "b.png", colorize(crop(np.clip(b, 0.1, 10)), "inferno", LogNorm(0.1, 10)))

    # Sparse ground truth, dilated so the laser points are visible at thumbnail size.
    kernel = np.ones((3, 3), np.uint8)
    gt_d = cv2.dilate(np.where(gt_valid, gt, 0).astype(np.float32), kernel)
    gt_m = cv2.dilate(gt_valid.astype(np.uint8), kernel) > 0
    gt_rgb = colorize(crop(gt_d), "magma", disp_norm)
    gt_rgb[~crop(gt_m)] = 255
    save_rgb(HERE / "gt.png", gt_rgb)

    # Colorbar strips for the legend.
    ramp = np.linspace(0, 1, 256)[None].repeat(8, 0)
    save_rgb(HERE / "cbar_disp.png", colorize(ramp, "magma", plt.Normalize(0, 1)))
    save_rgb(HERE / "cbar_b.png", colorize(ramp, "inferno", plt.Normalize(0, 1)))

    print(f"scene {SCENE}: SGM density {sgm_valid.mean():.1%}, wrote PNGs to {HERE}")


if __name__ == "__main__":
    main()
