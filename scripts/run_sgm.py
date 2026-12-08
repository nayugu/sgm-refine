"""Precompute SGM disparities for KITTI 2015 or Scene Flow (Driving).

Saves one disparity map per frame in KITTI's format (16-bit PNG,
disparity * 256, 0 = invalid), plus the SGM settings and per-frame timing.

For KITTI, files are named by scene ({scene:06d}_10.png). For Scene Flow,
each file keeps its frame's path relative to frames_finalpass_webp/, with
.png instead of .webp, e.g. 15mm_focallength/scene_forwards/fast/left/0001.png.
Scene Flow frames are cropped to their top rows first (see dataloaders/sceneflow.py).

Usage (from the repo root):
    python -m scripts.run_sgm --dataset kitti \
        --root /path/to/kitti/data_scene_flow/training \
        --out /path/to/datasets/kitti_sgm_raw

    python -m scripts.run_sgm --dataset sceneflow \
        --root /path/to/datasets/sceneflow \
        --out /path/to/datasets/sceneflow_sgm_raw
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from dataloaders.kitti import load as load_kitti
from dataloaders.kitti import save_kitti_disparity
from dataloaders.sceneflow import list_frames
from dataloaders.sceneflow import load as load_sceneflow
from stereo.sgm import make_postprocessed_sgm, make_raw_sgm, padded_stereo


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


def run_kitti(stereo, root, out_dir, scene_ids):
    """Run SGM on KITTI scenes; return per-scene times, keyed by scene ID."""
    times = {}
    for scene_idx in scene_ids:
        left, right, _, _ = load_kitti(root, scene_idx)

        start = time.perf_counter()
        disp, mask = padded_stereo(stereo, left, right)
        times[scene_idx] = time.perf_counter() - start

        save_kitti_disparity(out_dir / f"{scene_idx:06d}_10.png", disp, mask)
        print(f"Scene {scene_idx:03d}: {times[scene_idx]:.2f} s")
    return times


def run_sceneflow(stereo, root, out_dir):
    """Run SGM on all Scene Flow frames; return per-frame times, keyed by path."""
    frames_dir = Path(root) / "frames_finalpass_webp"
    times = {}
    for left_path in list_frames(root):
        # e.g. 15mm_focallength/scene_forwards/fast/left/0001.webp
        rel = left_path.relative_to(frames_dir)
        left, right, _, _ = load_sceneflow(root, left_path)

        start = time.perf_counter()
        disp, mask = padded_stereo(stereo, left, right)
        times[str(rel)] = time.perf_counter() - start

        # Same relative path, as a 16-bit PNG. Each sequence has its own
        # subfolder, which must exist before writing.
        out_path = out_dir / rel.with_suffix(".png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_kitti_disparity(out_path, disp, mask)
        print(f"{rel}: {times[str(rel)]:.2f} s")
    return times


def main():
    parser = argparse.ArgumentParser(description="Precompute SGM disparities.")
    parser.add_argument(
        "--dataset",
        choices=["kitti", "sceneflow"],
        default="kitti",
        help="Which dataset to use (default: kitti).",
    )
    parser.add_argument(
        "--method",
        choices=["raw", "postproc"],
        default="raw",
        help="Which SGM variant to run (default: raw).",
    )
    parser.add_argument("--root", required=True, help="Dataset folder.")
    parser.add_argument(
        "--out", required=True, help="Output folder for disparity PNGs."
    )
    parser.add_argument(
        "--scenes",
        type=int,
        nargs="*",
        default=None,
        help="KITTI only: scene IDs to process (default: all 200).",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.method == "raw":
        stereo = make_raw_sgm()
    else:  # args.method == "postproc"
        stereo = make_postprocessed_sgm()

    with open(out_dir / "settings.json", "w") as f:
        json.dump(sgm_settings(stereo), f, indent=2)

    if args.dataset == "kitti":
        scene_ids = args.scenes if args.scenes else list(range(200))
        times = run_kitti(stereo, args.root, out_dir, scene_ids)
    else:  # args.dataset == "sceneflow"
        times = run_sceneflow(stereo, args.root, out_dir)

    with open(out_dir / "timing.json", "w") as f:
        json.dump(times, f, indent=2)

    print(f"Done. Mean SGM time: {np.mean(list(times.values())):.3f} s per image")


if __name__ == "__main__":
    main()
