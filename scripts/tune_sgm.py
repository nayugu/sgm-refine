"""Light SGM tuning on the KITTI training split.

Runs raw SGM with each combination of block size and disparity range on the
TRAINING scenes only, scores it with the same protocol as evaluate.py (fill
holes, evaluate on all ground-truth pixels, sum counts), and prints a table.

Usage (from the repo root):
    python -m scripts.tune_sgm --root /path/to/kitti/data_scene_flow/training
"""

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from dataloaders.kitti import load
from eval.interpolate import vectorized_interpolate_background
from eval.metrics import bad_n, d1, epe
from stereo.sgm import make_raw_sgm, padded_stereo

# The settings to try.
BLOCK_SIZE_GRID = [3, 5, 7]
NUM_DISPARITIES_GRID = [128, 192]


def score_config(root, scene_ids, block_size, num_disparities):
    """Run SGM with one configuration and score it on the given scenes."""
    stereo = make_raw_sgm(block_size, num_disparities)

    num_bad = num_outliers = num_gt = num_pred_valid = 0
    err_sum = 0.0
    sgm_time = 0.0

    for scene_idx in scene_ids:
        left, right, d_gt, gt_valid = load(root, scene_idx)

        start = time.perf_counter()
        d_pred, pred_valid = padded_stereo(stereo, left, right)
        sgm_time += time.perf_counter() - start

        # Same protocol as evaluate.py: fill holes, score all ground-truth pixels.
        d_filled, _ = vectorized_interpolate_background(
            torch.from_numpy(d_pred), torch.from_numpy(pred_valid)
        )
        gt = torch.from_numpy(d_gt).unsqueeze(0)
        pred = d_filled.unsqueeze(0)
        mask = torch.from_numpy(gt_valid).unsqueeze(0)

        bad, valid = bad_n(gt, pred, mask)
        outliers, _ = d1(gt, pred, mask)
        err, _ = epe(gt, pred, mask)

        num_bad += bad.item()
        num_outliers += outliers.item()
        err_sum += err.item()
        num_gt += valid.item()
        num_pred_valid += int((gt_valid & pred_valid).sum())

    return {
        "block_size": block_size,
        "num_disparities": num_disparities,
        "d1": num_outliers / num_gt,
        "bad3": num_bad / num_gt,
        "epe": err_sum / num_gt,
        "density": num_pred_valid / num_gt,
        "time_per_image": sgm_time / len(scene_ids),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Tune SGM on the KITTI training split."
    )
    parser.add_argument("--root", required=True, help="KITTI training folder.")
    parser.add_argument(
        "--out",
        default="results/sgm_tuning_train.csv",
        help="Where to save the table.",
    )
    args = parser.parse_args()

    with open("configs/kitti_split.json") as f:
        train_ids = json.load(f)["train"]

    rows = []
    for block_size in BLOCK_SIZE_GRID:
        for num_disparities in NUM_DISPARITIES_GRID:
            print(f"block_size={block_size}, num_disparities={num_disparities} ...")
            row = score_config(args.root, train_ids, block_size, num_disparities)
            print(
                f"  D1 {row['d1']:.1%}, EPE {row['epe']:.3f} px, "
                f"{row['time_per_image']:.2f} s/image"
            )
            rows.append(row)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Lowest D1 wins; differences under 0.1 pts count as ties, broken by speed.
    best = min(rows, key=lambda r: (round(r["d1"], 3), r["time_per_image"]))
    print(
        f"\nBest on train by D1: block_size={best['block_size']}, "
        f"num_disparities={best['num_disparities']} (D1 {best['d1']:.1%})"
    )
    print(f"Table saved to {args.out}")


if __name__ == "__main__":
    main()
