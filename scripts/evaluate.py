"""Evaluate saved disparity predictions on KITTI 2015.

Predictions must be in KITTI's format (uint16 PNG, disparity * 256,
0 = invalid), named {scene:06d}_10.png. Holes are filled with KITTI's
background interpolation, and every method is scored on all pixels with
ground truth.

Usage (from the repo root):
    python -m scripts.evaluate \
        --root /path/to/kitti/data_scene_flow/training \
        --pred /path/to/datasets/kitti_sgm \
        --split val
"""

import argparse
import csv
import json
from pathlib import Path

import torch

from dataloaders.kitti import load, read_disparity
from eval.interpolate import vectorized_interpolate_background
from eval.metrics import bad_n, d1, epe


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate disparity predictions on KITTI."
    )
    parser.add_argument("--root", required=True, help="KITTI training folder.")
    parser.add_argument(
        "--pred", required=True, help="Folder of predicted disparity PNGs."
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "all"],
        default="val",
        help="Which scenes to evaluate (from configs/kitti_split.json).",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Where to save per-scene results (default: <pred>/results_<split>.csv).",
    )
    args = parser.parse_args()

    if args.split == "all":
        scene_ids = list(range(200))
    else:
        with open("configs/kitti_split.json") as f:
            scene_ids = json.load(f)[args.split]

    pred_dir = Path(args.pred)
    csv_path = Path(args.csv) if args.csv else pred_dir / f"results_{args.split}.csv"

    totals = {"bad": 0, "outliers": 0, "err_sum": 0.0, "num_gt": 0, "num_pred_valid": 0}
    rows = []

    for scene_idx in scene_ids:
        _, _, d_gt, gt_valid = load(args.root, scene_idx)
        d_pred, pred_valid = read_disparity(pred_dir / f"{scene_idx:06d}_10.png")

        # Fill the prediction's holes, as KITTI does before scoring.
        d_filled, _ = vectorized_interpolate_background(
            torch.from_numpy(d_pred), torch.from_numpy(pred_valid)
        )

        # Batch of one; evaluate on every pixel with ground truth.
        gt = torch.from_numpy(d_gt).unsqueeze(0)
        pred = d_filled.unsqueeze(0)
        mask = torch.from_numpy(gt_valid).unsqueeze(0)

        num_bad, num_valid = bad_n(gt, pred, mask)
        num_outliers, _ = d1(gt, pred, mask)
        err_sum, _ = epe(gt, pred, mask)

        n = num_valid.item()
        n_pred = int((gt_valid & pred_valid).sum())
        totals["bad"] += num_bad.item()
        totals["outliers"] += num_outliers.item()
        totals["err_sum"] += err_sum.item()
        totals["num_gt"] += n
        totals["num_pred_valid"] += n_pred

        rows.append(
            {
                "scene": scene_idx,
                "d1": num_outliers.item() / n,
                "bad3": num_bad.item() / n,
                "epe": err_sum.item() / n,
                "density": n_pred / n,
            }
        )

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    n = totals["num_gt"]
    print(f"Scenes:  {len(scene_ids)} ({args.split})")
    print(f"bad-3:   {totals['bad'] / n:.1%}")
    print(f"D1:      {totals['outliers'] / n:.1%}")
    print(f"EPE:     {totals['err_sum'] / n:.3f} px")
    print(f"Density: {totals['num_pred_valid'] / n:.1%} (before filling)")
    print(f"Per-scene results: {csv_path}")

    summary = {
        "split": args.split,
        "scenes": len(scene_ids),
        "bad3": totals["bad"] / n,
        "d1": totals["outliers"] / n,
        "epe": totals["err_sum"] / n,
        "density": totals["num_pred_valid"] / n,
    }
    with open(pred_dir / f"summary_{args.split}.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
