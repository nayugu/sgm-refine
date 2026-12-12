"""Evaluate uncertainty: sparsification curves, AUC, and AUSE on KITTI val.

Ranks the same predictions by different uncertainty scores, and measures how
fast the error of the remaining pixels falls as the most uncertain are removed:
    - the network's refined disparity, ranked by its b, by SGM's left-right
    score, and at random, against its oracle
    - raw SGM (holes filled, as in evaluate.py), ranked by its left-right score
    and at random, against its oracle
Also reports b on occluded vs. non-occluded pixels, and calibration (mean
error per bin of b).

Usage (from the repo root):
    python -m scripts.eval_uncertainty --root $KITTI --sgm-dir $DATA/kitti_sgm_raw \
        --pred $DATA/pred/sceneflow_kitti_c32_bw_crop320 \
        --out results/uncertainty/sceneflow_kitti_c32_bw_crop320
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from dataloaders.kitti import load, load_occlusion_mask, read_disparity
from eval.interpolate import vectorized_interpolate_background
from eval.uncertainty import auc, ause, lr_score, oracle, sparsification_curve
from stereo.sgm import make_raw_sgm, right_disparity

METRICS = ["epe", "d1"]
NUM_CALIBRATION_BINS = 20


def fill_holes(disp, mask):
    """Fill SGM's holes with KITTI's background interpolation, as in evaluate.py."""
    filled, _ = vectorized_interpolate_background(
        torch.from_numpy(disp), torch.from_numpy(mask)
    )
    return filled.numpy()


def gather_pixels(args, scene_ids):
    """Collect every valid ground-truth pixel of the scenes into flat arrays."""
    stereo = make_raw_sgm()
    cols = {k: [] for k in ["gt", "refined", "b", "lr", "sgm", "occluded"]}

    for scene_idx in scene_ids:
        name = f"{scene_idx:06d}_10"
        left, right, gt, gt_valid = load(args.root, scene_idx)

        sgm_left, sgm_left_mask = read_disparity(Path(args.sgm_dir) / f"{name}.png")
        sgm_right, sgm_right_mask = right_disparity(stereo, left, right)
        lr = lr_score(sgm_left, sgm_left_mask, sgm_right, sgm_right_mask)

        refined, _ = read_disparity(Path(args.pred) / f"{name}.png")
        b = np.load(Path(args.pred) / f"{name}_b.npy")
        occluded = load_occlusion_mask(args.root, scene_idx)

        m = gt_valid
        cols["gt"].append(gt[m])
        cols["refined"].append(refined[m])
        cols["b"].append(b[m])
        cols["lr"].append(lr[m])
        cols["sgm"].append(fill_holes(sgm_left, sgm_left_mask)[m])
        cols["occluded"].append(occluded[m])
        print(f"Scene {scene_idx:03d}: {m.sum()} pixels")

    return {k: np.concatenate(v) for k, v in cols.items()}


def evaluate_rankings(pred, gt, rankings, fractions):
    """Curves, AUC, and AUSE for each ranking of the same predictions."""
    results, curves = {}, {}
    for metric in METRICS:
        best = oracle(pred, gt, fractions, metric)
        curves[(metric, "oracle")] = best
        results.setdefault("oracle", {})[metric] = {
            "auc": auc(best, fractions),
            "ause": 0.0,
        }
        for name, scores in rankings.items():
            curve = sparsification_curve(scores, pred, gt, fractions, metric)
            curves[(metric, name)] = curve
            results.setdefault(name, {})[metric] = {
                "auc": auc(curve, fractions),
                "ause": ause(curve, best, fractions),
            }
    return results, curves


def calibration(b, err, num_bins=NUM_CALIBRATION_BINS):
    """Mean predicted b vs. mean actual |error|, in equal-count bins of b."""
    edges = np.quantile(b, np.linspace(0, 1, num_bins + 1))
    bins = np.clip(np.searchsorted(edges, b, side="right") - 1, 0, num_bins - 1)
    return [
        {
            "mean_b": float(b[bins == i].mean()),
            "mean_abs_error": float(err[bins == i].mean()),
            "count": int((bins == i).sum()),
        }
        for i in range(num_bins)
    ]


def main():
    parser = argparse.ArgumentParser(description="Evaluate uncertainty on KITTI.")
    parser.add_argument("--root", required=True, help="KITTI training folder.")
    parser.add_argument("--sgm-dir", required=True, help="Precomputed raw SGM folder.")
    parser.add_argument(
        "--pred", required=True, help="predict.py output folder (PNGs + b)."
    )
    parser.add_argument("--out", required=True, help="Output folder for results.")
    parser.add_argument(
        "--split",
        choices=["train", "val", "all"],
        default="val",
        help="Scenes (default: val).",
    )
    parser.add_argument(
        "--num-fractions",
        type=int,
        default=50,
        help="Removal fractions in [0, 0.98] (default: 50).",
    )
    args = parser.parse_args()

    with open("configs/kitti_split.json") as f:
        split = json.load(f)
    scene_ids = (
        split["train"] + split["val"] if args.split == "all" else split[args.split]
    )

    px = gather_pixels(args, scene_ids)
    fractions = np.linspace(0, 0.98, args.num_fractions)
    rng = np.random.default_rng(0)
    print(f"Pooled {len(px['gt']):,} valid pixels from {len(scene_ids)} scenes")

    refined_results, refined_curves = evaluate_rankings(
        px["refined"],
        px["gt"],
        {"b": px["b"], "lr": px["lr"], "random": rng.random(len(px["gt"]))},
        fractions,
    )
    sgm_results, sgm_curves = evaluate_rankings(
        px["sgm"],
        px["gt"],
        {"lr": px["lr"], "random": rng.random(len(px["gt"]))},
        fractions,
    )

    err = np.abs(px["refined"] - px["gt"])
    occ = px["occluded"]
    summary = {
        "pixels": len(px["gt"]),
        "fractions": [float(fractions[0]), float(fractions[-1]), len(fractions)],
        "refined": refined_results,
        "sgm": sgm_results,
        "occlusion": {
            "mean_b_occluded": float(px["b"][occ].mean()),
            "mean_b_visible": float(px["b"][~occ].mean()),
            "mean_error_occluded": float(err[occ].mean()),
            "mean_error_visible": float(err[~occ].mean()),
        },
        "calibration": calibration(px["b"], err),
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # All curves in one CSV, for your own figures.
    with open(out / "curves.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["prediction", "metric", "ranking", *[f"{x:.4f}" for x in fractions]]
        )
        for pred_name, curves in [("refined", refined_curves), ("sgm", sgm_curves)]:
            for (metric, ranking), curve in curves.items():
                writer.writerow([pred_name, metric, ranking, *curve.tolist()])

    # A quick-look plot (note that figures can be made from curves.csv).
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, METRICS):
        for ranking in ["oracle", "b", "lr", "random"]:
            ax.plot(fractions, refined_curves[(metric, ranking)], label=ranking)
        ax.set_xlabel("Fraction of pixels removed")
        ax.set_ylabel(metric.upper())
        ax.set_title(f"Refined disparity: {metric.upper()}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "sparsification.png", dpi=150)

    for pred_name, results in [("refined", refined_results), ("sgm", sgm_results)]:
        for ranking, metrics in results.items():
            print(
                f"{pred_name:8s} {ranking:7s} "
                + "  ".join(
                    f"{m}: AUC {v['auc']:.4f} AUSE {v['ause']:.4f}"
                    for m, v in metrics.items()
                )
            )
    o = summary["occlusion"]
    print(
        f"Mean b: occluded {o['mean_b_occluded']:.2f} px, visible {o['mean_b_visible']:.2f} px"
    )
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
