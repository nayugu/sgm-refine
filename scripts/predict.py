"""Run a trained RefineNet on KITTI and save its outputs.

Saves, per scene: the refined disparity as a KITTI-format PNG (so
evaluate.py scores it unchanged), and the uncertainty b as a .npy file.
Also saves the per-scene network runtime and the checkpoint used.

Usage (from the repo root):
    python -m scripts.predict --checkpoint runs/sceneflow_kitti_c32_bw_crop320/last.pt \
        --root $KITTI --sgm-dir $DATA/kitti_sgm_raw \
        --out $DATA/pred/sceneflow_kitti_c32_bw_crop320 --split val
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from dataloaders.kitti import save_kitti_disparity
from dataloaders.kitti_refine import KittiRefineDataset
from models.refine_net import RefineNet
from scripts.train import pick_device

LOG_B_MIN, LOG_B_MAX = -5.0, 5.0  # Same clamp as the loss
WARMUP_SCENES = 2  # Excluded from timing (one-time GPU startup costs)


def main():
    parser = argparse.ArgumentParser(description="Predict with a trained RefineNet.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint (last.pt).")
    parser.add_argument("--root", required=True, help="KITTI training folder.")
    parser.add_argument("--sgm-dir", required=True, help="Precomputed SGM folder.")
    parser.add_argument("--out", required=True, help="Output folder.")
    parser.add_argument(
        "--split",
        choices=["train", "val", "all"],
        default="val",
        help="Scenes to predict (default: val).",
    )
    args = parser.parse_args()

    device = pick_device()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = RefineNet(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with open("configs/kitti_split.json") as f:
        split = json.load(f)
    scene_ids = (
        split["train"] + split["val"] if args.split == "all" else split[args.split]
    )
    dataset = KittiRefineDataset(args.root, args.sgm_dir, scene_ids, crop_size=None)

    times = {}
    with torch.no_grad():
        for i in range(len(dataset)):
            x, _, _, scene_idx = dataset[i]
            x = x.unsqueeze(0).to(device)  # (1, 5, H, W)

            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            refined, log_b = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()  # wait for the GPU before stopping the timer
            elapsed = time.perf_counter() - start
            if i >= WARMUP_SCENES:
                times[int(scene_idx)] = elapsed

            disp = refined[0, 0].cpu().numpy()
            b = torch.exp(log_b.clamp(LOG_B_MIN, LOG_B_MAX))[0, 0].cpu().numpy()

            # Dense prediction: every pixel is valid.
            save_kitti_disparity(
                out_dir / f"{scene_idx:06d}_10.png",
                disp,
                np.ones_like(disp, dtype=bool),
            )
            np.save(out_dir / f"{scene_idx:06d}_10_b.npy", b.astype(np.float32))
            print(f"Scene {scene_idx:03d}: {elapsed * 1000:.1f} ms")

    with open(out_dir / "settings.json", "w") as f:
        json.dump(
            {
                "checkpoint": args.checkpoint,
                "model_config": ckpt["model_config"],
                "iter": ckpt["iter"],
                "device": str(device),
                "split": args.split,
            },
            f,
            indent=2,
        )
    with open(out_dir / "timing.json", "w") as f:
        json.dump(times, f, indent=2)
    print(
        f"Done. Mean network time: {np.mean(list(times.values())) * 1000:.1f} ms per image "
        f"({device}, excluding {WARMUP_SCENES} warm-up scenes)"
    )


if __name__ == "__main__":
    main()
