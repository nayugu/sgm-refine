"""Debug Scene Flow pretraining: does the model improve on training frames?

Compares a checkpoint with the untrained network (which returns SGM
unchanged) on a sample of training frames and of validation frames.

Usage (from the repo root):
    python -m scripts.debug_sceneflow --checkpoint runs/sceneflow_c32/last.pt \
        --root $SCENEFLOW --sgm-dir $DATA/sceneflow_sgm_raw
"""

import argparse
import json

import torch
from torch.utils.data import DataLoader

from dataloaders.sceneflow import list_frames, split_frames
from dataloaders.sceneflow_refine import SceneFlowRefineDataset
from models.refine_net import RefineNet
from scripts.train import pick_device, validate


def evaluate(model, root, sgm_dir, frames, device):
    dataset = SceneFlowRefineDataset(root, sgm_dir, frames, crop_size=None)
    return validate(model, DataLoader(dataset, batch_size=1), device)


def main():
    parser = argparse.ArgumentParser(description="Debug Scene Flow pretraining.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint to evaluate.")
    parser.add_argument("--root", required=True, help="Scene Flow root folder.")
    parser.add_argument("--sgm-dir", required=True, help="Precomputed SGM folder.")
    parser.add_argument(
        "--num-frames", type=int, default=50, help="Frames per sample (default: 50)."
    )
    args = parser.parse_args()

    device = pick_device()
    print(f"Device: {device}")

    with open("configs/sceneflow_split.json") as f:
        split = json.load(f)
    train_frames, val_frames = split_frames(
        list_frames(args.root),
        split["sequence_lengths"],
        split["val_fraction"],
        split["buffer_fraction"],
    )
    print(f"Split: {len(train_frames)} train, {len(val_frames)} val frames")

    # Evenly spaced samples, so they cover the whole drive and all sequences.
    samples = {
        "train": train_frames[:: max(1, len(train_frames) // args.num_frames)],
        "val": val_frames[:: max(1, len(val_frames) // args.num_frames)],
    }

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    trained = RefineNet(**ckpt["model_config"]).to(device)
    trained.load_state_dict(ckpt["state_dict"])
    untrained = RefineNet(**ckpt["model_config"]).to(device)  # returns SGM as is
    print(f"Checkpoint: {args.checkpoint} (iter {ckpt['iter']})\n")

    for name, frames in samples.items():
        for label, model in [("untrained (SGM)", untrained), ("checkpoint", trained)]:
            m = evaluate(model, args.root, args.sgm_dir, frames, device)
            print(
                f"{name:5s} | {label:15s} | {len(frames)} frames | "
                f"D1 {m['d1']:.1%} | EPE {m['epe']:.3f} px | loss {m['loss']:.3f}"
            )


if __name__ == "__main__":
    main()
