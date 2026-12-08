"""Train RefineNet.

Usage (from the repo root):
    # New run
    python -m scripts.train --dataset kitti --root $KITTI --sgm-dir $DATA/kitti_sgm_raw \
        --run-dir runs/kitti_c32

    # Sanity check: overfit a single training scene
    python -m scripts.train --dataset kitti --root $KITTI --sgm-dir $DATA/kitti_sgm_raw \
        --run-dir runs/kitti_overfit --overfit --iters 1000 --val-every 100

    # Continues an interrupted run to its planned end; to train longer, start a new run.
    python -m scripts.train --run-dir runs/kitti_c32_cos --resume

    # New run starting from trained weights (e.g. fine-tuning)
    python -m scripts.train ... --run-dir runs/kitti_ft --init-from runs/sceneflow_c32/last.pt

    # Ablation: disable boundary weighting (default is 2, the full method)
    python -m scripts.train ... --boundary-weight 1
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataloaders.kitti_refine import KittiRefineDataset
from dataloaders.sceneflow import list_frames, split_frames
from dataloaders.sceneflow_refine import SceneFlowRefineDataset
from eval.metrics import bad_n, d1, epe
from models.losses import boundary_weights, laplacian_nll
from models.refine_net import RefineNet

# Settings a resumed run may change; everything else comes from config.json.
RESUME_OVERRIDABLE = {"resume", "run_dir", "num_workers", "root", "sgm_dir"}


def parse_args():
    parser = argparse.ArgumentParser(description="Train RefineNet.")
    parser.add_argument(
        "--dataset",
        choices=["kitti", "sceneflow"],
        default=None,
        help="Dataset to train on.",
    )
    parser.add_argument("--root", default=None, help="Dataset folder.")
    parser.add_argument(
        "--sgm-dir", default=None, help="Folder of precomputed SGM disparities."
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Output folder for this run (checkpoints, logs).",
    )
    parser.add_argument(
        "--channels", type=int, default=32, help="Network width (default: 32)."
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)."
    )
    parser.add_argument(
        "--batch-size", type=int, default=8, help="Batch size (default: 8)."
    )
    # Default None, so a resume can tell "not given" from "given".
    parser.add_argument(
        "--iters",
        type=int,
        default=None,
        help="Total training iterations for the run (default: 20000).",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        nargs=2,
        default=[256, 512],
        metavar=("H", "W"),
        help="Training crop size (default: 256 512).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument(
        "--val-every",
        type=int,
        default=500,
        help="Validate and checkpoint every N iterations (default: 500).",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=50,
        help="Log the training loss every N iterations (default: 50).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader worker processes (default: 0).",
    )
    parser.add_argument(
        "--overfit",
        action="store_true",
        help="Sanity check: train and validate on a single training scene.",
    )
    parser.add_argument(
        "--init-from",
        default=None,
        help="Checkpoint file to initialize weights from, for a new run.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue the run in --run-dir from its last.pt.",
    )
    parser.add_argument(
        "--boundary-weight",
        type=float,
        default=2.0,
        help="Loss weight near depth boundaries; 1 disables boundary weighting (default: 2).",
    )

    args = parser.parse_args()
    args.run_dir = Path(args.run_dir)

    if args.resume:
        with open(args.run_dir / "config.json") as f:
            saved = json.load(f)
        saved.setdefault("boundary_weight", 1.0)  # runs from before boundary weighting
        for key, value in saved.items():
            if key in RESUME_OVERRIDABLE and getattr(args, key) is not None:
                continue  # keep the value given on the command line
            setattr(args, key, value)
        args.run_dir = Path(args.run_dir)
        args.resume = True
        args.init_from = None  # resuming loads last.pt, not the original weights
    else:
        missing = [
            k for k in ("dataset", "root", "sgm_dir") if getattr(args, k) is None
        ]
        if missing:
            flags = ", ".join("--" + m.replace("_", "-") for m in missing)
            parser.error(f"New runs require: {flags}")

    # Real defaults, applied only if neither the command line nor a saved
    # config supplied a value.
    if args.iters is None:
        args.iters = 20000
    if args.num_workers is None:
        args.num_workers = 0

    return args


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(obj, path):
    """Save atomically: write to a temporary file, then rename over the target,
    so a crash mid-save can never corrupt an existing checkpoint."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def initialize(model, optimizer, scheduler, args, device):
    """Set up the run folder and the starting weights.

    - resume: continue the existing run in run_dir (model, optimizer, scheduler, iteration).
    - init_from: new run, starting from a checkpoint's weights, fresh optimizer.
    - otherwise: new run from scratch.

    Returns:
        The iteration to start from.
    """
    if args.resume and args.init_from:
        raise ValueError("Use either --resume or --init-from, not both.")

    if args.resume:
        if not args.run_dir.exists():
            raise FileNotFoundError(f"Cannot resume: {args.run_dir} does not exist.")
        ckpt = torch.load(args.run_dir / "last.pt", map_location=device)
        check_config(ckpt, model)
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_iter = ckpt["iter"] + 1
        print(f"Resumed {args.run_dir} at iteration {start_iter}")
        return start_iter

    # New run: refuse to overwrite an existing run folder.
    args.run_dir.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    with open(args.run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    if args.init_from:
        ckpt = torch.load(args.init_from, map_location=device)
        check_config(ckpt, model)
        model.load_state_dict(ckpt["state_dict"])
        print(f"New run {args.run_dir}, weights from {args.init_from}")
    else:
        print(f"New run {args.run_dir}")

    return 0


def check_config(ckpt, model):
    """Give a clear error if a checkpoint was saved from a different architecture."""
    if ckpt["model_config"] != model.config:
        raise ValueError(
            f"Checkpoint architecture {ckpt['model_config']} does not match "
            f"model {model.config}."
        )


def make_dataloaders(args):
    if args.dataset == "kitti":
        with open("configs/kitti_split.json") as f:
            split = json.load(f)
        train_ids, val_ids = split["train"], split["val"]

        if args.overfit:
            # Train and validate on the same single training scene.
            train_ids = val_ids = train_ids[:1]

        train_dataset = KittiRefineDataset(
            args.root, args.sgm_dir, train_ids, crop_size=tuple(args.crop_size)
        )
        val_dataset = KittiRefineDataset(
            args.root, args.sgm_dir, val_ids, crop_size=None
        )
    elif args.dataset == "sceneflow":
        with open("configs/sceneflow_split.json") as f:
            split = json.load(f)

        frames = list_frames(args.root)

        train_frames, val_frames = split_frames(
            frames,
            split["sequence_lengths"],
            split["val_fraction"],
            split["buffer_fraction"],
        )

        if args.overfit:  # Train and validate on the same single training frame.
            train_frames = val_frames = train_frames[:1]

        if not train_frames or not val_frames:
            raise ValueError(
                f"Empty Scene Flow split: {len(train_frames)} train, "
                f"{len(val_frames)} val frames. Check --root and the split config."
            )

        train_dataset = SceneFlowRefineDataset(
            args.root,
            args.sgm_dir,
            train_frames,
            crop_size=tuple(args.crop_size),
        )

        val_dataset = SceneFlowRefineDataset(
            args.root,
            args.sgm_dir,
            val_frames,
            crop_size=None,
        )
        print(f"Scene Flow: {len(train_frames)} train, {len(val_frames)} val frames")
    else:
        raise NotImplementedError(f"Unknown dataset: {args.dataset}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        drop_last=False,
    )
    # Full images vary slightly in size, so they can't be stacked: batch size 1.
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
    )
    return train_loader, val_loader


@torch.no_grad()
def validate(model, loader, device):
    """Validation loss, D1, bad-3, and EPE, with metrics summed over all pixels."""
    model.eval()
    total_loss = 0.0
    num_outliers = num_bad = num_valid = 0
    err_sum = 0.0

    for x, gt, mask, _ in loader:
        x, gt, mask = x.to(device), gt.to(device), mask.to(device)
        refined, log_b = model(x)
        total_loss += laplacian_nll(refined, log_b, gt, mask).item()

        # Metrics expect (B, H, W): drop the channel dimension.
        r, g, m = refined[:, 0], gt[:, 0], mask[:, 0]
        outliers, valid = d1(g, r, m)
        bad, _ = bad_n(g, r, m)
        err, _ = epe(g, r, m)
        num_outliers += outliers.sum().item()
        num_bad += bad.sum().item()
        num_valid += valid.sum().item()
        err_sum += err.sum().item()

    model.train()
    return {
        "loss": total_loss / len(loader),
        "d1": num_outliers / num_valid,
        "bad3": num_bad / num_valid,
        "epe": err_sum / num_valid,
    }


def append_csv(path, row):
    """Append one row to a CSV file, writing the header if the file is new."""
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if new:
            writer.writeheader()
        writer.writerow(row)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = pick_device()
    print(f"Device: {device}")

    model = RefineNet(channels=args.channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.iters)

    train_loader, val_loader = make_dataloaders(args)
    start_iter = initialize(model, optimizer, scheduler, args, device)

    data_iter = iter(train_loader)
    model.train()

    start_time = time.perf_counter()
    for it in range(start_iter, args.iters):
        # One batch per iteration; start a new pass when the data runs out.
        try:
            x, gt, mask, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            x, gt, mask, _ = next(data_iter)
        x, gt, mask = x.to(device), gt.to(device), mask.to(device)

        refined, log_b = model(x)

        if args.boundary_weight != 1.0:
            weight = boundary_weights(gt, mask, boundary_weight=args.boundary_weight)
        else:
            weight = None
        loss = laplacian_nll(refined, log_b, gt, mask, weight)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if it % args.log_every == 0:
            elapsed = time.perf_counter() - start_time
            lr = scheduler.get_last_lr()[0]
            print(
                f"iter {it:6d} | train loss {loss.item():.4f} | lr {lr:.2e} | {elapsed:.0f} s"
            )
            append_csv(
                args.run_dir / "train_log.csv",
                {"iter": it, "loss": loss.item(), "lr": lr, "elapsed_s": elapsed},
            )

        is_last = it == args.iters - 1
        if it % args.val_every == 0 or is_last:
            metrics = validate(model, val_loader, device)
            print(
                f"iter {it:6d} | val loss {metrics['loss']:.4f} | "
                f"D1 {metrics['d1']:.1%} | bad-3 {metrics['bad3']:.1%} | "
                f"EPE {metrics['epe']:.3f} px"
            )
            append_csv(args.run_dir / "val_log.csv", {"iter": it, **metrics})
            save_checkpoint(
                {
                    "model_config": model.config,
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "iter": it,
                },
                args.run_dir / "last.pt",
            )

    print(f"Done. Final checkpoint: {args.run_dir / 'last.pt'}")


if __name__ == "__main__":
    main()
