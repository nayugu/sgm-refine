"""Benchmark runtime, parameters, and FLOPs on one machine, for the efficiency table.

Times SGM (raw and post-processed, CPU) and RefineNet (GPU and CPU) on the same
KITTI scenes, plus their per-image totals. All RefineNet variants share one
architecture, so one checkpoint covers every trained run.

Timing covers computation only (no file loading), skips warm-up scenes,
synchronizes the GPU before stopping the clock, and reports medians.

Usage (from the repo root, on a GPU node):
    python -m scripts.benchmark --checkpoint runs/sceneflow_kitti_c32_bw_crop320/last.pt \
        --root $KITTI --sgm-dir $DATA/kitti_sgm_raw --out results/benchmark.json
"""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from dataloaders.kitti import load
from dataloaders.kitti_refine import KittiRefineDataset
from models.refine_net import RefineNet
from stereo.sgm import make_postprocessed_sgm, make_raw_sgm, padded_stereo


def cpu_name():
    """CPU model name (Linux), falling back to platform info."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def time_sgm(stereo, root, scene_ids, warmup):
    """Median SGM time (s) per image, on the CPU; images loaded beforehand."""
    times = []
    for i, scene_idx in enumerate(scene_ids):
        left, right, _, _ = load(root, scene_idx)
        start = time.perf_counter()
        padded_stereo(stereo, left, right)
        elapsed = time.perf_counter() - start
        if i >= warmup:
            times.append(elapsed)
    return times


@torch.no_grad()
def time_network(model, dataset, device, warmup, max_scenes=None):
    """Network forward time (s) per image; inputs built beforehand."""
    model.eval()
    times = []
    n = len(dataset) if max_scenes is None else min(max_scenes, len(dataset))
    for i in range(n):
        x = dataset[i][0].unsqueeze(0).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()  # wait for the GPU before stopping the clock
        elapsed = time.perf_counter() - start
        if i >= warmup:
            times.append(elapsed)
    return times


def summarize(times):
    return {
        "median_s": float(np.median(times)),
        "mean_s": float(np.mean(times)),
        "min_s": float(np.min(times)),
        "max_s": float(np.max(times)),
        "n": len(times),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark runtime, params, FLOPs.")
    parser.add_argument("--checkpoint", required=True, help="Any RefineNet checkpoint.")
    parser.add_argument("--root", required=True, help="KITTI training folder.")
    parser.add_argument("--sgm-dir", required=True, help="Precomputed raw SGM folder.")
    parser.add_argument(
        "--out", default="results/benchmark.json", help="Output JSON file."
    )
    parser.add_argument(
        "--warmup", type=int, default=3, help="Warm-up scenes excluded (default: 3)."
    )
    parser.add_argument(
        "--cpu-scenes",
        type=int,
        default=15,
        help="Scenes for the (slow) CPU network timing (default: 15).",
    )
    args = parser.parse_args()

    with open("configs/kitti_split.json") as f:
        scene_ids = json.load(f)["val"]

    # Model, rebuilt from the checkpoint's own config.
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = RefineNet(**ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    num_params = sum(p.numel() for p in model.parameters())

    # FLOPs for one full-size KITTI image (FlopCounterMode counts 2 per multiply-add).
    dataset = KittiRefineDataset(args.root, args.sgm_dir, scene_ids, crop_size=None)
    x0 = dataset[0][0].unsqueeze(0)
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(x0)
    flops = counter.get_total_flops()

    results = {
        "hardware": {
            "cpu": cpu_name(),
            "cpu_cores_visible": os.cpu_count(),
            "slurm_cpus": os.environ.get("SLURM_CPUS_PER_TASK"),
            "opencv_threads": cv2.getNumThreads(),
            "torch_threads": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__,
            "opencv": cv2.__version__,
        },
        "input_size": list(x0.shape[-2:]),
        "params": num_params,
        "gflops": flops / 1e9,
        "gmacs": flops / 2e9,
        "scenes": len(scene_ids),
        "warmup": args.warmup,
    }

    print("Timing raw SGM (CPU)...")
    raw = time_sgm(make_raw_sgm(), args.root, scene_ids, args.warmup)
    print("Timing post-processed SGM (CPU)...")
    post = time_sgm(make_postprocessed_sgm(), args.root, scene_ids, args.warmup)
    results["sgm_raw_cpu"] = summarize(raw)
    results["sgm_post_cpu"] = summarize(post)

    if torch.cuda.is_available():
        print("Timing RefineNet (GPU)...")
        gpu = time_network(model.cuda(), dataset, torch.device("cuda"), args.warmup)
        results["refinenet_gpu"] = summarize(gpu)
        # Per-image totals: SGM (CPU) + network (GPU), scene by scene.
        n = min(len(raw), len(gpu))
        results["total_raw_sgm_plus_gpu_net"] = summarize(
            [r + g for r, g in zip(raw[:n], gpu[:n])]
        )
        model = model.cpu()

    print("Timing RefineNet (CPU)...")
    cpu = time_network(
        model, dataset, torch.device("cpu"), args.warmup, max_scenes=args.cpu_scenes
    )
    results["refinenet_cpu"] = summarize(cpu)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)

    print(
        f"\nHardware: {results['hardware']['cpu']} | GPU: {results['hardware']['gpu']}"
    )
    print(
        f"Params: {num_params:,} | {results['gmacs']:.1f} GMACs per {x0.shape[-2]}x{x0.shape[-1]} image"
    )
    for key in [
        "sgm_raw_cpu",
        "sgm_post_cpu",
        "refinenet_gpu",
        "refinenet_cpu",
        "total_raw_sgm_plus_gpu_net",
    ]:
        if key in results:
            print(f"{key:28s} median {results[key]['median_s'] * 1000:8.1f} ms")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
