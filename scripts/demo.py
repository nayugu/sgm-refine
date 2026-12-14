"""Demo: refine raw SGM with a trained LURN model on a few stereo pairs.

For each left/right pair: runs raw SGM, builds the network's 5-channel input,
runs one forward pass, and saves a four-panel figure (left image, SGM
disparity, refined disparity, uncertainty b) to demo/output/.

Usage (from the repo root):
    python -m scripts.demo
    python -m scripts.demo --left a_left.png b_left.png --right a_right.png b_right.png
"""

import argparse
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm
from PIL import Image

from dataloaders.kitti import read_disparity, save_kitti_disparity
from models.refine_net import DISP_SCALE, RefineNet
from scripts.predict import LOG_B_MAX, LOG_B_MIN
from scripts.train import pick_device
from stereo.sgm import make_raw_sgm, padded_stereo

DEMO_DIR = Path("demo")
DEFAULT_SCENES = [170, 177]
DEFAULT_WEIGHTS = "results/sceneflow_kitti_c32_bw_crop320/model.pt"
DISP_MAX = 80.0  # shared disparity color scale, px (as in the paper's figures)
B_MIN, B_MAX = 0.1, 10.0  # uncertainty color scale, px (log)


def load_image(path):
    """Load an image as dataloaders.kitti.load does: (H, W, 3) uint8 NumPy array."""
    return np.array(Image.open(path))


def as_stored(sgm_disp, sgm_valid):
    """Pass SGM through the KITTI-format PNG that training and predict.py read.

    The network was trained and evaluated on SGM saved by scripts/run_sgm.py
    and read back by KittiRefineDataset. That round trip is lossless except
    that valid zero disparities are stored as 1/256 px (see
    save_kitti_disparity), so repeat it here to give the network the same input.
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sgm.png"
        save_kitti_disparity(path, sgm_disp, sgm_valid)
        return read_disparity(path)


def make_input(left, sgm_disp, sgm_valid):
    """Build the (5, H, W) network input, as KittiRefineDataset does.

    Channels: SGM disparity / DISP_SCALE, SGM validity mask, left RGB / 255.
    (KittiRefineDataset reads SGM and ground truth from disk, so its code is
    repeated here for images that have neither.)
    """
    sgm = torch.from_numpy(sgm_disp).unsqueeze(0) / DISP_SCALE
    sgm_mask = torch.from_numpy(sgm_valid).unsqueeze(0).float()
    rgb = torch.from_numpy(left).permute(2, 0, 1).float() / 255.0
    return torch.cat([sgm, sgm_mask, rgb], dim=0)


def load_model(weights, device):
    """Load a checkpoint as scripts/predict.py does."""
    ckpt = torch.load(weights, map_location=device, weights_only=True)
    model = RefineNet(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def sync(device):
    """Wait for queued GPU work, so timings measure the computation itself."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def refine(model, left, right, device):
    """Run raw SGM, then the network, on one pair.

    Returns:
        dict with sgm, sgm_valid, refined and b as (H, W) NumPy arrays, and
        sgm_time and net_time in seconds.
    """
    stereo = make_raw_sgm()
    start = time.perf_counter()
    sgm_disp, sgm_valid = padded_stereo(stereo, left, right)
    sgm_time = time.perf_counter() - start
    sgm_disp, sgm_valid = as_stored(sgm_disp, sgm_valid)

    x = make_input(left, sgm_disp, sgm_valid).unsqueeze(0).to(device)  # (1, 5, H, W)
    with torch.no_grad():
        sync(device)
        start = time.perf_counter()
        refined, log_b = model(x)
        sync(device)
        net_time = time.perf_counter() - start

    return {
        "sgm": sgm_disp,
        "sgm_valid": sgm_valid,
        "refined": refined[0, 0].cpu().numpy(),
        "b": torch.exp(log_b.clamp(LOG_B_MIN, LOG_B_MAX))[0, 0].cpu().numpy(),
        "sgm_time": sgm_time,
        "net_time": net_time,
    }


def save_figure(path, left, result, title):
    """Save the four-panel figure: left, SGM, refined, uncertainty."""
    h, w = left.shape[:2]
    fig, axes = plt.subplots(
        4, 1, figsize=(10, 4 * 10 * h / w + 1.2), layout="constrained"
    )
    disp_norm = plt.Normalize(0, DISP_MAX)

    axes[0].imshow(left)
    axes[0].set_title("Left image")

    # Invalid SGM pixels are 0, so they show as black, exactly as the network sees them.
    sgm = np.where(result["sgm_valid"], result["sgm"], 0)
    axes[1].imshow(sgm, cmap="magma", norm=disp_norm)
    axes[1].set_title(
        f"Raw SGM disparity ({result['sgm_valid'].mean():.0%} valid; holes black)"
    )

    im = axes[2].imshow(result["refined"], cmap="magma", norm=disp_norm)
    axes[2].set_title("LURN refined disparity")
    fig.colorbar(im, ax=axes[1:3], label="disparity (px)", shrink=0.8)

    im = axes[3].imshow(
        np.clip(result["b"], B_MIN, B_MAX), cmap="inferno", norm=LogNorm(B_MIN, B_MAX)
    )
    axes[3].set_title("LURN uncertainty b")
    fig.colorbar(im, ax=axes[3], label="b (px, log scale)")

    for ax in axes:
        ax.set_axis_off()
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run LURN on demo stereo pairs.")
    parser.add_argument(
        "--left",
        nargs="+",
        default=[str(DEMO_DIR / f"{s:06d}_left.png") for s in DEFAULT_SCENES],
        help="Left image path(s) (default: the two demo pairs).",
    )
    parser.add_argument(
        "--right",
        nargs="+",
        default=[str(DEMO_DIR / f"{s:06d}_right.png") for s in DEFAULT_SCENES],
        help="Right image path(s), in the same order as --left.",
    )
    parser.add_argument(
        "--weights",
        default=DEFAULT_WEIGHTS,
        help=f"Checkpoint (default: {DEFAULT_WEIGHTS}).",
    )
    parser.add_argument(
        "--out",
        default=str(DEMO_DIR / "output"),
        help="Output folder (default: demo/output).",
    )
    args = parser.parse_args()
    if len(args.left) != len(args.right):
        parser.error("--left and --right need the same number of images")

    device = pick_device()
    model = load_model(args.weights, device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}; weights: {args.weights}")

    # One untimed pass first, so one-time startup costs don't count in the timings.
    refine(model, load_image(args.left[0]), load_image(args.right[0]), device)

    for left_path, right_path in zip(args.left, args.right):
        left, right = load_image(left_path), load_image(right_path)
        result = refine(model, left, right, device)

        name = Path(left_path).stem.removesuffix("_left")
        out_path = out_dir / f"{name}.png"
        save_figure(out_path, left, result, name)
        print(
            f"{name}: SGM {result['sgm_time'] * 1000:.0f} ms, "
            f"LURN {result['net_time'] * 1000:.1f} ms -> {out_path}"
        )


if __name__ == "__main__":
    main()
