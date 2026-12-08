"""Scene Flow (Driving) frames prepared as RefineNet inputs and targets."""

from pathlib import Path

import torch
from torch.utils.data import Dataset

from dataloaders.kitti import read_disparity
from dataloaders.kitti_refine import random_crop
from dataloaders.sceneflow import load
from models.refine_net import DISP_SCALE

TRAINING_CROP_SIZE = (256, 512)  # (H, W); same as KITTI


class SceneFlowRefineDataset(Dataset):
    """Scene Flow frames prepared as RefineNet inputs and targets.

    Each sample is a 5-channel input (SGM disparity / DISP_SCALE, SGM validity
    mask, left RGB / 255), the ground-truth disparity and mask, and the frame's
    path relative to frames_finalpass_webp/ as its ID. Frames are already
    cropped to their top rows by sceneflow.load, and ground truth above SGM's
    range is masked out there.

    Args:
        root: Scene Flow root folder.
        sgm_dir: Folder of precomputed SGM disparities (from run_sgm.py),
            with the same relative paths as the frames.
        frames: Left-image paths to include, e.g. from split_frames.
        crop_size: (H, W) of a random crop, for training. None returns whole
            (cropped) frames, for validation.
    """

    def __init__(self, root, sgm_dir, frames, crop_size=TRAINING_CROP_SIZE):
        self.root = Path(root)
        self.sgm_dir = Path(sgm_dir)
        self.frames = [Path(p) for p in frames]
        self.crop_size = crop_size

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        left_path = self.frames[idx]
        left, _, gt_disp, gt_valid = load(self.root, left_path)

        rel = left_path.relative_to(self.root / "frames_finalpass_webp")
        sgm_disp, sgm_valid = read_disparity(self.sgm_dir / rel.with_suffix(".png"))

        # (1, H, W) or (3, H, W) float tensors, scaled as RefineNet expects.
        sgm = torch.from_numpy(sgm_disp).unsqueeze(0) / DISP_SCALE
        sgm_mask = torch.from_numpy(sgm_valid).unsqueeze(0).float()
        rgb = torch.from_numpy(left).permute(2, 0, 1).float() / 255.0
        x = torch.cat([sgm, sgm_mask, rgb], dim=0)  # (5, H, W)

        gt = torch.from_numpy(gt_disp).unsqueeze(0)  # (1, H, W)
        mask = torch.from_numpy(gt_valid).unsqueeze(0)  # (1, H, W) bool

        if self.crop_size is not None:
            x, gt, mask = random_crop(self.crop_size, x, gt, mask)

        return x, gt, mask, str(rel)
