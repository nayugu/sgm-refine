import torch
from torch.utils.data import Dataset

from dataloaders.kitti import load, read_disparity
from models.refine_net import DISP_SCALE

TRAINING_CROP_SIZE = (256, 512)  # (H, W); fits within KITTI's roughly 375 x 1242 images


class KittiRefineDataset(Dataset):
    """KITTI 2015 scenes prepared as RefineNet inputs and targets.

    Each sample is a 5-channel input (SGM disparity / DISP_SCALE, SGM validity
    mask, left RGB / 255), the ground-truth disparity and mask, and the scene ID.

    Args:
        root: Path to the KITTI training folder.
        sgm_dir: Folder of precomputed SGM disparities (KITTI-format PNGs).
        scene_ids: List of scene IDs to include.
        crop_size: (H, W) of a random crop, for training. None returns whole
            images, for validation and prediction.
    """

    def __init__(self, root, sgm_dir, scene_ids, crop_size=TRAINING_CROP_SIZE):
        self.root = root
        self.sgm_dir = sgm_dir
        self.scene_ids = list(scene_ids)
        self.crop_size = crop_size

    def __len__(self):
        return len(self.scene_ids)

    def __getitem__(self, idx):
        scene_idx = self.scene_ids[idx]

        left, _, gt_disp, gt_valid = load(self.root, scene_idx)
        sgm_disp, sgm_valid = read_disparity(f"{self.sgm_dir}/{scene_idx:06d}_10.png")

        # (1, H, W) or (3, H, W) float tensors, scaled as RefineNet expects.
        sgm = torch.from_numpy(sgm_disp).unsqueeze(0) / DISP_SCALE
        sgm_mask = torch.from_numpy(sgm_valid).unsqueeze(0).float()
        rgb = torch.from_numpy(left).permute(2, 0, 1).float() / 255.0
        x = torch.cat([sgm, sgm_mask, rgb], dim=0)  # (5, H, W)

        gt = torch.from_numpy(gt_disp).unsqueeze(0)  # (1, H, W)
        mask = torch.from_numpy(gt_valid).unsqueeze(0)  # (1, H, W) bool

        if self.crop_size is not None:
            x, gt, mask = random_crop(self.crop_size, x, gt, mask)

        return x, gt, mask, scene_idx


def random_crop(crop_size, *tensors):
    """Crop (C, H, W) tensors at the same random location."""
    crop_h, crop_w = crop_size
    _, h, w = tensors[0].shape
    top = torch.randint(0, h - crop_h + 1, (1,)).item()
    left = torch.randint(0, w - crop_w + 1, (1,)).item()
    return tuple(t[:, top : top + crop_h, left : left + crop_w] for t in tensors)
