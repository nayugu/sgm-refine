from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataloaders.sceneflow import list_frames, split_frames
from dataloaders.sceneflow_refine import SceneFlowRefineDataset
from models.refine_net import RefineNet
from scripts.train import validate

root, sgm_dir = (
    "/scratch/gu.nat/datasets/sceneflow",
    "/scratch/gu.nat/datasets/sceneflow_sgm_raw",
)
lengths = {"fast": 300, "slow": 800}
train_frames, val_frames = split_frames(list_frames(Path(root)), lengths, 0.15, 0.05)

ckpt = torch.load("runs/sceneflow_c32/last.pt", map_location="cuda")
model = RefineNet(**ckpt["model_config"]).cuda()
model.load_state_dict(ckpt["state_dict"])

# 100 training frames, spread along the drive, as full frames.
sample = train_frames[:: len(train_frames) // 100]
loader = DataLoader(
    SceneFlowRefineDataset(root, sgm_dir, sample, crop_size=None), batch_size=1
)
print("train frames:", validate(model, loader, torch.device("cuda")))
