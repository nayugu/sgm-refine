"""Copy each run's records and final weights into results/<run>/ for the repo."""

import shutil
from pathlib import Path

import torch

RUNS = Path("runs")
DATASETS = Path(__file__).resolve().parents[2] / "datasets"  # the datasets folder next to this repo

PRED = DATASETS / "pred"
OUT = Path("results")

for run_dir in sorted(RUNS.iterdir()):
    ckpt_path = run_dir / "last.pt"
    if not ckpt_path.exists():
        continue  # e.g. smoke tests
    dest = OUT / run_dir.name
    dest.mkdir(parents=True, exist_ok=True)

    for name in ["config.json", "train_log.csv", "val_log.csv"]:
        if (run_dir / name).exists():
            shutil.copy(run_dir / name, dest / name)
    for name in ["summary_val.json", "results_val.csv", "settings.json"]:
        if (PRED / run_dir.name / name).exists():
            shutil.copy(PRED / run_dir.name / name, dest / name)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    torch.save(
        {
            "model_config": ckpt["model_config"],
            "state_dict": ckpt["state_dict"],
            "iter": ckpt["iter"],
        },
        dest / "model.pt",
    )
    print(f"Exported {run_dir.name}")
