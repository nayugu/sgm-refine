#!/bin/bash
#SBATCH --job-name=refinenet
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%x_%j.out

# Usage (from the repo root):
#   sbatch slurm/train.sbatch --dataset kitti --root $KITTI \
#       --sgm-dir $DATA/kitti_sgm_raw --run-dir runs/kitti_c32
# Everything after the script name is passed to scripts.train.

module load python/3.13.5
source .venv/bin/activate

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,driver_version --format=csv

python -u -m scripts.train --num-workers 4 "$@"

echo "Finished $(date)"