#!/bin/bash
#SBATCH --job-name=postproc
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x_%j.out

# Predict, evaluate, and benchmark the width-comparison runs, after training.
# Usage (from the repo root):
#   sbatch --dependency=afterok:<JOB1>:<JOB2> slurm/postprocess.sbatch

module load python/3.13.5
source .venv/bin/activate
set -e  # stop at the first error

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,driver_version --format=csv

# 1. Predict and evaluate the two new runs.
for run in kitti_c16_cos_crop320 kitti_c64_cos_crop320; do
    echo "===== $run ====="
    python -u -m scripts.predict --checkpoint runs/$run/last.pt --root $KITTI \
        --sgm-dir $DATA/kitti_sgm_raw --out $DATA/pred/$run --split val
    python -u -m scripts.evaluate --root $KITTI --pred $DATA/pred/$run --split val
done

# 2. Benchmark all three widths on this one machine.
for c in 16 32 64; do
    case $c in
        16) run=kitti_c16_cos_crop320 ;;
        32) run=sceneflow_kitti_c32_bw_crop320 ;;
        64) run=kitti_c64_cos_crop320 ;;
    esac
    echo "===== benchmark: $c channels ====="
    python -u -m scripts.benchmark --checkpoint runs/$run/last.pt --root $KITTI \
        --sgm-dir $DATA/kitti_sgm_raw --out results/benchmark_c$c.json
done

echo "Finished $(date)"