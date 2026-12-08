#!/bin/bash
#SBATCH --job-name=sgm
#SBATCH --partition=courses
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x_%j.out

# Usage (from the repo root):
#   sbatch slurm/sgm.sbatch --dataset sceneflow --root $DATA/sceneflow --out $DATA/sceneflow_sgm_raw
# Everything after the script name is passed to scripts.run_sgm.

module load python/3.13.5
source .venv/bin/activate

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
python -u -m scripts.run_sgm "$@"
echo "Finished $(date)"