#!/bin/bash
#SBATCH --job-name=rf_global
#SBATCH --output=logs/rf_global_%j.out
#SBATCH --error=logs/rf_global_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G



set -euo pipefail

# Go to repo root (directory where you run sbatch from)
REPO_ROOT=$(pwd)

mkdir -p logs



# ---- Run global tuning ----
python -u script/tune_rf_global.py \
  --emb_root ./results/rf_tuning_gnn \
  --n_iter 200 \
  --n_jobs 16 \
  --seed 42 \
  --out_dir ./results/rf_global_best

echo "Done. Outputs in ./results/rf_global_best"