#!/bin/bash
#SBATCH -J tune_rf_fixed
#SBATCH -A pi_annagreen_umass_edu
#SBATCH -p cpu
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -o logs/tune_rf_fixed_%A_%a.out
#SBATCH -e logs/tune_rf_fixed_%A_%a.err
#SBATCH --array=0-1

set -euo pipefail

mkdir -p logs

# ---- activate your environment (edit as needed) ----
# source ~/.bashrc
# conda activate your_env

# ---- fixed representations to tune ----
REPRS=( "ecfp" "rdkit" )
REPR="${REPRS[$SLURM_ARRAY_TASK_ID]}"

SEED=42
N_SPLITS=5
N_ITER=80
N_JOBS=16

OUT_DIR="./results/rf_tuning_simple/${REPR}"

echo "Task ${SLURM_ARRAY_TASK_ID}: tuning RF for repr_1=${REPR}"
echo "Output dir: ${OUT_DIR}"

python script/tune_rf.py \
  --repr_1 "${REPR}" \
  --seed "${SEED}" \
  --n_splits "${N_SPLITS}" \
  --n_iter "${N_ITER}" \
  --n_jobs "${N_JOBS}" \
  --out_dir "${OUT_DIR}"
