#!/bin/bash
#SBATCH -A pi_annagreen_umass_edu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH -p superpod-a100
#SBATCH -G 1
#SBATCH -t 24:00:00
#SBATCH --array=0-9
#SBATCH -o sbatch_logs/slurm-al-rf-random-%a-%j.out
#SBATCH -e sbatch_logs/slurm-al-rf-random-%a-%j.err

set -euo pipefail

cd /work/pi_annagreen_umass_edu/luke/ALBench

# Make imports robust (prevents "No module named model")
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

# Conda init for non-interactive shells (THIS is the key fix)
eval "$(conda shell.bash hook)"
conda activate GNN   # <-- change to your env name

mkdir -p sbatch_logs

SCRIPT="script/train.py"
DATASET="permeability"
REPEATS=10
INIT_TRAIN=200
ITERS=15
BATCH=50
BASE_SEED=42

# "repr_1|repr_2", with NONE meaning single-repr
TASKS=(
  "ecfp|NONE"
  "rdkit|NONE"
  "unimol|NONE"
  "Chemprop|NONE"
  "AttentiveFP|NONE"
  "Chemprop|ecfp"
  "Chemprop|rdkit"
  "AttentiveFP|ecfp"
  "AttentiveFP|rdkit"
  "ecfp|rdkit"
)

PAIR="${TASKS[$SLURM_ARRAY_TASK_ID]}"
REPR1="${PAIR%%|*}"
REPR2="${PAIR##*|}"

echo "=================================================="
echo "Job $SLURM_JOB_ID | Task $SLURM_ARRAY_TASK_ID"
echo "repr_1=$REPR1 | repr_2=$REPR2 | model_type=rf | uq=random"
echo "=================================================="

ARGS=( --dataset "$DATASET"
       --repr_1 "$REPR1"
       --model_type "rf"
       --uq "random"
       --repeats "$REPEATS"
       --seed "$BASE_SEED"
       --init_train_size "$INIT_TRAIN"
       --iteration "$ITERS"
       --batch_size "$BATCH"
)

if [[ "$REPR2" != "NONE" ]]; then
  ARGS+=( --repr_2 "$REPR2" )
fi

python -u "$SCRIPT" "${ARGS[@]}"