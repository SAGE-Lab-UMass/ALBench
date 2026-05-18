#!/bin/bash
#SBATCH -A pi_annagreen_umass_edu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH -p superpod-a100
#SBATCH -G 1
#SBATCH -t 24:00:00
#SBATCH --array=0-1
#SBATCH -o sbatch_logs/slurm-gnn-pi-two-%a-%j.out
#SBATCH -e sbatch_logs/slurm-gnn-pi-two-%a-%j.err

set -euo pipefail

cd /work/pi_annagreen_umass_edu/shiyun/ALBench

# Make imports robust (prevents "No module named model")
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

eval "$(conda shell.bash hook)"
conda activate GNN   # change if your env name is different

REPRS=("Chemprop" "AttentiveFP")
REPR="${REPRS[$SLURM_ARRAY_TASK_ID]}"


ACQ="PI"
MODEL_TYPE="gp"

echo "=================================================="
echo "Job $SLURM_JOB_ID | Task $SLURM_ARRAY_TASK_ID"
echo "repr_1=$REPR | model_type=$MODEL_TYPE | uq=$ACQ"
echo "=================================================="

python script/train.py \
  --dataset permeability \
  --repr_1 "$REPR" \
  --model_type "$MODEL_TYPE" \
  --uq "$ACQ" \
  --repeats 10 \
  --seed 42 \
  --init_train_size 200 \
  --iteration 15 \
  --batch_size 50
