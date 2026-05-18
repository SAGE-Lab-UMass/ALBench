#!/bin/bash
#SBATCH -J chemprop_AL
#SBATCH -A pi_annagreen_umass_edu
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 24:00:00
#SBATCH -o logs/chemprop_AL.out
#SBATCH -e logs/chemprop_AL.err

set -euo pipefail

cd /work/pi_annagreen_umass_edu/luke/ALBench

DATASET="permeability"
REPR_1="Chemprop"
MODEL_TYPE="gp"

REPEATS=10
SEED=42
INIT_TRAIN_SIZE=200
ITER=15
BATCH_SIZE=50

echo "==================================="
echo "Running Chemprop Active Learning"
echo "Dataset: ${DATASET}"
echo "Model: ${MODEL_TYPE}"
echo "==================================="

# ------------------
# Random acquisition
# ------------------
python script/train_A.py \
  --dataset ${DATASET} \
  --repr_1 ${REPR_1} \
  --model_type ${MODEL_TYPE} \
  --uq random \
  --repeats ${REPEATS} \
  --seed ${SEED} \
  --init_train_size ${INIT_TRAIN_SIZE} \
  --iteration ${ITER} \
  --batch_size ${BATCH_SIZE}

# ----------
# EI
# ----------
python script/train_A.py \
  --dataset ${DATASET} \
  --repr_1 ${REPR_1} \
  --model_type ${MODEL_TYPE} \
  --uq EI \
  --repeats ${REPEATS} \
  --seed ${SEED} \
  --init_train_size ${INIT_TRAIN_SIZE} \
  --iteration ${ITER} \
  --batch_size ${BATCH_SIZE}

# ----------
# UCB
# ----------
python script/train_A.py \
  --dataset ${DATASET} \
  --repr_1 ${REPR_1} \
  --model_type ${MODEL_TYPE} \
  --uq UCB \
  --repeats ${REPEATS} \
  --seed ${SEED} \
  --init_train_size ${INIT_TRAIN_SIZE} \
  --iteration ${ITER} \
  --batch_size ${BATCH_SIZE}

echo "==================================="
echo "All Chemprop AL experiments completed."
