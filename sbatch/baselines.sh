#!/bin/bash
#SBATCH -J rf_baselines
#SBATCH -A pi_annagreen_umass_edu
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH -o logs/rf_baselines.out
#SBATCH -e logs/rf_baselines.err

set -euo pipefail

cd /work/pi_annagreen_umass_edu/luke/ALBench

OUT_CSV="results/rf_baselines.csv"
DATASET="permeability"

echo "Writing baselines to ${OUT_CSV}"
echo "==================================="

# --------
# Fixed-only baselines
# --------
python script/append_rf_baseline.py \
  --dataset ${DATASET} \
  --repr_1 ecfp \
  --out_csv ${OUT_CSV}

python script/append_rf_baseline.py \
  --dataset ${DATASET} \
  --repr_1 rdkit \
  --out_csv ${OUT_CSV}

# --------
# GNN-only baselines
# --------
python script/append_rf_baseline.py \
  --dataset ${DATASET} \
  --repr_1 Chemprop \
  --out_csv ${OUT_CSV}

python script/append_rf_baseline.py \
  --dataset ${DATASET} \
  --repr_1 AttentiveFP \
  --out_csv ${OUT_CSV}

# --------
# Hybrid: fixed + GNN
# --------
python script/append_rf_baseline.py \
  --dataset ${DATASET} \
  --repr_1 Chemprop \
  --repr_2 ecfp \
  --out_csv ${OUT_CSV}

python script/append_rf_baseline.py \
  --dataset ${DATASET} \
  --repr_1 Chemprop \
  --repr_2 rdkit \
  --out_csv ${OUT_CSV}

python script/append_rf_baseline.py \
  --dataset ${DATASET} \
  --repr_1 AttentiveFP \
  --repr_2 ecfp \
  --out_csv ${OUT_CSV}

python script/append_rf_baseline.py \
  --dataset ${DATASET} \
  --repr_1 AttentiveFP \
  --repr_2 rdkit \
  --out_csv ${OUT_CSV}

echo "==================================="
echo "All RF baselines completed."
