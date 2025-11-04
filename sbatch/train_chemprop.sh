#!/bin/bash

#SBATCH -A pi_annagreen_umass_edu   # Account
#SBATCH -G 1                  # Number of GPUs
#SBATCH --nodes=1             # Always set to 1!
#SBATCH --gres=gpu:1          # This needs to match num GPUs.
#SBATCH --ntasks-per-node=1   # This needs to match num GPUs.
#SBATCH --mem=80000           # Requested Memory
#SBATCH -p superpod-a100   # Partition
#SBATCH -t 4:00:00              # Job time limit
#SBATCH -o ./sbatch_logs/slurm-train_chemprop-%j.out       # %j = job ID

# Change to the directory where the code is located
cd /work/pi_annagreen_umass_edu/shiyun/ALBench/

# Activate the conda environment
eval "$(conda shell.bash hook)"
# conda activate permeability_torch
conda activate GNN

python -m script.train --dataset permeability \
                       --representation GNN \
                       --GNN Chemprop \
                       --model_type gp \
                       --uq EI \
                       --repeats 10 \
                       --seed 42 \
                       --init_train_size 200 \
                       --iteration 15 \
                       --batch_size 50
