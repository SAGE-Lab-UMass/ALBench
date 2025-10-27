#!/bin/bash

#SBATCH -A pi_annagreen_umass_edu   # Account
#SBATCH -G 1                  # Number of GPUs
#SBATCH --nodes=1             # Always set to 1!
#SBATCH --gres=gpu:1          # This needs to match num GPUs.
#SBATCH --ntasks-per-node=1   # This needs to match num GPUs.
#SBATCH --mem=80000           # Requested Memory
#SBATCH -p superpod-a100   # Partition
#SBATCH -t 4:00:00              # Job time limit
#SBATCH -o ./sbatch_logs/slurm-train-%j.out       # %j = job ID
#SBATCH -e ./sbatch_logs/slurm-train-%j.err 

# Change to the directory where the code is located
cd /work/pi_annagreen_umass_edu/shiyun/ALBench/

# Activate the conda environment
eval "$(conda shell.bash hook)"
conda activate permeability_torch

python -m script.train --dataset permeability \
                       --representation ecfp \
                       --model_type gp \
                       --uq pi \
                       --repeats 10 \
                       --seed 42 \
                       --init_train_size 500 \
                       --batch_size 25
