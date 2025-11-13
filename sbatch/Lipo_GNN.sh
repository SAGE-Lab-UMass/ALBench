#!/bin/bash

#SBATCH -A pi_annagreen_umass_edu   # Account
#SBATCH -G 1                  # Number of GPUs
#SBATCH --nodes=1             # Always set to 1!
#SBATCH --gres=gpu:1          # This needs to match num GPUs.
#SBATCH --ntasks-per-node=1   # This needs to match num GPUs.
#SBATCH --mem=80000           # Requested Memory
#SBATCH -p superpod-a100   # Partition
#SBATCH -t 04:00:00              # Job time limit
#SBATCH --array=0-5           # Array job indices
#SBATCH -o ./sbatch_logs/slurm-Lipo_GNN-%a-%j.out       # %j = job ID

# Change to the directory where the code is located
cd /work/pi_annagreen_umass_edu/shiyun/ALBench/

# Activate the conda environment
eval "$(conda shell.bash hook)"
conda activate GNN

# Define the command list
CMD_LIST=(
    "python -m script.train --dataset Lipo \
                       --repr_1 Chemprop \
                       --model_type gp \
                       --uq EI \
                       --repeats 10 \
                       --seed 42 \
                       --init_train_size 200 \
                       --iteration 15 \
                       --batch_size 50"
    "python -m script.train --dataset Lipo \
                       --repr_1 AttentiveFP \
                       --model_type gp \
                       --uq EI \
                       --repeats 10 \
                       --seed 42 \
                       --init_train_size 200 \
                       --iteration 15 \
                       --batch_size 50"
    "python -m script.train --dataset Lipo \
                       --repr_1 Chemprop \
                       --repr_2 rdkit \
                       --model_type gp \
                       --uq EI \
                       --repeats 10 \
                       --seed 42 \
                       --init_train_size 200 \
                       --iteration 15 \
                       --batch_size 50"
    "python -m script.train --dataset Lipo \
                       --repr_1 AttentiveFP \
                       --repr_2 rdkit \
                       --model_type gp \
                       --uq EI \
                       --repeats 10 \
                       --seed 42 \
                       --init_train_size 200 \
                       --iteration 15 \
                       --batch_size 50"
    "python -m script.train --dataset Lipo \
                       --repr_1 Chemprop \
                       --repr_2 ecfp \
                       --model_type gp \
                       --uq EI \
                       --repeats 10 \
                       --seed 42 \
                       --init_train_size 200 \
                       --iteration 15 \
                       --batch_size 50"
    "python -m script.train --dataset Lipo \
                       --repr_1 AttentiveFP \
                       --repr_2 ecfp \
                       --model_type gp \
                       --uq EI \
                       --repeats 10 \
                       --seed 42 \
                       --init_train_size 200 \
                       --iteration 15 \
                       --batch_size 50"
)

# Run the command corresponding to the array index
eval ${CMD_LIST[$SLURM_ARRAY_TASK_ID]}

echo "Task $SLURM_ARRAY_TASK_ID finished"
