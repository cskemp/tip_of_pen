#!/bin/bash
#SBATCH --job-name=CLD_train
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=log_train_%j.out
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=wlin11965@student.unimelb.edu.au

# 1. Environment Setup
module purge
module load Anaconda3/2022.10

eval "$(conda shell.bash hook)"
conda activate nlp

echo "Job started on $(hostname) at $(date)"
echo "Python path:$(which python)"
echo "GPU info:"
nvidia-smi

# 2. Run Script
echo "Starting training..."
# -u ensures real-time logging
python -u CLD_simple_ep20_min1_lr4_hidden24_spartan_normalized.py

echo "Training finished at $(date)"
