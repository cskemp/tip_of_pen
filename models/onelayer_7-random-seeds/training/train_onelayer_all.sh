#!/bin/bash
# train_onelayer_all.sh — Submit one-hidden-layer training jobs for all hidden dimensions × seeds
#
# Usage:
#   chmod +x train_onelayer_all.sh
#   ./train_onelayer_all.sh

HIDDEN_DIMS=(4 8 10 12 14 16 20 22 24 26 28 32 64 128 256)
SEEDS=(7 88 200 314 555 789 999)
EPOCHS=25
SCRIPT="train_onelayer.py"

for SEED in "${SEEDS[@]}"; do
    for DIM in "${HIDDEN_DIMS[@]}"; do
        echo "Submitting hidden_dim=${DIM}, seed=${SEED}..."

        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=h${DIM}_s${SEED}
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=log_train_h${DIM}_s${SEED}_%j.out
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=wlin11965@student.unimelb.edu.au

module purge
module load Anaconda3/2022.10
eval "\$(conda shell.bash hook)"
conda activate nlp

echo "Job: hidden_dim=${DIM}, epochs=${EPOCHS}, seed=${SEED}"
echo "Started on \$(hostname) at \$(date)"
nvidia-smi

cd /data/gpfs/projects/punim2845/train_onelayer/

python -u ${SCRIPT} --hidden_dim ${DIM} --epochs ${EPOCHS} --seed ${SEED}

echo "Finished at \$(date)"
EOF

    done
done

echo "All jobs submitted! (${#HIDDEN_DIMS[@]} dims × ${#SEEDS[@]} seeds = $(( ${#HIDDEN_DIMS[@]} * ${#SEEDS[@]} )) jobs)"