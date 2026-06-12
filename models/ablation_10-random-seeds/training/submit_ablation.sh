#!/bin/bash
# submit_ablation.sh — Submit ablation training jobs for all model_type × seed combos.
# Same heredoc-per-job pattern as train_onelayer_all.sh: just bash this on the
# login node and all jobs are submitted to the scheduler (parallel, survive logout).
#
# Usage:
#   chmod +x submit_ablation.sh
#   ./submit_ablation.sh

# ============================================================
# CONFIGURATION  (edit here)
# ============================================================
MODEL_TYPES=(meaning sound)
SEEDS=(7 42 88 123 200 314 456 555 789 999)
HIDDEN_DIM=22
EPOCHS=11
SCRIPT="train_ablation.py"
WORKDIR="/data/gpfs/projects/punim2845/train_twolayers"   # where train_ablation.py lives
MAIL="wlin11965@student.unimelb.edu.au"
# ============================================================

for MT in "${MODEL_TYPES[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        echo "Submitting model_type=${MT}, seed=${SEED}..."

        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=ab_${MT}_s${SEED}
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=log_train_ab_${MT}_s${SEED}_%j.out
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=${MAIL}

module purge
module load Anaconda3/2022.10
eval "\$(conda shell.bash hook)"
conda activate nlp

echo "Job: model_type=${MT}, hidden_dim=${HIDDEN_DIM}, epochs=${EPOCHS}, seed=${SEED}"
echo "Started on \$(hostname) at \$(date)"
nvidia-smi

cd ${WORKDIR}

python -u ${SCRIPT} --model_type ${MT} --hidden_dim ${HIDDEN_DIM} --epochs ${EPOCHS} --seed ${SEED}

echo "Finished at \$(date)"
EOF

    done
done

echo "All jobs submitted! (${#MODEL_TYPES[@]} types × ${#SEEDS[@]} seeds = $(( ${#MODEL_TYPES[@]} * ${#SEEDS[@]} )) jobs)"
