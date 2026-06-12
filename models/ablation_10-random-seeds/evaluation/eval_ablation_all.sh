#!/bin/bash
# eval_ablation_all.sh — Submit ablation evaluation jobs for all model_type × seed combos.
# Same heredoc-per-job pattern as eval_twolayers_all.sh: bash this on the login node
# and all jobs are submitted to the scheduler.
#
# Usage:
#   bash eval_ablation_all.sh

# ============================================================
# CONFIGURATION  (edit here)
# ============================================================
MODEL_TYPES=(meaning sound)
# NOTE: all 10 seeds (matches the 20 train jobs). The full-model eval script only
# listed 7 seeds — do NOT copy that here, or 3 seeds would silently miss the 10-seed average.
SEEDS=(7 42 88 123 200 314 456 555 789 999)
HIDDEN_DIM=22
SCRIPT="evaluate_ablation.py"
WORK_DIR="/data/gpfs/projects/punim2845/train_twolayers"
MAIL="wlin11965@student.unimelb.edu.au"
# ============================================================

for MT in "${MODEL_TYPES[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        echo "Submitting eval model_type=${MT}, hidden_dim=${HIDDEN_DIM}, seed=${SEED}..."

        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=eval_ab_${MT}_s${SEED}
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=log_eval_ab_${MT}_s${SEED}_%j.out
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=${MAIL}

module purge
module load Anaconda3/2022.10
eval "\$(conda shell.bash hook)"
conda activate nlp

cd ${WORK_DIR}

echo "Eval ablation: model_type=${MT}, hidden_dim=${HIDDEN_DIM}, seed=${SEED}"
echo "Started on \$(hostname) at \$(date)"
nvidia-smi

python -u ${SCRIPT} --model_type ${MT} --hidden_dim ${HIDDEN_DIM} --seed ${SEED}

echo "Finished at \$(date)"
EOF

    done
done

echo "All jobs submitted! (${#MODEL_TYPES[@]} types × ${#SEEDS[@]} seeds = $(( ${#MODEL_TYPES[@]} * ${#SEEDS[@]} )) jobs)"
