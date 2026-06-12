#!/bin/bash
# eval_twolayers_all.sh — Submit evaluation jobs for all hidden dimensions × seeds
#
# Usage:
#   bash eval_twolayers_all.sh

HIDDEN_DIMS=(4 8 10 12 14 16 20 22 24 26 28 32 64 128 256)
SEEDS=(7 88 200 314 555 789 999)
SCRIPT="evaluate_twolayers.py"
WORK_DIR="/data/gpfs/projects/punim2845/train_twolayers"

for SEED in "${SEEDS[@]}"; do
    for DIM in "${HIDDEN_DIMS[@]}"; do
        echo "Submitting eval hidden_dim=${DIM}, seed=${SEED}..."

        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=eval_h${DIM}_s${SEED}_2L
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=log_eval_h${DIM}_s${SEED}_%j.out
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=wlin11965@student.unimelb.edu.au

module purge
module load Anaconda3/2022.10
eval "\$(conda shell.bash hook)"
conda activate nlp

cd ${WORK_DIR}

echo "Eval: hidden_dim=${DIM}, seed=${SEED}"
echo "Started on \$(hostname) at \$(date)"

python -u ${SCRIPT} --hidden_dim ${DIM} --seed ${SEED}

echo "Finished at \$(date)"
EOF

    done
done

echo "All jobs submitted! (${#HIDDEN_DIMS[@]} dims × ${#SEEDS[@]} seeds = $(( ${#HIDDEN_DIMS[@]} * ${#SEEDS[@]} )) jobs)"