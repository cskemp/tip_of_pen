#!/bin/bash
# Submit complete two-hidden-layer evaluation, including target logits.
#
# Usage:
#   bash eval_twolayers_all.sh
#   bash eval_twolayers_all.sh 22   # Only hidden22, all 25 epochs and 10 seeds

set -eo pipefail

# ---- Configuration ---------------------------------------------------------
HIDDEN_DIMS=(4 8 10 12 14 16 20 22 24 26 28 32 64 128 256)
SEEDS=(7 42 88 123 200 314 456 555 789 999)
PROJECT_DIR="/data/gpfs/projects/punim2845"
WORK_DIR="${PROJECT_DIR}/train_twolayers"
# Keep one copy of the shared evaluator alongside this submission script.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="${SCRIPT_DIR}/evaluate_twolayers.py"
PARTITION="gpu-a100"
CPUS=4
MEMORY="32G"
WALL_TIME="04:00:00"
CONDA_MODULE="Anaconda3/2022.10"
CONDA_ENV="nlp"
MAIL_USER="wlin11965@student.unimelb.edu.au"

# Optional positional arguments restrict dimensions without changing defaults.
if (( $# > 0 )); then
    HIDDEN_DIMS=("$@")
fi
for DIM in "${HIDDEN_DIMS[@]}"; do
    if [[ ! "$DIM" =~ ^[1-9][0-9]*$ ]]; then
        echo "Invalid hidden dimension: ${DIM}" >&2
        exit 1
    fi
done
if [[ ! -f "$SCRIPT" ]]; then
    echo "Missing evaluator: ${SCRIPT}" >&2
    exit 1
fi
if [[ ! -d "$WORK_DIR" ]]; then
    echo "Missing model directory: ${WORK_DIR}" >&2
    exit 1
fi

# ---- Submit every seed from the unified checkpoint collection ---------------
for SEED in "${SEEDS[@]}"; do
    for DIM in "${HIDDEN_DIMS[@]}"; do
        echo "Submitting eval hidden_dim=${DIM}, seed=${SEED}..."

        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=eval_h${DIM}_s${SEED}_2L
#SBATCH --partition=${PARTITION}
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${CPUS}
#SBATCH --mem=${MEMORY}
#SBATCH --time=${WALL_TIME}
#SBATCH --output=${WORK_DIR}/log_eval_h${DIM}_s${SEED}_%j.out
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=${MAIL_USER}

set -eo pipefail
module purge
module load ${CONDA_MODULE}
eval "\$(conda shell.bash hook)"
conda activate ${CONDA_ENV}

cd ${WORK_DIR}

echo "Eval: hidden_dim=${DIM}, seed=${SEED}"
echo "Started on \$(hostname) at \$(date)"

python -u "${SCRIPT}" --hidden_dim ${DIM} --seed ${SEED} --model_root "${WORK_DIR}"

echo "Finished at \$(date)"
EOF

    done
done

echo "All jobs submitted! (${#HIDDEN_DIMS[@]} dims × ${#SEEDS[@]} seeds = $(( ${#HIDDEN_DIMS[@]} * ${#SEEDS[@]} )) jobs)"
