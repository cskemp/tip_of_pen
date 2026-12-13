#!/bin/bash
# Submit one CPU job to process all ten full-logit NPZs into two CSVs.
# Usage: bash compute_logit_measures.sh
set -euo pipefail

# ---- Configuration ---------------------------------------------------------
MODEL_ROOT="/data/gpfs/projects/punim2845/train_twolayers"
INPUT_DIR="${MODEL_ROOT}/full_logit"
OUTPUT_DIR="${MODEL_ROOT}/logit_measures"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="${SCRIPT_DIR}/compute_logit_measures.py"
HIDDEN_DIM=22
EPOCH=11
SEEDS=(7 42 88 123 200 314 456 555 789 999)
# Leave empty to use the cluster's default CPU partition; set if required.
PARTITION=""
CPUS=4
MEMORY="32G"
WALL_TIME="04:00:00"
CONDA_MODULE="Anaconda3/2022.10"
CONDA_ENV="nlp"
MAIL_USER="wlin11965@student.unimelb.edu.au"

# ---- Preflight all inputs; request no GPU -----------------------------------
[[ $# -eq 0 ]] || { echo "Usage: bash compute_logit_measures.sh" >&2; exit 1; }
[[ -f "$SCRIPT" ]] || { echo "Missing script: $SCRIPT" >&2; exit 1; }
[[ ! -e "$OUTPUT_DIR" && ! -e "${MODEL_ROOT}/.logit_measures.lock" ]] || {
    echo "Output directory or processing lock already exists: $OUTPUT_DIR" >&2; exit 1;
}
for SEED in "${SEEDS[@]}"; do
    FILE="${INPUT_DIR}/logits_hidden${HIDDEN_DIM}_epoch${EPOCH}_seed${SEED}.npz"
    [[ -f "$FILE" ]] || { echo "Missing NPZ: $FILE" >&2; exit 1; }
done
PARTITION_ARGS=()
if [[ -n "$PARTITION" ]]; then PARTITION_ARGS=(--partition="$PARTITION"); fi

# ---- One job computes all seeds and validates the saved CSVs ----------------
sbatch "${PARTITION_ARGS[@]}" <<EOF
#!/bin/bash
#SBATCH --job-name=logit_measures_h${HIDDEN_DIM}_ep${EPOCH}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${CPUS}
#SBATCH --mem=${MEMORY}
#SBATCH --time=${WALL_TIME}
#SBATCH --output=${MODEL_ROOT}/log_logit_measures_%j.out
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=${MAIL_USER}
set -euo pipefail
module purge
module load ${CONDA_MODULE}
eval "\$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"
export OMP_NUM_THREADS=${CPUS}
export OPENBLAS_NUM_THREADS=${CPUS}
cd "${MODEL_ROOT}"
python -u "${SCRIPT}" --input_dir "${INPUT_DIR}" --output_dir "${OUTPUT_DIR}"
EOF
