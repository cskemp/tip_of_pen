#!/bin/bash
# Submit complete candidate-logit extraction from existing checkpoints.
# Usage: bash extract_full_logits.sh 42     # Pilot, one seed
#        bash extract_full_logits.sh 7 88 123 200 314 456 555 789 999
#        bash extract_full_logits.sh        # All ten seeds, if none exist yet
set -euo pipefail

# ---- Configuration ---------------------------------------------------------
HIDDEN_DIM=22
EPOCH=11
SEEDS=(7 42 88 123 200 314 456 555 789 999)
PROJECT_DIR="/data/gpfs/projects/punim2845"
MODEL_ROOT="${PROJECT_DIR}/train_twolayers"
OUTPUT_DIR="${MODEL_ROOT}/full_logit"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="${SCRIPT_DIR}/extract_full_logits.py"
PARTITION="gpu-a100"
CPUS=4
MEMORY="32G"
WALL_TIME="04:00:00"
CONDA_MODULE="Anaconda3/2022.10"
CONDA_ENV="nlp"
MAIL_USER="wlin11965@student.unimelb.edu.au"

# ---- Preflight the whole request before submitting any jobs -----------------
if (( $# > 0 )); then SEEDS=("$@"); fi
[[ -f "$SCRIPT" ]] || { echo "Missing extractor: $SCRIPT" >&2; exit 1; }
declare -A SEEN=()
for NAME in word_centric_dict.json word_meaning_embeddings.pt word_pinyin_embeddings.pt; do
    [[ -f "${PROJECT_DIR}/${NAME}" ]] || { echo "Missing input: $NAME" >&2; exit 1; }
done
for SEED in "${SEEDS[@]}"; do
    [[ "$SEED" =~ ^(7|42|88|123|200|314|456|555|789|999)$ ]] || { echo "Invalid seed: $SEED" >&2; exit 1; }
    [[ -z "${SEEN[$SEED]:-}" ]] || { echo "Duplicate seed: $SEED" >&2; exit 1; }
    SEEN[$SEED]=1
    CHECKPOINT="${MODEL_ROOT}/CLD_twolayers_ep25_min1_lr4_hidden${HIDDEN_DIM}_normalized_seed${SEED}/CLD_twolayers_ep${EPOCH}_min1_hidden${HIDDEN_DIM}_seed${SEED}.pth"
    REFERENCE="${MODEL_ROOT}/evaluation/evaluation_CLD_twolayers_hidden${HIDDEN_DIM}_seed${SEED}.csv"
    FINAL="${OUTPUT_DIR}/logits_hidden${HIDDEN_DIM}_epoch${EPOCH}_seed${SEED}"
    [[ -f "$CHECKPOINT" && -f "$REFERENCE" ]] || { echo "Missing checkpoint or evaluation CSV for seed $SEED" >&2; exit 1; }
    [[ ! -e "${FINAL}.npz" && ! -e "${FINAL}.lock" ]] || { echo "Output or lock exists: $FINAL" >&2; exit 1; }
done

# ---- One independent compute job per seed ----------------------------------
for SEED in "${SEEDS[@]}"; do
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=logits_h${HIDDEN_DIM}_ep${EPOCH}_s${SEED}
#SBATCH --partition=${PARTITION}
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${CPUS}
#SBATCH --mem=${MEMORY}
#SBATCH --time=${WALL_TIME}
#SBATCH --output=${MODEL_ROOT}/log_full_logits_h${HIDDEN_DIM}_ep${EPOCH}_s${SEED}_%j.out
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=${MAIL_USER}
set -euo pipefail
module purge
module load ${CONDA_MODULE}
eval "\$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"
cd "${MODEL_ROOT}"
python -u "${SCRIPT}" --hidden_dim ${HIDDEN_DIM} --epoch ${EPOCH} --seed ${SEED} \
  --project_dir "${PROJECT_DIR}" --model_root "${MODEL_ROOT}" --output_dir "${OUTPUT_DIR}"
EOF
done
echo "Submitted ${#SEEDS[@]} full-logit extraction jobs."
