# models/

Model training, evaluation, and checkpoint files for OrthoNet. Each subfolder corresponds to a model variant (architecture and number of random seeds). The final results in the manuscript use the **10-random-seeds** versions.

## Folder Structure

```
models/
├── twolayers_10-random-seeds/    # Primary model (manuscript main text)
├── twolayers_3-random-seeds/     # Historical iteration
├── twolayers_7-random-seeds/     # Historical iteration
├── onelayer_10-random-seeds/     # Appendix model (one hidden layer)
├── onelayer_3-random-seeds/      # Historical iteration
├── onelayer_7-random-seeds/      # Historical iteration
└── ablation_10-random-seeds/     # Ablation: meaning-only and sound-only
```

## Model Variants

| Folder | Architecture | Seeds | Role |
|--------|-------------|-------|------|
| `twolayers_10-random-seeds` | Two hidden layers | 10 | **Primary.** Results reported in the main text. |
| `onelayer_10-random-seeds` | One hidden layer | 10 | **Appendix.** One-layer comparison; peaks at epoch 1, indicating it does not capture a genuine learning effect. |
| `ablation_10-random-seeds` | Two hidden layers, single input channel | 10 | **Ablation.** Meaning-only (sound input zeroed) and sound-only (meaning input zeroed). |
| `*_3-random-seeds` | Same as above | 3 (seeds 42, 123, 456) | Historical. Early iterations retained because some 10-seed scripts reference these paths. |
| `*_7-random-seeds` | Same as above | 7 (seeds 7, 88, 200, 314, 555, 789, 999) | Historical. Intermediate iterations. |

All 10 seeds: 7, 42, 88, 123, 200, 314, 456, 555, 789, 999.

## Subfolder Contents

Each model variant folder contains up to three subfolders:

### training/

- `train_twolayers.py` / `train_onelayer.py` / `train_ablation.py` — PyTorch training script. Reads embeddings from `data/embeddings/` and the word dictionary from `data/processed/word_centric_dict.json`. Trains the model for multiple epochs across a grid of hidden dimensions, saving per-epoch evaluation results to checkpoint CSVs.
- `train_twolayers_all.sh` / `train_onelayer_all.sh` / `submit_ablation.sh` — SLURM shell scripts for submitting training jobs to the HPC cluster (Spartan, `gpu-a100` partition). Each script loops over seed values and submits one job per seed.

### evaluation/

- `evaluate_twolayers.py` / `evaluate_onelayer.py` / `evaluate_ablation.py` — Evaluation script. Loads trained model weights from checkpoints and computes the softmax output distribution for every character in every word of the CLD. Saves per-character, per-epoch entropy and accuracy to CSV.
- `eval_twolayers_all.sh` / `eval_onelayer_all.sh` / `eval_ablation_all.sh` — SLURM shell scripts for evaluation jobs.

### checkpoint/

**Not tracked by Git** (~129 GB total). Contains evaluation output CSVs produced by the evaluation scripts.

**File naming convention:** `evaluation_CLD_{architecture}_hidden{dim}_seed{seed}.csv`

Example: `evaluation_CLD_twolayers_hidden22_seed42.csv`

**Hyperparameter grid explored:**
- Hidden dimensions: 4, 8, 10, 12, 14, 16, 20, 22, 24, 26, 28, 32, 64, 128, 256
- Each file contains results across all training epochs

For ablation models, the naming is: `evaluation_CLD_{meaning|sound}_hidden22_seed{seed}.csv` (only hidden=22 is trained, matching the optimal primary model).

**Checkpoint CSV columns** (each row = one character at one epoch):
- Character identifier
- Training epoch
- Model accuracy (whether the target character received the highest softmax probability)
- Shannon entropy over the output distribution
- Additional diagnostic columns (e.g., top-k predictions)

## How to Reproduce

### 1. Train the models

```bash
cd models/twolayers_10-random-seeds/training/
# Edit the .sh script if your cluster uses different partitions/modules
sbatch train_twolayers_all.sh
```

This submits 10 jobs (one per seed), each training across all hidden dimensions and epochs. Training time depends on the GPU; on A100 GPUs each seed takes approximately a few hours.

### 2. Evaluate the models

```bash
cd models/twolayers_10-random-seeds/evaluation/
sbatch eval_twolayers_all.sh
```

This produces the checkpoint CSVs that are consumed by the analysis pipeline (Stage 3).

### 3. For ablation

```bash
cd models/ablation_10-random-seeds/training/
sbatch submit_ablation.sh

cd models/ablation_10-random-seeds/evaluation/
sbatch eval_ablation_all.sh
```

After evaluation, run `preprocessing/after_training/average_ablation_entropy.py` to produce the averaged entropy files in `data/ablation/`.

## Notes

- The `10-random-seeds` folders may not contain their own copies of training/evaluation scripts if they reuse scripts from the `3-random-seeds` or `7-random-seeds` folders. Check those folders for the source scripts.
- All scripts use `pyprojroot.here()` for file path resolution, so they should be run from the project root directory.
- Model weights (`.pt` files) are not saved by default; only the evaluation CSVs are retained. To obtain model weights, modify the training script to include `torch.save()` calls.