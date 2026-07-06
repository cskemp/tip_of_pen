# OrthoNet: A Neural Network Model of Orthographic Retrieval Difficulty in Chinese Handwriting

This repository contains code, data, and analysis scripts for the OrthoNet project, which develops a feed-forward neural network to model orthographic retrieval difficulty in Chinese character handwriting. The model maps semantic and phonological representations onto character outputs, and uses Shannon entropy over the output distribution as a graded measure of retrieval difficulty. Model predictions are evaluated against human tip-of-the-pen (TOP) rates and writing latencies from dictation experiments.

## Model Overview

OrthoNet is a feed-forward neural network with two hidden layers (22 units each). The model takes distributed inputs (768-dimensional Chinese RoBERTa semantic embeddings and 768-dimensional pinyin phonological embeddings) and produces a softmax distribution over ~4,677 Chinese characters. The model is trained on the Chinese Lexical Database (~40,000 words, ~106,844 token instances), with each word presented proportionally to its corpus frequency.

Shannon entropy over the output distribution at test time serves as the model's measure of retrieval difficulty. Higher entropy indicates greater uncertainty about which character to produce, reflecting both weak target activation and strong competitor interference.

**Optimal hyperparameters (selected via validation):** hidden dimension = 22, training epoch = 11, averaged over 10 random seeds.

## Human Behavioral Datasets

Model predictions are evaluated against three datasets:

- **Huang et al. (2021):** ~200 characters, 64 participants. Primary test set. TOP is measured via self-report before answer exposure, providing a cleaner measurement.
- **Wang et al. (2020) "Wang Small":** ~200-character subset, ~25 participants per character. Secondary test set.
- **Wang et al. (2020) "Wang Full":** ~1,600 characters. Reported for completeness; contains the characters used for hyperparameter selection, so the 200-character out-of-sample evaluations constitute the fair test.

Hyperparameters were selected using a **validation set** of ~1,400 Wang characters (excluding Huang overlap), based on partial correlation between model entropy and writing latency.

## Repository Structure

```
tip_of_the_pen/
├── data/                          # All data files
│   ├── raw/                       # Original datasets (CLD, Huang 2021, Wang 2020, SUBTLEX-CH)
│   ├── processed/                 # Cleaned trial-level data and word dictionaries
│   ├── embeddings/                # Pre-trained embeddings (.pt files; not tracked, regenerable)
│   └── ablation/                  # Averaged ablation entropy (full, meaning-only, sound-only)
│
├── preprocessing/                 # Data preparation pipeline
│   ├── before_training/           # Scripts 01–06: corpus extraction → embeddings → trial preparation
│   └── after_training/            # Post-training entropy averaging for ablation models
│
├── models/                        # Model training and evaluation
│   ├── twolayers_10-random-seeds/ # Primary: two-layer model, 10 seeds (training + evaluation scripts)
│   ├── onelayer_10-random-seeds/  # Appendix: one-layer model, 10 seeds
│   ├── ablation_10-random-seeds/  # Ablation: meaning-only and sound-only variants
│   ├── *_3-random-seeds/          # Historical: early iterations with 3 seeds
│   └── *_7-random-seeds/          # Historical: intermediate iterations with 7 seeds
│
├── analysis/                      # All statistical analyses
│   ├── sensitivity_twolayers_random10/   # Hyperparameter selection (primary)
│   ├── sensitivity_onelayer_random10/    # Hyperparameter selection (appendix)
│   ├── glmer_sensitivity_twolayers_averaged10seeds/  # Mixed-effects sensitivity (primary)
│   ├── glmer_sensitivity_onelayer_averaged10seeds/   # Mixed-effects sensitivity (appendix)
│   ├── error_analysis/            # Error classification and quadrant analysis
│   ├── crowdedness_analysis/      # Embedding-space density analysis
│   ├── sensitivity_*_random3/     # Historical: early iterations with 3 seeds
│   ├── sensitivity_*_random7/     # Historical: intermediate iterations with 7 seeds
│   └── glmer_sensitivity_*_averaged3seeds/  # Historical: early averaged analyses
│
├── manuscript/                    # Figures and tables for the manuscript
│   ├── figures/                   # Figure generation scripts and outputs
│   └── tables/                    # Table generation scripts (.R) and outputs (.tex)
│
├── .gitignore
├── .Rprofile
├── renv.lock                      # R package versions (renv lockfile)
└── README.md
```

**Note on historical folders:** Folders marked "Historical" (`*_3-random-seeds`, `*_7-random-seeds`, `*_averaged3seeds`) contain earlier iterations of the analysis pipeline. The final results reported in the manuscript use the **10-random-seeds** versions. These earlier versions are retained because some 10-seed scripts reference their file paths.

## Reproducing the Results

The pipeline has four stages. Each stage depends on the outputs of the previous one.

### Stage 1: Data Preprocessing

Run the scripts in `preprocessing/before_training/` in numbered order (01–06). These extract tokens from the Chinese Lexical Database, build the word dictionary, generate semantic and phonological embeddings, and prepare trial-level data for the Huang and Wang datasets.

**Requirements:** Python 3, PyTorch, Transformers (for Chinese RoBERTa and ChineseBERT pinyin embeddings).

### Stage 2: Model Training and Evaluation

Training and evaluation scripts are in `models/`. Each subfolder contains `training/` and `evaluation/` directories with Python scripts and SLURM shell scripts (`.sh`) for HPC submission. For the primary results, use `models/twolayers_10-random-seeds/`.

Training produces checkpoint CSV files (~129 GB total across all configurations) that record per-epoch, per-character output distributions. These are **not tracked by Git** due to their size but can be regenerated by running the training scripts.

**Requirements:** Python 3, PyTorch, access to a GPU cluster (training was run on the University of Melbourne's Spartan HPC, `gpu-a100` partition).

### Stage 3: Analysis

Analysis scripts are in `analysis/`. Each subfolder contains numbered Python and R scripts.

- **Hyperparameter selection** (`sensitivity_twolayers_random10/`): Extracts entropy from checkpoints, computes partial correlations with writing latency on the 1,400-character validation set, and produces heat maps.
- **Mixed-effects evaluation** (`glmer_sensitivity_twolayers_averaged10seeds/`): Runs `glmer` (TOP rate) and `lmer` (log writing latency) models with entropy as a predictor alongside lexical covariates.
- **Error analysis** (`error_analysis/`): Classifies model errors into quadrants and tests for regularity dissociations.
- **Crowdedness analysis** (`crowdedness_analysis/`): Computes embedding-space density and evaluates it via likelihood ratio tests.
- **Ablation averaging** (`preprocessing/after_training/`): Averages entropy across seeds for full, meaning-only, and sound-only models.

**Requirements:** Python 3 (NumPy, Pandas, Matplotlib, Seaborn); R (lme4, lmerTest). R package versions are recorded in `renv.lock`.

### Stage 4: Manuscript Figures and Tables

Scripts in `manuscript/figures/` and `manuscript/tables/` generate the final figures (PDF) and tables (LaTeX `.tex`) from the processed data and analysis outputs.

## Files Not Tracked by Git

The following large files are excluded from the repository via `.gitignore` and can be regenerated by running the pipeline:

| Path | Size | Regenerated by |
|------|------|----------------|
| `models/*/checkpoint/*.csv` | ~129 GB | Training scripts in `models/*/training/` |
| `data/embeddings/*.pt` | ~969 MB | `preprocessing/before_training/03_get_meaning_embeddings.py` and `04_get_pinyin_embeddings.py` |
| `analysis/**/output/*.csv` | ~3.6 GB | Analysis scripts in each `analysis/` subfolder |

## Software Versions

- **Python:** 3.x with PyTorch, Transformers, NumPy, Pandas, Matplotlib, Seaborn (see `requirements.txt`)
- **R:** See `renv.lock` for exact package versions (key packages: lme4, lmerTest) 
- **HPC:** SLURM job scheduler (scripts written for University of Melbourne Spartan cluster)
