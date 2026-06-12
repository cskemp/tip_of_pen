# analysis/

All statistical analyses for the OrthoNet project. The analyses fall into four categories: hyperparameter selection, mixed-effects sensitivity evaluation, error analysis, and crowdedness analysis.

## Folder Structure Overview

```
analysis/
│
│  ── Hyperparameter selection (partial correlation on validation set) ──
├── sensitivity_twolayers_random10/    ← Primary (manuscript)
├── sensitivity_onelayer_random10/     ← Appendix
├── sensitivity_twolayers_random3/     ← Historical
├── sensitivity_twolayers_random7/     ← Historical
├── sensitivity_onelayer_random3/      ← Historical
├── sensitivity_onelayer_random7/      ← Historical
│
│  ── Mixed-effects evaluation (glmer/lmer on test sets) ──
├── glmer_sensitivity_twolayers_averaged10seeds/    ← Primary (manuscript)
├── glmer_sensitivity_onelayer_averaged10seeds/     ← Appendix
├── glmer_sensitivity_twolayers_averaged3seeds/     ← Historical
├── glmer_sensitivity_onelayer_averaged3seeds/      ← Historical
├── glmer_sensitivity_twolayers/                    ← Historical (single-seed)
├── glmer_sensitivity_onelayer/                     ← Historical (single-seed)
│
│  ── Supplementary analyses ──
├── error_analysis/
└── crowdedness_analysis/
```

**For manuscript results, use only the folders marked "Primary" and "Appendix".** Historical folders are retained because some primary scripts reference their file paths.

---

## 1. Hyperparameter Selection (`sensitivity_*`)

**Purpose:** Select the optimal hidden dimension and training epoch using the Wang 1,400-character validation set (Wang Full minus Huang overlap). The selection criterion is the partial correlation between model entropy and writing latency, controlling for log character frequency.

**Primary folder:** `sensitivity_twolayers_random10/`

### Pipeline

| Script | Description |
|--------|-------------|
| `01_extract_wang_1400.py` | Extracts the 1,400-character validation set from Wang Full by excluding characters that overlap with Huang. |
| `02a_extract_entropy_wang1400_and_model_acc.py` | Reads checkpoint CSVs from `models/` and extracts entropy and accuracy for each character at each hidden dimension and epoch. |
| `02b_merge_covariates_wang1400.py` | Merges entropy with lexical covariates (log frequency) for partial correlation computation. |
| `03_sensitivity_heatmaps.py` | Computes partial correlations across the full hyperparameter grid and generates per-seed heat maps. |
| `04_averaged_partial_correlation_heatmap.py` | Averages partial correlations across 10 seeds and generates the averaged heat map. This is the figure used for hyperparameter selection. |
| `05_dotplot_optimal_cell.py` | Generates a dot plot showing the distribution of partial correlations across seeds at the optimal cell (hidden=22, epoch=11). Only in `random10` folders. |

### Key Outputs (in `output/`)

- `wang_1400_characters.csv` — The validation character set
- `wang_1400_entropy_all.csv` — Entropy for all characters across the full hyperparameter grid (large file, not tracked by Git)
- `wang_1400_entropy_with_covariates.csv` — Entropy merged with covariates (large file, not tracked by Git)
- `optimal_parameters.csv` — The selected optimal hyperparameters
- `heatmap_partial_corr_latency_wang1400_averaged.pdf` — The averaged heat map figure

### One-layer variant

`sensitivity_onelayer_random10/` follows the same pipeline for the one-layer architecture. Its optimal cell is at hidden=26, epoch=1 (reported in the appendix).

---

## 2. Mixed-Effects Evaluation (`glmer_sensitivity_*`)

**Purpose:** Evaluate model entropy as a predictor of human TOP rate and writing latency using mixed-effects models, across the full hyperparameter grid. This serves as a sensitivity analysis showing that the main result is robust across nearby hyperparameter settings.

**Primary folder:** `glmer_sensitivity_twolayers_averaged10seeds/`

### Pipeline

| Script | Description |
|--------|-------------|
| `01_extract_averaged_entropy.py` | Extracts entropy averaged across 10 seeds for each character at each hyperparameter setting, and merges it with trial-level data for both Huang and Wang Small test sets. |
| `02_sensitivity_glmer_averaged.R` | Fits `glmer` (TOP rate, binomial) and `lmer` (log writing latency) for every cell in the hyperparameter grid. Extracts the entropy coefficient (beta) from each model. Runs on HPC (`sapphire` partition) due to computational cost. |
| `03_glmer_sensitivity_averaged_heatmap.py` | Generates heat maps of the entropy beta coefficient across the hyperparameter grid, for each dataset (Huang, Wang Small) and dependent variable (TOP rate, writing latency). |
| `run_sensitivity_glmer_averaged.sh` | SLURM submission script for the R analysis. |

### Key Outputs (in `output/`)

- `huang_trials_averaged.csv` — Trial-level data with averaged entropy merged (not tracked by Git)
- `wang_small_trials_averaged.csv` — Same for Wang Small (not tracked by Git)
- `sensitivity_glmer_results_averaged.csv` — Beta coefficients for every hyperparameter cell (not tracked by Git)

### Key Outputs (in `heatmap/`)

- `heatmap_glmer_beta_top_huang_averaged.pdf` — Heat map: entropy beta for TOP rate, Huang
- `heatmap_glmer_beta_rt_huang_averaged.pdf` — Heat map: entropy beta for writing latency, Huang
- Same for Wang Small

### Historical variants

- `glmer_sensitivity_twolayers/` and `glmer_sensitivity_onelayer/` — Per-seed analyses (3 seeds: 42, 123, 456) without averaging. Superseded by the averaged versions.
- `*_averaged3seeds/` — Averaged over 3 seeds only. Superseded by the 10-seed versions.

---

## 3. Error Analysis (`error_analysis/`)

**Purpose:** Classify model errors into four quadrants based on whether the model's top prediction is semantically close and/or phonologically close to the target. Tests for a double dissociation on spelling regularity (Type 2 errors are less regular, Type 3 errors are more regular than the grand mean).

### Pipeline

| Script | Description |
|--------|-------------|
| `01_classify_and_rank.R` | Classifies each character into error quadrants using a median-split on semantic and phonological distance. Selects the top K=30 characters per quadrant via a "min rule" joint percentile score. Runs one-sample t-tests against the grand mean for regularity. |

### Outputs

- `classified_huang.csv` — Quadrant classification for Huang characters
- `classified_wang_small.csv` — Same for Wang Small
- `classified_wang_full.csv` — Same for Wang Full
- `log_01.txt` — Console log from the analysis

---

## 4. Crowdedness Analysis (`crowdedness_analysis/`)

**Purpose:** Compute an embedding-space density measure ("crowdedness") for each character and evaluate whether it predicts retrieval difficulty beyond entropy. The analysis shows that crowdedness alone has limited predictive power, demonstrating that entropy captures learning dynamics that static structural measures cannot.

### Pipeline

| Script | Description |
|--------|-------------|
| `01_extract_wang_1400.py` | Extracts the 1,400-character validation set. |
| `02_compute_type_frequency.py` | Computes type frequency (number of distinct words containing each character). |
| `03_compute_crowdedness.py` | Computes crowdedness as the distance-weighted density of neighboring characters in embedding space, across a range of lambda (decay rate) values. |
| `04_partial_correlation and_plot_lambda_sweep.py` | Computes the partial correlation between crowdedness and writing latency (controlling for log type frequency) across lambda values, and generates the lambda sweep plot. |
| `05_merge_crowdedness_typefreq.py` | Merges optimal-lambda crowdedness and type frequency into the trial-level data files. |

### Key Outputs (in `output/`)

- `crowdedness_all_lambdas.csv` — Crowdedness values across all lambda settings
- `crowdedness_optimal_lambda.csv` — Crowdedness at the selected optimal lambda
- `lambda_sensitivity_sweep.png` — The lambda sweep figure
- `type_frequency.csv` — Character-level type frequency

---

## Dependencies

- **Python:** NumPy, Pandas, Matplotlib, Seaborn, SciPy (for partial correlations)
- **R:** lme4, lmerTest, dplyr, tidyr, ggplot2 (see `renv.lock` in project root)
- **HPC:** The `glmer` sensitivity analyses are computationally expensive and designed to run on the Spartan cluster (`sapphire` partition for R jobs).