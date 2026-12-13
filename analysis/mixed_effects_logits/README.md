# Context-matched target support and retrieval difficulty

## Seed-standardized three-measure workflow

This independent workflow uses the three measures defined for the descriptive
plots. It preserves all older raw-logit scripts, results and manuscript tables.
Run the following yourself from the repository root, in order:

```powershell
python -X utf8 preprocessing/after_training/merge_logit_measures.py
Rscript --vanilla analysis/mixed_effects_logits/02_fit_standardized_measures.R
```

Review the preparation coverage and missing-item records before fitting. Python
requires NumPy and pandas. R requires `here`, `lme4`, `lmerTest`, `dplyr` and
`performance`; missing dependencies stop the script without installation. Each
script has a Configuration section.

### LaTeX table from completed standardized-measure results

After fitting and checking the diagnostics, run:

```powershell
Rscript --vanilla manuscript/tables/tab_mixed_effects_logit_measures.R
```

This requires only `here` and reads `coefficients.csv`, `model_summary.csv`,
`model_comparisons.csv` and `completed_run.txt` from `output_standardized_measures/`.
It never fits models or changes analysis outputs. The generated
`manuscript/tables/tab_mixed_effects_logit_measures.tex` is a standalone `tabular`
requiring `booktabs`; upload it to Overleaf and include it with
`\input{tables/tab_mixed_effects_logit_measures}` inside the manuscript's table
wrapper. Captions, labels and any scaling remain in the manuscript.

The two coefficient panels display target minus mean(non-target logits) and
target minus max(non-target logits), using explicit raw-quantity formulas.
The target-only model and its Base comparison are omitted from the table;
their fitted results remain in the analysis outputs. Standardization
and aggregation are documented below rather than printed as small-text table
rows. Each panel displays all covariates and its added measure;
Base coefficients are omitted. Two comparison panels report the corresponding
Base-versus-extension LRT and delta marginal R2. Huang, Wang Small and Wang Full
each have TOP and latency columns. Beta, SE and z/t use two decimals; R2 and p use
three. Values of p below .001 use a threshold label; p below .05 is bold according
to the unrounded value. Negative delta R2 is retained, including a negative zero
when display rounding makes a small negative difference appear as `-0.000`.

Before writing, the script checks the common completed run, the full 24-model /
186-coefficient / 18-comparison grid, finite coefficients, common sample counts,
1-df comparisons and delta R2 with absolute tolerance. Unavailable R2 stays `NA`
and diagnostic flags produce warnings. Missing dependencies are not installed.
Saved-result validation and formatting checks can be run without fitting:

```powershell
Rscript --vanilla analysis/mixed_effects_logits/tests/test_logit_measure_table.R
```

Local generation on 2026-10-18 checked run `20261018T144933.499758`: all 24 models
report convergence, no singularity, and normal R2 diagnostics without fit/R2
warnings. All six historical Base audits report identical coefficients and
likelihood. Table row widths, coefficient cells and LRT/delta cells were checked.
Final page layout in Overleaf remains to be checked separately.

### Canonical sources and measure construction

Preparation reads `data/logit_measures/character_word_measures.csv` for the existing
`deficit_measure` and `blocking_measure`, and
`data/logit_measures/position_metrics_by_seed.csv` for raw target logits. It does
not import plotting scripts, read the Wang-specific plotting output, reload
checkpoints, or infer/train the network.

The three measure definitions are:

| Column | Raw quantity before seed-wise standardization |
|---|---|
| `target_logit_measure` | Target logit |
| `deficit_measure` | Target minus mean(non-target logits), excluding target |
| `blocking_measure` | Target minus max(non-target logits), excluding target |

For the added target-only measure, separately z-score all 106,844 original
positions in each seed using sample SD (`ddof=1`). Average repeated positions
within the same Character-Word and seed, then equally average the ten seeds.
Use hidden22, epoch11, seeds 7/42/88/123/200/314/456/555/789/999. Do not standardize
again after averaging or restrict the normalization population to human items.
The prepared relative measures are not replaced: their values are independently
reproduced from the position-level z-score columns within tolerance, and the
existing summary values are retained. Checks cover row identities, target-column
mapping, finite values, normalization, context keys, seed and position coverage.

Left-join all three measures to the three canonical
`data/processed/*_trials_with_entropy.csv` files on **Character and Word**. Original
fields, missing values, numeric spellings and trial order are retained; only the
three measure columns are appended. The entropy column is retained for coverage
validation and never enters the new models. Expected matched context counts are
200/200/1592. Wang Full retains its 1600 original items, leaving the eight absent
experimental contexts missing in all three new columns, without substitution.

Preparation outputs three new `data/processed/*_trials_with_logit_measures.csv`
files. It completes all merging/serialization checks before replacing any new
trial files. Rereads verify original fields and new numeric values. The old
`*_trials_with_logits.csv` and canonical inputs remain unchanged.

### Models and common samples

For each of Huang, Wang Small and Wang Full, and each of TOP and latency, fit:

- `base`: six lexical covariates;
- `target_logit_measure`: Base + centered `target_logit_measure`;
- `deficit_measure`: Base + centered `deficit_measure`;
- `blocking_measure`: Base + centered `blocking_measure`.

This gives **24 models and 18 separate 1-df Base-versus-extension LRTs**. The
three measures are never jointly entered. Entropy and type frequency are not
additional predictors. The six Base slopes are log frequency, AoA, context
familiarity, radical order, spelling regularity and strokes, with subject and
item random intercepts.

TOP uses eligible trials and trial-level `top_binary` in a binomial-logit GLMM,
not an item-level TOP rate. Latency uses `rt_eligible`, RT <= 10000 ms and `log_rt`
in an ML LMM (`REML=FALSE`). Eligibility/cutoff filtering precedes mean-centering,
which precedes common complete-case filtering, preserving the historical order.
All three new measures are mean-centered only: no further division by SD. Their
units remain averaged within-seed z-score units, not the SD of the final predictor
in a particular human sample. Radical order retains +0.5/-0.5 coding, and the
optimizer remains bobyqa with maxfun 200000.

Each dataset/outcome uses one common sample for all four models, checked against
the saved original source row identities. Refit Base on that sample; do not use a
historical model as the LRT comparator. Historical Base RDS files from
`analysis/mixed_effects_entropy/output/` are read only for sample, design matrix,
formula/family/estimation, coefficient and likelihood checks. Differences are
flagged for review, not silently corrected by changing the model. Each extension
is tested against the new Base. These comparisons do not measure independent
contributions of the three predictors or establish which mechanism is stronger.

### New output directory and provenance

All new analysis records are under
`analysis/mixed_effects_logits/output_standardized_measures/`.

| Location/file | Contents |
|---|---|
| `preprocessing/coverage.csv`, `missing_items.csv` | Item/trial matching coverage and explicit missing Character-Word contexts |
| `preprocessing/run_metadata.json` | Source SHA-256 hashes, definitions, target normalization statistics, aggregation, output hashes and run id |
| `preprocessing/output_manifest.csv`, `completed_run.txt` | Three prepared trial files with MD5/SHA-256 and one completed preparation id |
| `<dataset>_<dv>_<model>.rds` | 24 models, saved immediately after each fit |
| `coefficients.csv` | Expected 186 rows, including Base covariates: estimates, SE, z/t, p and latency df |
| `model_summary.csv` | 24 rows: counts, likelihood, AIC/BIC, marginal/conditional R2, convergence and singularity |
| `model_comparisons.csv` | 18 1-df LRTs, sample counts and delta marginal R2 |
| `random_effects.csv`, `base_model_audit.csv`, `sample_rows.csv` | Variances, six historical Base checks and exact source rows |
| `diagnostics.log` | Fit, R2, comparison warnings/messages/errors and preparation run id |
| `input_manifest.csv`, `session_info.txt`, `completed_run.txt` | Fit input MD5s, runtime/package versions and successful analysis run id |

The R script first verifies the completed preparation manifest, trial paths and
file MD5s. It then verifies the original trial columns against canonical inputs.
Partial preparation or modified trial files are rejected. Input stability is
checked again after fitting. Model RDS files survive a later failure, but the
successful fit marker is written only after all summaries finish. Rerunning
refits all 24 models and replaces only this new workflow's outputs; it does not
resume saved RDS files. A failed rerun invalidates its completion marker.

R2 uses `performance::r2_nakagawa()` point estimates, with the existing theoretical
binomial variance convention and no bootstrap. Failed R2 stays NA with diagnostics.
Delta marginal R2 is extension minus Base and may be negative. Inspect warning,
convergence and singularity records before interpreting coefficient/LRT results.

### Verification status and synthetic tests

Implementation checks only: Python AST and R parsing, four Python fixture tests,
and R synthetic filtering, mean-centering, 24/18 specification, canonical identity
and preparation-manifest checks. No research data were merged, no formal trial
files or fitting results were generated, and no mixed models were fitted here.

```powershell
python -m unittest discover -s analysis/mixed_effects_logits/tests -p "test_*.py" -v
Rscript --vanilla analysis/mixed_effects_logits/tests/test_standardized_preparation.R
```

Tests use temporary synthetic files. Local R tests used the existing R 4.4 user
library explicitly because the sandbox's default library path omitted it. Startup
locale warnings and lme4/Matrix/lmerTest build-version warnings (4.4.3 vs runtime
4.4.1) were retained; the synthetic checks passed. No packages were installed.
Use your configured R library when running, and review runtime diagnostics.

After your run, inspect matching coverage, preparation/fit completion ids, sample
counts, all six historical Base audits, all 24 fit/R2 diagnostics and all 18 LRTs.
Only then interpret results or prepare tables. No manuscript or response edits
are implied by preparing these scripts.

## Earlier raw-logit workflow

This workflow merges raw OrthoNet target and strongest non-target logits into
human trials, then evaluates their association with TOP occurrence and log writing
latency in Huang, Wang Small, and Wang Full. The signed gap is target minus the
strongest non-target logit. It is not the top-one minus top-two gap when the target
is not top one. Negative gaps and incorrect model predictions are retained.

## Run from the repository root

Run these steps yourself, in order:

```powershell
python -X utf8 preprocessing/after_training/merge_target_logits.py
Rscript --vanilla analysis/mixed_effects_logits/01_fit_models.R
Rscript --vanilla manuscript/tables/tab_mixed_effects_logits.R
```

Inspect the preparation audit after step 1 and fitting diagnostics after step 2
before generating or using the table. Python requires `numpy` and `pandas`. Model
fitting requires R packages `here`, `lme4`, `lmerTest`, `dplyr`, and `performance`;
the table script requires only `here`. Missing packages produce an error and are
never installed automatically. Each script has a Configuration section.

## Data and aggregation

The preparation script reads the ten full-model evaluation CSVs directly from
`models/twolayers_10-random-seeds/checkpoint/`. Defaults are hidden dimension 22,
epoch 11, and seeds 7/42/88/123/200/314/456/555/789/999. It does not read exploratory
analysis outputs, train a network, or run network inference.

Within each position, `target_logit` is `Target Logit`. If `Top1 Char` is the
target, `max_non_target_logit` is `Top2 Logit`; otherwise it is `Top1 Logit`.
`logit_gap` is their signed difference. Average repeated positions within each
Character–Word and seed, then average the ten seeds equally. Do not average a
character across other word contexts or weight these means by human trial counts
or corpus frequency.

Left-join the three metrics into `data/processed/*_trials_with_entropy.csv` using
Character and Word. The outputs are `huang_trials_with_logits.csv`,
`wang_small_trials_with_logits.csv`, and `wang_full_trials_with_logits.csv`, all
under `data/processed/`. Existing fields are read as text so their numeric spelling,
blank values, order, and precision survive CSV rewriting. The existing entropy
column remains available for validation, but is never an additional model term.

Evaluation entropy is independently averaged and compared with canonical entropy
to verify that logit extraction uses the same model and contexts. Expected matching
coverage is 200/200/1592 items. Wang Full retains its 1600 original items, with all
three logit metrics missing for the 8 absent experimental contexts. These rows
are kept in the CSV and excluded from fitting; no other contexts are substituted.
All preparation checks finish before any of the three output CSVs are written.

Preparation records are written under `output/preprocessing/`:

| File | Contents |
|---|---|
| `item_logits.csv` | Context-level seed means, re-extracted entropy, seed and position counts |
| `item_logits_by_seed.csv` | Within-seed position means and counts |
| `coverage.csv` | Total/matched/missing item and trial counts for each dataset |
| `missing_items.csv` | Explicit absent Character–Word pairs |
| `run_metadata.json` | Configuration, aggregation definition, input/output SHA-256 hashes |

## Statistical specifications

For each dataset and outcome, fit three models on one common complete-case
sample: Base, Base + target logit, and Base + logit gap. Neither entropy,
non-target logit alone, nor type frequency is added. The six Base predictors are
log frequency, age of acquisition, context familiarity, phonetic radical order,
spelling regularity, and number of strokes. All models have participant and item
random intercepts.

- TOP uses `top_eligible` trials, `top_binary`, and a binomial-logit GLMM.
- Latency uses `rt_eligible` trials with RT <= 10000 ms, `log_rt`, and an ML LMM
  (`REML = FALSE`).
- Continuous predictors are centered after outcome eligibility/cutoff filtering,
  before complete-case filtering, exactly as in the entropy analysis. Logits are
  only mean-centered: no division by SD or target height, and no normalization.
- Radical order uses the existing +0.5/-0.5 contrast. The optimizer is bobyqa with
  maxfun 200000, matching the previous analysis.
- Each extension is compared separately to the newly fitted Base by a 1-df LRT.
  Model-frame row identities must match the prepared sample exactly.
- Marginal and conditional R² use `performance::r2_nakagawa()` point estimates,
  with its default theoretical binomial variance convention. No bootstrap is
  performed. Failed R² remains NA with diagnostics; the model is not replaced.
  Δ marginal R² is extension minus Base and is allowed to be negative.

The new trial files are checked against canonical columns and ordered values.
Existing Base RDS files from `analysis/mixed_effects_entropy/output/` are only
read for comparison, never overwritten or used as the new LRT comparator.
`base_model_audit.csv` compares ordered responses/group identities, Base design
matrices, formula/family/estimation, coefficients, and likelihood. The audit flags
differences above the configured tolerance for review rather than changing the
model specification. An unavailable old Base produces a warning; the new Base is
still fitted. Trial source row numbers for the new fits are saved explicitly.

## Fitting outputs and table

All fitted results go to `output/`:

| File | Contents |
|---|---|
| `coefficients.csv` | 138 coefficient rows: beta, SE, z/t, p, and latency denominator df |
| `model_summary.csv` | 18 models: counts, likelihood, AIC/BIC, R², convergence and singularity |
| `model_comparisons.csv` | 12 separate 1-df LRTs and marginal R² changes |
| `random_effects.csv` | Random-intercept variance/SD and latency residual variance/SD |
| `base_model_audit.csv` | Six new-versus-historical Base checks |
| `sample_rows.csv` | Dataset/outcome, original row number, participant, item, character, word |
| `<dataset>_<dv>_<model>.rds` | 18 fitted models, each saved immediately after fitting |
| `diagnostics.log` | Fit, R² and LRT warnings/messages/errors |
| `input_manifest.csv`, `session_info.txt` | Input MD5s, run identifier, package/runtime versions |
| `completed_run.txt` | Successful run identifier, written only after all summaries finish |

Dataset keys are `huang`, `wang_small`, `wang_full`; outcomes are `top`, `rt`;
models are `base`, `target_logit`, `logit_gap`. Summaries share a run identifier.
Rerunning refits all 18 models and replaces these new outputs; it does not resume
from saved RDS files. Completed RDS files survive later failures, but CSV summaries
are published only after all model groups finish. A new run removes the completion
marker, so the table cannot accept old summaries after a failed partial rerun.

The table script reads saved CSV summaries only. It validates 18 models, 12
comparisons, expected terms, sample counts, R² differences, run identity and the
completion marker. It generates `manuscript/tables/tab_mixed_effects_logits.tex`
with two coefficient panels (Base + target logit; Base + logit gap), each including
marginal R², followed by the two comparisons (Δ marginal R², χ²(1), p). Base
coefficients are intentionally omitted. It uses the existing six-column-group
layout and formatting: beta/SE/statistics to 2 decimals; R² and p to 3; p < .001
and bold p < .05. NA R² values remain explicit, with warnings.

The exported artifact is only a `tabular` environment requiring booktabs. Captions,
labels, font sizing and float wrappers belong in the manuscript. Re-run only the
table script for presentation changes; it never fits models.

## Verification status and checks after your run

The implementation has been checked using Python AST parsing and R parsing only.
Data extraction, fitting, numerical comparisons, and LaTeX rendering have **not**
been executed; no new trial CSVs, fitted results, or manuscript table have been
generated during implementation.

After running, review coverage/missing items, sample counts, all six historical
Base checks, convergence/singularity, R² status, and all 12 LRTs. Resolve warnings
before interpreting results. Then inspect table legibility in the manuscript.
No inferential conclusions or manuscript/response changes are implied by the code.
