# Mixed-effects evaluation of entropy

This analysis compares six lexical predictors with the same predictors plus
OrthoNet entropy for trial-level TOP occurrence and log writing latency in Huang,
Wang Small, and Wang Full. Each model has participant and item random intercepts.
It reads the three canonical `data/processed/*_trials_with_entropy.csv` files.

## Run

From the repository root, run these commands in order:

```powershell
Rscript analysis/mixed_effects_entropy/01_fit_models.R
Rscript manuscript/tables/tab_mixed_effect_entropy.R
```

The first command requires `here`, `lme4`, `lmerTest`, `dplyr`, and `performance`.
The second requires only `here`. Missing packages are reported, never installed
automatically. Configuration is near the start of each script.

The fitting script preserves the existing eligibility filters, 10-second latency
cutoff, centering before complete-case filtering, radical-order coding, bobyqa
optimizer, and ML estimation for latency. Both models use entropy-complete data
even when entropy is absent from the base formula. It checks that the actual
fitted row identities match before comparing models.

## Saved results

All analysis outputs go to `output/`. Numeric estimates are not rounded for
display; formatting belongs to the table script.

| File | Contents |
|---|---|
| `coefficients.csv` | 90 fixed-effect rows: estimates, SE, statistic, statistic type, p, and latency denominator df |
| `model_summary.csv` | 12 model rows: sample counts, log likelihood, AIC/BIC, marginal/conditional R2, convergence and singularity diagnostics |
| `random_effects.csv` | Random-intercept variance/SD and, for latency, residual variance/SD |
| `model_comparisons.csv` | Six paired comparisons: LRT statistic, df, p, and entropy-minus-base marginal R2 |
| `<dataset>_<dv>_<model>.rds` | Each fitted R model, saved immediately after fitting |
| `diagnostics.log` | Fitting, R2, and comparison warnings/messages/errors |
| `input_manifest.csv`, `session_info.txt` | Input checksums, analysis run identifier, and R/package versions |

Dataset keys are `huang`, `wang_small`, and `wang_full`; outcomes are `top` and
`rt`; model keys are `base` and `entropy`. Summary CSV files share a run identifier.
R2 uses `performance::r2_nakagawa()` point estimates with its theoretical
binomial variance convention; no bootstrap is performed. Failed R2 calculations
remain `NA` with diagnostics rather than triggering a different model or method.

Re-running the fitting script fits all 12 models and replaces its outputs. It does
not automatically resume from RDS files. RDS objects can be read separately to
extract additional statistics without fitting again. If fitting fails, stop and
inspect the log: saved RDS files from completed fits remain available, but existing
CSV files may still describe an earlier run. CSV summaries are written only after
all model pairs have completed.

## Table and verification

After a successful analysis run, inspect diagnostics and compare entropy-model
coefficients and LRT results with the retained
`manuscript/tables/tab_mixed_effects_entropy_submitted.tex`. Resolve discrepancies
before using the new results in the manuscript.

The table script reads only CSV summaries, validates their keys and shared run,
and writes `manuscript/tables/tab_mixed_effects_entropy.tex`. It never fits a model
or loads trial data. Re-run only this script when changing table formatting.
The output is a `tabular` environment using booktabs rules, with base, base plus
entropy, and comparison sections. Captions, labels, and external font sizing stay
in the manuscript. Missing R2 values appear explicitly as `NA` with a warning.

Implementation was statically checked; fitting, numerical reproduction, and
LaTeX layout verification await the user's run.
