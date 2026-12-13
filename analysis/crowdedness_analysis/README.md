# Crowdedness and retrieval difficulty

Fit and report the contribution of semantic/sound crowdedness and model-derived
entropy to TOP occurrence and writing latency. Fitting and manuscript formatting
are separate: changing the table does not require fitting models again.

## Run from the repository root

```powershell
Rscript analysis/crowdedness_analysis/06_fit_models.R
Rscript manuscript/tables/tab_crowdedness.R
```

Run the second command after the first finishes and you have inspected the
diagnostics. Fitting requires `here`, `lme4`, `lmerTest`, `dplyr`, and `performance`;
the table requires only `here`. Missing packages are reported, never installed
automatically. Paths and settings are in each script's Configuration section.

The scripts have been prepared for the author to run. Syntax/static checks do
not establish successful fitting or numerical agreement with the existing table.

## Inputs and model specification

The fitting script reads the three existing
`data/processed/{huang,wang_small,wang_full}_trials_with_entropy_crowdedness.csv`
files. It does not rerun scripts 01–05, recompute crowdedness, select lambda, or
modify the trial files. Those upstream scripts prepare the Wang selection set,
type frequency, crowdedness grid, selected lambda values, and merged trial data.

For each dataset and outcome, fit both raw and frequency-weighted versions:

| Model key | Fixed effects, in addition to the intercept |
|---|---|
| `base` | Frequency, AoA, context familiarity, phonetic radical order, spelling regularity, number of strokes, and type frequency |
| `crowd` | Base predictors plus semantic crowdedness, sound crowdedness, and their interaction |
| `crowd_ent` | Crowdedness predictors plus entropy |

Every model includes subject and item random intercepts. The crowdedness Base
includes type frequency, unlike the main entropy analysis Base. Raw and weighted
Base fits are retained separately so each panel has its own verified comparison
sample, even when those fits are numerically identical.

The original preparation is preserved: TOP eligibility; correct-trial latency
eligibility and the 10,000 ms upper bound; centering numeric lexical predictors
and entropy; z-scoring log crowdedness and log type frequency; and radical-order
coding of +0.5/-0.5. Centering/scaling occurs before joint complete-case screening.
Within each dataset/outcome/version, all three models use that same sample.
Trial row identities are checked after fitting. Invalid outcomes, groups, or
non-finite model values stop the run rather than being silently removed.

TOP uses a binomial-logit GLMM; log latency uses an LMM fitted with ML, not REML.
Both retain the original bobyqa optimizer and maximum of 200,000 evaluations.

## Statistical outputs

All statistical outputs go to `analysis/crowdedness_analysis/output/` alongside
the pre-existing upstream products; the latter are not changed.

| Output | Contents |
|---|---|
| `coefficients.csv` | 372 rows: all fixed effects for 36 model records; beta, SE, z/t, statistic type, df for latency, and p |
| `model_summary.csv` | 36 rows: observation/subject/item counts, log likelihood, AIC/BIC, both R² measures, convergence, singularity, warnings and errors |
| `model_comparisons.csv` | 24 rows: Base → Crowdedness and Crowdedness → Crowdedness + entropy; LRT, df, p, observation count, and Δmarginal R² |
| `random_effects.csv` | Random-effect variance components and LMM residual variance |
| `<dataset>_<dv>_<crowd_type>_<model>.rds` | Each fitted model, saved immediately after fitting |
| `diagnostics.log` | Fit/LRT/R² warnings, messages and errors |
| `input_manifest.csv` | Run identifier, input filenames and MD5 hashes |
| `session_info.txt` | Run identifier and R/package versions |
| `completed_run.txt` | Run identifier written only after all statistical CSVs are saved |

CSV rows are keyed by `run_id`, `dataset`, `dv`, and `crowd_type` (`raw`/`freq`),
plus `model` or the compared model pair. There is no display rounding in CSVs.
R² follows the main analysis: `performance::r2_nakagawa`, point estimates without
bootstrap, default theoretical distribution-specific variance for binomial
models. ΔR² is the larger model's marginal R² minus the smaller model's, using
unrounded values. Both comparisons retain their original LRT (3 and 1 df).

Unavailable R² is saved as NA with diagnostic information; no model or tolerance
is automatically changed. Fitting/LRT failure stops the run and retains already
saved RDS files. Rerunning fitting replaces named outputs; preserve an output
snapshot first if needed. A failed rerun can leave older CSVs, but the table
rejects their run identifier against the latest manifest/completion marker.

## Manuscript table

`manuscript/tables/tab_crowdedness.R` reads only saved results and provenance. It
checks completeness, unique records, run identifiers, sample counts, comparison
degrees of freedom, and ΔR² consistency before writing two independent tables:
`manuscript/tables/tab_crowdedness_raw.tex` and
`manuscript/tables/tab_crowdedness_freq.tex`. Review warnings about unavailable R² or
model diagnostics before using the table in the manuscript.

Each table retains 25 columns: predictor plus six dataset/outcome combinations
with beta, SE, z/t, and p. The raw and frequency-weighted versions have separate
headers and tabular environments. Each table shows the complete Base, Crowdedness, and Crowdedness + entropy models,
each followed by marginal R², then both comparisons with separate ΔR², χ², and p
rows. Conditional R² remains available in CSV, but is not shown in the table.

Coefficients, SEs, z/t and χ² use two decimals; R², ΔR² and p use three, with
p < .001 formatted separately and p < .05 bolded. Rounded negative zero is shown
as zero; underlying values are unchanged. Only the tabular environment is
exported (`booktabs` is required for column rules). Captions, labels, notes and
scaling remain in Overleaf. Update the manuscript inputs to the two new filenames
and provide a separate table wrapper, caption and label for each.

The original table was copied unchanged to
`manuscript/tables/tab_crowdedness_submitted.tex` during implementation. The
analysis and table scripts never overwrite that backup. The previous combined
`tab_crowdedness.tex` is retained for reference and is no longer generated.

## Verification after running

- Inspect 36 model summaries and 24 comparisons for convergence, singularity,
  R² availability, and expected counts.
- Compare previously reported coefficients and LRT values with the archived
  table; investigate discrepancies before interpreting new R² or coefficients.
- Confirm both tables include all fixed effects and two model comparisons.
- Re-run only the table script for display changes; verify Overleaf dimensions,
  legibility, notes, references, and final manuscript locations.
- Interpret semantic/phonological patterns only after checking the outputs.
  Lambda selection used Wang 1400 latency, a subset of Wang Full; this workflow
  does not introduce independent validation or change that selection procedure.

## Audit saved Wang Full TOP rate fit metrics without fitting

```powershell
Rscript --vanilla analysis/crowdedness_analysis/07_audit_top_fit_metrics.R
```

This separate audit reconstructs marginal R², fixed-prediction covariance terms,
random variances, and the Bernoulli GLMM Laplace likelihood from the six saved
Wang Full TOP models. It checks trial identities, common covariates, input hashes,
CSV agreement, and existing LaTeX formatting. Results are written only to
`output/top_fit_metrics_audit/`; original outputs are preserved. Model fitting
entry points are blocked during the audit. Installed packages are used without
automatic installation or renv activation. See
[top_fit_metrics_notes.md](top_fit_metrics_notes.md) for verified findings,
diagnostic limits, and manuscript suggestions awaiting discussion.

## Supplemental type-frequency control model

```powershell
Rscript --vanilla analysis/crowdedness_analysis/09_fit_type_frequency_entropy.R
```

This fits one Wang Full TOP rate model with the six lexical predictors, type
frequency, entropy, and the original subject/item random intercepts. It omits
crowdedness while retaining the exact original comparison sample and scaling.
The author authorized this supplemental fit to check whether the negative
entropy-related ΔR² already occurs when controlling type frequency alone.
The model, diagnostics and comparisons are saved separately in
`output/type_entropy_check/`. Subsequent runs reuse that supplemental RDS;
existing main-analysis and crowdedness models are never refitted or replaced.
