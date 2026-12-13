# Ablated entropy and human retrieval difficulty

Run from the repository root. These scripts do not train neural networks or run
evaluation. Existing evaluation outputs are averaged and mixed-effects models
are fitted independently of the main-analysis RDS files.

## Run one step at a time

1. `python preprocessing/after_training/average_ablation_entropy.py`
2. `Rscript analysis/ablation/01_fit_models.R`
3. `Rscript manuscript/tables/tab_ablation_R2.R`

Step 1 requires pandas and numpy. Step 2 requires here, lme4, lmerTest, dplyr,
and performance; step 3 requires here only. Missing packages are reported and
never installed automatically. Configuration is at the beginning of each script.

## Entropy aggregation and checks

For hidden22, epoch11, each seed first averages all occurrences of the same
Character–Word pair. The resulting ten seed means receive equal weight. All
three variants use seeds 7, 42, 88, 123, 200, 314, 456, 555, 789, 999.
All seed files, epoch data, key coverage and occurrence counts must agree.
Non-finite entropy is rejected. Outputs retain their existing data/ablation paths.

Before replacing any output, the script validates that Full agrees with all
three canonical processed *_trials_with_entropy.csv files (absolute tolerance
1e-10, including missingness), that old/new keys match, and that single-position
keys have not changed. It then backs up all three old files and writes per-variant
change reports in data/ablation/backups/<timestamp>/. Inspect these reports before
fitting. The known Full differences are 宝–宝宝, 匆–匆匆 and 弟–弟弟 in Wang Full;
check the meaning/sound reports independently rather than assuming equal effects.
Missing prior entropy files or unexplained differences stop the script before
replacement. A backup permits recovery if writing is interrupted.

## Fitting and saved results

The fitting script reads data/processed/*_trials.csv and the three updated
ablation entropy files. It preserves eligibility, the 10-second latency cutoff,
centering before entropy-complete filtering, contrast coding, participant/item
random intercepts, bobyqa, and ML estimation for latency. It fits 24 models:
three datasets × two outcomes × base/full/meaning/sound. Eighteen LRTs compare
one added entropy predictor against Base, checking actual fitted trial identities.

Outputs in analysis/ablation/output/:

- coefficients.csv: 186 fixed-effect rows, including latency denominator df.
- model_summary.csv: 24 rows, sample counts, likelihood, AIC/BIC, marginal R²,
  convergence/singularity and R² diagnostics.
- random_effects.csv and model_comparisons.csv: variance components and 18 LRTs
  with entropy-minus-base marginal R² differences.
- One RDS per fitted model, saved immediately, plus diagnostics.log,
  input_manifest.csv and session_info.txt.

R² uses performance::r2_nakagawa point estimates, the same tolerance and default
theoretical binomial variance convention as the main analysis; no bootstrap.
Unavailable marginal R² remains NA. No alternative model is silently fitted.
CSV numbers are not rounded. Summary CSVs are written after all fits complete;
if a run fails, older CSVs may remain. Inspect the log and do not run the table
step after a failed fit. Re-running fitting replaces outputs and does not resume;
retain an old output directory manually if you need to compare separate runs.
Saved RDS files allow later extraction without fitting again.

## Inspect likelihood and R-squared without refitting

Run `Rscript --vanilla analysis/ablation/02_audit_fit_metrics.R` from the repository
root to inspect the saved Wang Full latency Base, Full, and Meaning-only models.
This optional audit requires lme4, lmerTest, and performance. It checks shared
observations and covariates, reconstructs AIC/BIC and marginal R², decomposes
fixed-prediction variance into lexical, entropy, and covariance terms, and checks
current input hashes against the saved manifest. Results are written separately
to `output/fit_metrics_audit/`; original analysis outputs are not replaced.
The script does not fit models or train networks. A reconstruction match checks
metric computation, not model assumptions or out-of-sample predictive validity.

## Tables and manuscript integration

The table script reads CSVs only and validates run identifiers, expected keys,
counts and R² differences before writing both tabular environments:

- manuscript/tables/tab_ablation_R2.tex: Full/Meaning-only/Sound-only, χ², p, AIC,
  Δmarginal R² relative to Base; no Base row or absolute R² column.
- manuscript/tables/tab_ablation_coefficients.tex: full meaning/sound coefficients,
  marginal R², and their comparisons with Base (ΔR², χ²(1), p).

Coefficients/SE/statistics use two decimals; R²/p use three. Significant p values
are bold. Both tables omit conditional R². Captions, labels, sizing and notes
remain in the manuscript; detailed-table placement is undecided.
AIC is retained in the main comparison table; no separate appendix AIC table is needed.
The user has confirmed the main table fits in Overleaf. In the manuscript, cite
Table~\ref{tab:ablation_results} for AIC comparisons as well as LRT and ΔR².
The original AIC table is archived as tab_ablation_aic_submitted.tex.
Change the Overleaf input from tab_ablation_aic.tex to tab_ablation_R2.tex.
Suggested note: ΔR_m² = R_m²(Base + entropy) − R_m²(Base); all likelihood-ratio tests compare the
row model against the lexical Base model reported in Table X.

## Checks after the user's run

- Inspect entropy change reports and Full/main agreement before fitting.
- Confirm 24 models / 18 comparisons and inspect all diagnostics.
- Compare LRTs with the submitted AIC table, explaining changes rather than
  requiring unchanged significance after input correction.
- Compare Base and Full fitted observations, model settings and numerical results
  with the main analysis before citing its Base table. Trial identities in the
  ablation RDS model frames are original trial-file row numbers; compare actual
  response/predictor/grouping values too, since main-model row names may differ.
- Verify ΔR² against saved unrounded marginal R² values and inspect Overleaf layout.

Code delivery includes syntax/static checks only. Entropy regeneration, fitting,
numerical verification and final layout verification await the user's run.
