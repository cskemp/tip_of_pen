# Relative logit support and human retrieval difficulty

Run from the repository root:

```powershell
Rscript --vanilla manuscript/figures/fig_logit_measures_correlation.R
```

Dependencies: `here`, `dplyr`, `ggplot2`, `patchwork`. Missing packages or inputs
produce an error; nothing is installed automatically. Paths, expected coverage,
RT cutoff, plot styles, correlation formatting and output dimensions are in the
script's Configuration section.

## Inputs and data unit

Read the three canonical `data/processed/*_trials_with_logit_measures.csv` files.
Use the prepared `deficit_measure` and `blocking_measure` values unchanged. These
are target minus mean(non-target logits) and target minus max(non-target logits),
respectively. Differences were standardized within each seed over all original
positions, repeated positions averaged within Character-Word, then averaged
equally over ten seeds. No additional normalization or cross-word averaging is
performed here. The target-only measure is not plotted.

Each point is one **Character-Word** context, not a character averaged over its
different contexts. Checks require constant model scores within a context, common
missingness and identical plotted context keys across measures. Wang Full keeps
eight missing contexts missing rather than imputing them.

TOP rate is the TOP count divided by the number of `top_eligible` trials within
each context. Following `fig_entropy_correlation_v3.R`, within each dataset's
matched contexts, replace exact zero rates with half the smallest positive rate
and exact one rates with the midpoint between one and the largest rate below one;
then take the logit. Degenerate rates that do not permit this rule cause an error.

Writing latency is the **mean of trial-level natural-log RT**, using `rt_eligible`
and RT <= 10000 ms. It is not the logarithm of the arithmetic mean RT. The
TOP-eligible context table anchors both outcomes, as in the original entropy
script; a context with no retained latency contributes only to the TOP panel.
There is no lexical-covariate complete-case filter for these descriptive plots.

## Outputs and interpretation

- `fig_mean_logit_correlation.pdf`: target minus the non-target mean.
- `fig_max_logit_correlation.pdf`: target minus the strongest non-target.

Both PDFs are under `manuscript/figures/`, with Huang, Wang Small and Wang Full
as the three rows, and logit TOP rate / mean log writing latency as the two
columns. Each figure is 7 x 7.5 inches. Axes use explicit formulas and identify
the prepared measure as the mean within-seed z-score across ten seeds. Facet
scales are free, as in the original entropy figure. Correlation labels sit above
the observed values to avoid covering points. Captions remain in the manuscript.

Each panel reports unadjusted Pearson r and its two-sided p-value on exactly the
plotted complete pairs. Red lines and shaded 95% confidence bands summarize
ordinary linear regressions of the displayed item means. These are descriptive
associations, **not adjusted mixed-effects estimates or the model-comparison
LRTs**. The TOP rate endpoint correction affects these descriptive correlations.
The script reports coverage, panel counts and unrounded r/p in the run log.

## Verified local generation: 2026-10-19

| Dataset | Matched / total contexts | TOP points | Latency points | Mean contrast: TOP r | Mean contrast: latency r | Max contrast: TOP r | Max contrast: latency r |
|---|---:|---:|---:|---:|---:|---:|---:|
| Huang | 200 / 200 | 200 | 200 | -.359848 | -.289737 | -.183776 | -.283598 |
| Wang Small | 200 / 200 | 200 | 199 | -.300413 | -.359870 | -.216517 | -.389089 |
| Wang Full | 1592 / 1600 | 1592 | 1591 | -.532368 | -.572412 | -.531367 | -.606719 |

Validation compared every context's TOP rate, mean log RT and transformed TOP
rate with the established entropy script's pure aggregation functions without
running or editing that script. Synthetic cases verified separate word contexts,
eligibility, the cutoff, mean-of-logs aggregation, missing model contexts and the
endpoint transform. Plot-layer checks verified point counts and unchanged x/y
values. Run these checks without generating PDFs:

```powershell
Rscript --vanilla analysis/mixed_effects_logits/tests/test_behavior_scatter.R
```

Both final PDFs were rendered and visually checked for all six panels, long
formula labels, annotation placement, lines and confidence bands. The existing
R locale/package-build and Poppler fallback-font messages did not prevent
generation or legible rendering. No new mixed-effects models were fitted. The
entropy figure, source data, model outputs and manuscript prose remain unchanged.
Final appendix placement and Overleaf page layout remain to be checked.
