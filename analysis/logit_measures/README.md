# Relative target support and Wang Full TOP

Run from the repository root:

```bash
python -X utf8 analysis/logit_measures/plot_logit_measures.py
```

Use `--distribution-only` to update just the distribution PDF, leaving the three
TOP PDFs and pairing CSV untouched.

Requires NumPy, pandas and Matplotlib. Missing dependencies are reported, never
installed automatically. Paths, expected counts and plotting options are in the
script's Configuration section. Re-running replaces only its five named outputs.

## Inputs and calculations

- `data/logit_measures/character_word_measures.csv`: already prepared hidden22,
  epoch11, ten-seed metrics for 105,617 Character-Word contexts (4,677 characters).
- `data/processed/wang_full_trials.csv`: canonical Wang 2020 Full human trials.
- `data/logit_measures/position_metrics_by_seed.csv`: raw target logits for all
  106,844 original positions in each of ten seeds.

Within each Character-Word, `top_rate` is the sum of `top_binary` divided by the
number of trials with `top_eligible=True`. In the canonical preprocessing, correct
responses are zero and TOP responses are one. Other response categories are not
part of this denominator. This script does not apply RT exclusions.

Match on **both Character and Word**, one-to-one. All 1,600 experimental items
remain in the pairing CSV; 1,592 matched items appear in the plots. The eight
missing model contexts stay missing, with no replacement by another word context.
The two prepared relative measures are unchanged. A target-only comparison is
added from the position CSV: within each seed, z-score raw target logits across
all 106,844 positions using sample SD (ddof=1); average repeated positions within
the same Character-Word, then average ten seeds equally. Do not average raw
logits over seeds before normalizing, or standardize the final means again.
No sign filtering or cross-word-context averaging is performed. Source CSVs are
read-only; the new target measure is included in the local Wang pairing output.

The input deficit measure was formed from target minus mean(non-target logits),
and the blocking measure from target minus max(non-target logits), excluding the
target in both cases. Raw position-level differences were separately z-scored in
each seed across all 106,844 input positions, using sample SD (ddof=1). Repeated
positions within the same Character-Word were averaged inside each seed, then
the ten seeds were equally averaged. Lower values indicate weaker relative
target support. Zero is a standardized reference, not raw equality of activation
and not a mechanism boundary.

## Five outputs

All are written under `analysis/logit_measures/output/`:

| File | Contents |
|---|---|
| `deficit_top.pdf` | Deficit measure vs TOP rate, 1,592 red experimental contexts |
| `blocking_top.pdf` | Blocking measure vs TOP rate, the same 1,592 red contexts |
| `target_logit_top.pdf` | Seed-standardized target logit vs TOP rate, the same 1,592 experimental contexts |
| `deficit_blocking.pdf` | Three formula-labeled distributions with an enlarged central panel and full-range overview; each column has 1,592 red and 104,025 gray contexts |
| `wang_top_measures.csv` | 1,600 experimental Character-Word rows with eligible/TOP counts, TOP rate, three measures (including `target_logit_measure`), model counts, `match_status` and `included` |

The distribution plot highlights only the **experimental Character-Word pairs**. Other
words containing a Wang character stay gray. The gray background supplies the
full contextual distribution, not additional human observations. The script
asserts identical foreground key sets and model values across all four plots.

The three TOP scatterplots report Pearson r and Spearman rho (average ranks for
ties) for the same 1,592 experimental contexts. The original third figure remains a distribution
display, not a two-variable correlation plot, and has no correlation annotation.
Within each category, histogram-based horizontal spread shows the distribution
shape; common bin edges at width 0.05 and a (0.25, 0.5, 0.25) smoothing kernel determine widths, normalized
to a maximum half-width of 0.34 per group. A fixed random seed of 42 makes the
horizontal offsets reproducible. Jitter affects only x positions; the original
measure values remain exactly on the shared y axis. All observations and tails
are retained. The foreground uses the same offsets as its position in the full
distribution. No background correlation, p-values, fitted lines,
mechanism boundaries or captions are produced. Point clouds are rasterized at
300 dpi within the PDF while axes/text remain vector elements, keeping the
distribution figure manageable. Figures use the existing metric direction.

The two relative-measure TOP plots explicitly label their x axes as
`Target logit - mean(non-target logits)` and
`Target logit - max(non-target logits)`, with a second line specifying
`z-scored within seed, then averaged over 10 seeds`. The plotted quantities are
the prepared standardized means, not raw logit differences.

Each column's peak width is normalized independently. Width represents relative
concentration within that column, not an absolute frequency scale comparable
across columns. The formulas use ell_t for target logit and ell_c for candidate
logit; c != t excludes the target. The common y axis is the mean of seed-wise
z-scores. It is not the raw logit/difference written on the categorical x axis.

## Validation and limits

Runtime checks cover unique and nonempty keys, inventory sizes, finite measures,
ten seeds per context, original-position counts, binary eligible TOP outcomes,
valid TOP denominators and totals, exact matching coverage and foreground sets,
red/background partition, numerical measure equality and scatter artist counts.

Correlations describe association. These metrics do not uniquely identify human
transmission deficit or causal blocking. Model contexts share characters and
trained weights; background contexts are not independent human samples. No
regressions, training or formal manuscript edits are performed. Seed-normalizing
target logits removes each seed's overall mean/scale; it does not eliminate
input-dependent common logit shifts or establish an absolute psychological
activation scale. The added target-only plot is descriptive.

## Locally verified outputs (2026-10-17)

All five outputs were generated and read back. The TOP rates were independently
checked against eligible-trial means. Foreground membership is exactly the same
1,592 Character-Word pairs in all four plots, leaving 104,025 background contexts per distribution group.
The added target-only PDF and expanded distribution PDF were rendered with Poppler and inspected for label,
legend and statistics placement. Full background ranges, including extreme
values, are retained without cropping or filtering.

| Relation (1,592 matched contexts) | Pearson r | Spearman rho |
|---|---:|---:|
| Deficit measure vs TOP rate | -0.452165 | -0.572707 |
| Blocking measure vs TOP rate | -0.443295 | -0.610822 |
| Standardized target logit vs TOP rate | 0.314915 | 0.421269 |

The third PDF now contains three formula-labeled dot distributions, with the
target-only comparison added on the right. Each group displays 105,617 points;
the 1,592 red contexts match the TOP plots, and every point's y value is checked
against the original CSV. The former two-variable scatterplot is superseded.

The current layout enlarges the central range (-3 to 4) on the left and retains
the full range in a smaller right panel. Shading in the overview marks the main
panel's vertical extent. Every observation is drawn on both axes with identical
display coordinates; the main axis limits only zoom the view. All 1,592 red
items are inside the main range in every column. Outside-range gray counts are
82 (target minus non-target mean), 311 (target minus non-target maximum), and
155 (target alone); these remain visible in the full-range overview. The main
panel contains at least 99.7% of each column's model contexts.

The y label is shortened to `Mean within-seed z-score`, the legend is outside the
axes, and the experimental dots are smaller/darker. Widths are computed from the
complete distributions, not re-estimated after selecting the central range.
The previous full-range-only PDF, script and README are preserved under
`analysis/logit_measures/backups/20261017_full_range/`. Restore the script to its
original directory to run that snapshot, since its root is relative to its path.

The missing model contexts are 百/一百, 鬓/两鬓, 剑/剑桥, 届/本届, 磷/白磷,
两/两者, 每/每个 and 秒/一秒. They remain present with missing model values in
the pairing CSV and are excluded from every red-point population.


## Pairwise associations among the three uncertainty measures

Run this separate analysis from the repository root:

```powershell
Rscript --vanilla analysis/logit_measures/correlate_uncertainty_measures.R
```

Dependencies are `here`, `dplyr`, `ggplot2` and `patchwork`; missing dependencies
or inputs stop execution without installing anything. The Configuration section
centralizes inputs, expected counts, measure pairs, output paths and plot styles.
This script replaces only its two named outputs under `analysis/logit_measures/output/`:

- `uncertainty_measure_correlations.csv`: nine rows with `dataset`, `measure_x`,
  `measure_y`, `n`, `pearson_r`, `pearson_p`, `spearman_rho`, `spearman_p`.
- `uncertainty_measure_pairs.pdf`: internal three-row (datasets), three-column
  (measure pairs) scatter grid, labeled with Pearson r, Spearman rho and n.

Inputs are the three canonical `data/processed/*_trials_with_logit_measures.csv`
files. Require constant entropy and relative-measure values within each
Character-Word, then deduplicate trial repetitions without averaging across
words. Use the common complete sample for all three pairs: 200 Huang, 200 Wang
Small and 1,592 Wang Full contexts. Do not filter by TOP/RT eligibility, latency,
or lexical-covariate completeness. Eight Wang Full contexts remain excluded for
missing model scores. Do not pool datasets, re-standardize or change signs.

Pearson is the primary summary; Spearman describes rank association as a
supplement. Both tests are two-sided. Spearman uses average ranks for ties and
`exact=FALSE` for approximate p-values. P-values are unadjusted descriptive checks;
no significance stars are added. Some very small p-values underflow to zero in R
double arithmetic: a stored zero is a numerical limit, not a true zero probability,
and should be reported using a threshold in prose. CSV numeric fields are written
with 17 significant digits and checked on readback. Keep equivalent parsing
precision when independently checking ranks, since rounded nearly tied values
can change Spearman coefficients.

The scatter plot reads annotation values from the saved CSV. It has no regression
line or automatic manuscript inclusion. Axis labels retain the raw-difference
formulas for identification, but the plotted mean/max contrasts are the existing
seed-standardized, repeated-position-aggregated and ten-seed-averaged measures.

Verified local results on 2026-10-19 (cells contain Pearson r / Spearman rho):

| Pair | Huang and Wang Small, each n=200 | Wang Full, n=1592 |
|---|---:|---:|
| Entropy vs target-minus-mean | -.882246 / -.898704 | -.855098 / -.924274 |
| Entropy vs target-minus-max | -.504860 / -.430155 | -.808410 / -.938531 |
| Target-minus-mean vs target-minus-max | .454068 / .351084 | .858401 / .829384 |

Huang and Wang Small have exactly the same 200 Character-Word keys and model
scores, independently verified from the two input files. Their identical
measure-to-measure correlations are therefore expected; they are not independent
replications. Human outcomes may differ but do not enter this calculation.

Run validation without generating outputs:

```powershell
Rscript --vanilla analysis/logit_measures/tests/test_uncertainty_correlations.R
```

Artificial data test linear and monotonic nonlinear associations, tied ranks,
zero-variance rejection, missing values, repeated trial deduplication and separate
word contexts. Local checks also recomputed all nine saved rows and verified
nine plot annotations, panel counts and exact plotted x/y values. Independent
Python/SciPy checks agreed with all 18 coefficients within 1e-13 using round-trip
CSV parsing. The final nine-panel PDF was rendered and visually checked for
labels, annotations and point visibility. Existing R locale/package-build and
Poppler fallback-font messages did not prevent successful execution or rendering.
No existing plot, model result, manuscript prose or response was changed.
