# Relative target support and Wang Full TOP

Run from the repository root:

```bash
python -X utf8 analysis/logit_measures/plot_logit_measures.py
```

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
| `deficit_blocking.pdf` | Three dot distributions, labeled by raw formulas: target minus non-target mean, target minus non-target max, target alone; each group has 1,592 red and 104,025 gray contexts |
| `wang_top_measures.csv` | 1,600 experimental Character-Word rows with eligible/TOP counts, TOP rate, three measures (including `target_logit_measure`), model counts, `match_status` and `included` |

The distribution plot highlights only the **experimental Character-Word pairs**. Other
words containing a Wang character stay gray. The gray background supplies the
full contextual distribution, not additional human observations. The script
asserts identical foreground key sets and model values across all four plots.

The three TOP scatterplots report Pearson r and Spearman rho (average ranks for
ties) for the same 1,592 experimental contexts. The original third figure remains a distribution
display, not a two-variable correlation plot, and has no correlation annotation.
Within each category, histogram-based horizontal spread shows the distribution
shape; 160 bins and a (0.25, 0.5, 0.25) smoothing kernel determine widths, normalized
to a maximum half-width of 0.34 per group. A fixed random seed of 42 makes the
horizontal offsets reproducible. Jitter affects only x positions; the original
measure values remain exactly on the shared y axis. All observations and tails
are retained. The foreground uses the same offsets as its position in the full
distribution. No background correlation, p-values, fitted lines,
mechanism boundaries or captions are produced. Point clouds are rasterized at
300 dpi within the PDF while axes/text remain vector elements, keeping the
distribution figure manageable. Figures use the existing metric direction.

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

The missing model contexts are 百/一百, 鬓/两鬓, 剑/剑桥, 届/本届, 磷/白磷,
两/两者, 每/每个 and 秒/一秒. They remain present with missing model values in
the pairing CSV and are excluded from every red-point population.
