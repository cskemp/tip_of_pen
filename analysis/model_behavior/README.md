# Model behavior: entropy learning and item distributions

Describe model output uncertainty before relating entropy to human TOP rate and
writing latency. The current figure reports entropy only: no accuracy panel or
separate LaTeX table. Entropy is in nats, not milliseconds; the model does not
directly generate human TOP states or latencies.

## Run from the repository root

```powershell
python analysis/model_behavior/01_summarize_model_behavior.py
python manuscript/figures/fig_model_behavior.py
```

For the log-frequency change, the current median/IQR summaries already exist:
run only `python manuscript/figures/fig_model_behavior.py`.
Extraction is needed only when those summaries are missing or outdated;
historical epoch-level seed means cannot recover item-level SD.
The script reads about 2.3 GB of existing evaluations, one seed at a time, and
accumulates aligned item entropy for each epoch rather than loading all seeds.
Allow memory for one seed's data and grouped arrays. No training, inference, GPU,
resampling or human-data fitting is involved. Plotting reads only the small outputs
and `data/processed/word_centric_dict.json`; it does not reread evaluation files.

Extraction requires pandas/NumPy; plotting also needs Matplotlib. Missing packages
are reported, never installed automatically. Configuration sections centralize
paths, thresholds, seeds and plotting parameters; paths resolve from the repository.

## Statistical definition

Use hidden dimension 22, epochs 1–25, selected epoch **11**, and seeds
7, 42, 88, 123, 200, 314, 456, 555, 789, 999.

1. Within each seed and epoch, average repeated positions of each Character–Word.
2. Average the 10 seed values for each item.
3. Compute median and quartiles (linear interpolation) across these averaged items for plotting. Retain M and sample SD (ddof=1) for descriptive reporting.

The new `entropy_item_sd` describes items, not training runs. It is neither the SD
of seed-level means nor the average of within-seed SDs. Items and seeds are equally
weighted; no word-frequency or human-trial weights are applied. Canonical processed
`*_trials_with_entropy.csv` files provide item lists and reference entropy. Human
latency/TOP eligibility filters are not applied. Missing outputs are not set to zero.

The learning curve uses the complete evaluated CLD Character–Word inventory, not
an unseen-item generalization test. The selected-epoch distribution uses Wang Full:
1,592 available items including the identical 200-item Huang/Wang Small subset and
1,392 other items. Eight unavailable Wang Full items remain in the audit.

## New outputs and checks

Outputs under `analysis/model_behavior/output/`:

| File | Contents |
|---|---|
| `learning_entropy_summary.csv` | 25 epochs: item/seed counts, M/SD, entropy_q25, entropy_median, entropy_q75. |
| `selected_epoch_item_entropy.csv` | Epoch 11 full inventory: seed-averaged entropy, position count, epoch, seed count. |
| `dataset_entropy_summary.csv` | Three datasets: total/available/missing counts, M/item SD and median/quartiles for prose. |
| `dataset_entropy_item_audit.csv` | All dataset items: availability, shared membership, canonical/model entropy, difference, Wang Full rank. |

`entropy_run_metadata.json` is written last, recording SD definition, input sources,
units, configuration, versions and output checksums. The figure requires this new
metadata and refuses old cross-seed SD files. Stored `wang_full_rank` is entropy descending, then
Character and Word ascending for ties. Shared items have the same Wang Full rank
in each dataset's audit rows; unavailable items have no rank.

The figure retains all saved-data and entropy-rank checks, then looks up each
item's context-word `frequency` in the CLD word dictionary. Every plotted item
must have a finite, strictly positive frequency; missing, zero or invalid values
stop plotting. No constant is added. It calculates `log_context_word_frequency`
as the natural logarithm of frequency and sorts ascending, then Character and Word
for ties. Equal frequencies share the same x coordinate. The CSVs, metadata,
entropy values and stored entropy ranks are not changed. This is training word
frequency, not the human-data character-frequency predictor `log_freq`.

All scientific checks precede output replacement: complete seeds/epochs, identical
keys and repeated-position counts, finite nonnegative entropy, expected coverage,
identical Huang/Wang Small values and canonical entropy agreement (absolute
1e-10 tolerance). Existing historical summaries, when present, are checked for
unchanged M values only; their SDs are not used or compared.

## Figure and manuscript text

`manuscript/figures/fig_model_behavior.pdf` contains two independent x axes:

- A: median entropy over epochs, shaded item interquartile range (25th–75th
  percentiles) and an epoch-11 marker. The legend reads “Median (line) and
  interquartile range across items”. Quantiles follow averaging over seeds.
- B: Wang Full item entropy against the natural logarithm of CLD context-word
  frequency, increasing from left to right. The x axis is
  “Log context-word frequency”. Red: “Huang / Wang Small (n = 200)”; blue: “Other
  Wang Full items (n = 1,392)”. Style follows the existing dataset distribution plot.
  Legend markers are scaled by 3; scatter marker sizes remain unchanged.
  The Panel B legend sits above the plotting area, aligned right, so it cannot
  cover observations. The two log-frequency human-outcome figures use the same
  external legend placement; Panel A retains its existing legend.

Both y axes are Entropy (nats). Only PDF is generated, without a caption. In
Overleaf explain seed averaging, item units, counts, missing outputs, architecture
and selected epoch. The shading spans the middle 50% of item entropies, not a CI. Use the dataset CSV for numerical prose; there is no table.

Suggested Panel B caption sentence for Overleaf: “Panel B shows entropy for
Wang Full items as a function of the natural logarithm of their context-word
frequency in the CLD training corpus; red points identify the 200 items shared
with Huang and Wang Small.” The axis uses actual log-frequency values rather than
ranks. No trend line or correlation statistic is added.

## Historical files and execution status

The user successfully ran the original three scripts. The table script and `.tex`
are now removed. Original extraction CSVs and `run_metadata.json` remain historical
outputs with a different SD definition; the new extraction does not change them,
and new plotting does not read them. The existing PDF has not been regenerated
for log-frequency coordinates; the user only needs to run the figure script. The original `plot_dataset_distribution.py`
and TOP/latency figures are unchanged.

The log-frequency revision passed static parsing, real-summary loading and
in-memory rendering: all 1,592 items have positive frequencies (0.0519–2584.2476),
the 200 shared items and entropy values are unchanged, and scatter coordinates
use ln(frequency). The two human-outcome figures from
`plot_dataset_distribution_by_frequency.py` use identical x coordinates and
limits; missing latency omits one point without shifting the others.
Synthetic checks covered equal frequencies sharing coordinates, positive values
below one, and rejection of zero, missing, negative, nonfinite or nonnumeric frequencies. Existing
summary/metadata/PDF and extraction-script hashes remained unchanged. Formal
PDF generation and visual inspection remain for the user. Check outputs
before drafting manuscript numerical results and the response. Appendix relocation
and final manuscript locations remain separate outstanding tasks.

Earlier learning summaries without per-epoch quartiles require extraction before
plotting; the current outputs already contain these columns. Existing M/SD columns
are preserved; the figure uses median/IQR for Panel A.
