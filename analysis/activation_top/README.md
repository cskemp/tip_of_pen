# Character-average maximum logit and human TOP rate

Initial descriptive exploration of maximum softmax-preceding output height, using
existing evaluation CSVs. The maximum may belong to an incorrect candidate.

## Run

From the repository root:

```powershell
python -X utf8 analysis/activation_top/01_maximum_logit_top.py
```

Requires pandas, NumPy and Matplotlib. Missing packages are reported and never
installed automatically. The script streams approximately 2.3 GB of evaluations.
All settings, paths and plotting parameters are in the Configuration section.

## Inputs and averaging

- Existing two-hidden-layer evaluations, hidden dimension 22, epoch 11, seeds
  7, 42, 88, 123, 200, 314, 456, 555, 789, 999.
- `data/processed/{huang,wang_small,wang_full}_trials.csv` supplies canonical
  behavioral responses and eligibility.
- Within each seed, average repeated occurrences of a character within a context
  word first. Then average equally across **all evaluated CLD context words** for
  that character. Finally average the 10 seed-level character means equally.
- Neither context frequency nor human trial counts weight model output averages.
  This is a character-level corpus summary, not the output for the experimental
  dictation word alone.
- TOP rate is TOP events / eligible TOP trials, pooling events and denominators
  within each character separately for each behavioral dataset. Missing model
  output and absence of eligible trials are audited, never set to zero.
- Validate matching context keys and repeated-position counts across seeds before
  writing results. Preserve number of contexts, number of positions, seed spread
  and fraction of contexts with correct top predictions for later inspection.

## Outputs

Under `output/`:

- `character_maximum_logit.csv`: character means, seed spread, context counts and
  averaged correctness fraction for all model characters.
- `character_maximum_logit_by_seed.csv`: separate character means for each seed.
- `character_top_pairing_audit.csv`: all human characters, eligibility counts,
  TOP rates, matched model values and explicit inclusion flags.
- `descriptive_correlations.csv`: unweighted Pearson r and Spearman rho for the
  seed-averaged predictor, together with coverage and denominator counts.
- `descriptive_correlations_by_seed.csv`: same associations separately by seed.
- `maximum_logit_top_by_character.pdf`: three-panel scatterplot. Each point is
  one character in that dataset. No fitted line or significance tests.
- `run_metadata.json`: input file sizes/timestamps, package versions, fixed model
  configuration and definitions.

Huang, Wang Small and Wang Full have overlapping characters; Wang Small is a
subset of Wang Full. They are not three independent replications. Wang Full
includes characters involved in the original hyperparameter selection.

This analysis neither trains nor runs neural inference, fits a behavioral model,
or changes manuscript graphics. Raw logits depend on the model parameterization:
adding a common constant leaves softmax unchanged. A relationship with TOP is a
description of existing model outputs, not identification of weak connections,
candidate inhibition, or a human TOP mechanism. No `.pth` file is needed for this
initial plot because the maximum logits were already extracted into CSVs.

## Second-candidate support and probability shape

Run the follow-up after the initial analysis:

```powershell
python -X utf8 analysis/activation_top/02_candidate_support_top.py
```

This reads the same raw evaluation CSVs and canonical human trials, computes each
metric within the same evaluated context/position, averages repeated positions,
then context words and seeds with the same equal weighting as the initial figure.
The initial maximum-logit values are checked for exact agreement (1e-10 tolerance).
The new script does not overwrite the initial outputs.

To regenerate only the saved plots, append `--plot-only`; this avoids rereading
the large model evaluations. Verified results and interpretation are recorded in
`candidate_support_results.md`.

Under `output/candidate_support/`:

- `second_logit_top_by_character.pdf`: second-largest logit against TOP.
- `leading_gap_top_by_character.pdf`: top-one minus top-two logit against TOP.
- `probability_shape_top_by_character.pdf`: entropy and probability mass in the
  two leading candidates against TOP, in separate rows.
- `character_metrics.csv`, `character_metrics_by_seed.csv`: character values and
  seed-level values, including maximum/second logits, gap, entropy, leading
  probabilities, top-two and tail mass, and correctness fraction.
- `context_metrics.csv`: **Character-Word** values averaged over repeated positions
  and seeds, before collapsing context words.
- `character_top_pairing.csv`: behavioral character pairing for the plotted points.
- `experimental_context_pairing_audit.csv`: separate Character-Word pairing for
  actual dictation cue words. Retained for inspection; not used as the point unit
  in the current plots, and missing cue-word output is not imputed.
- `descriptive_correlations.csv`, `descriptive_correlations_by_seed.csv`: unweighted
  Pearson r and Spearman rho; no significance tests or fitted behavioral models.
- `run_metadata.json`: configuration and aggregation definitions.

All three figure groups explicitly label points as characters averaged across all
CLD contexts and ten seeds. Raw evaluation rows are character-in-context, whereas
these plotted means collapse the context dimension. Both top-logit means use the
same contexts; separate columns do not select different sets of words. Averaging
can nevertheless conceal distributions across contexts. The stored context-level
gap and top-two mass were derived within a row, not inferred from unrelated means.

Checks include finite values, entropy/probability bounds, leading-candidate order,
stored gap vs logit subtraction (four-decimal rounding allowance), correctness vs
candidate identity, matching context coverage across seeds and both averaging
orders. Top-two probability mass is clipped to [0,1] only for allowed rounding error.

## Audit updated evaluations with Target Logit

```powershell
python -X utf8 analysis/activation_top/03_audit_evaluation_update.py
```

This validates the entire 15-dimension/10-seed full-model grid against the retained
original random3/random7 evaluations, without running the network. It compares
all ordered old CSV fields using streaming SHA256 after removing Target Logit and
normalizing line endings. Quoted CSV fields or differing fingerprints fall back
to full CSV-aware exact comparison. Small artificial cases verify target-column
placement and line-ending handling.

Every updated full-model row is checked for finite target values, rank bounds,
rank1/2 target agreement with top1/2, target not exceeding the largest logit and
rank>=3 target not exceeding the second-largest. Both zero-gap ties and four-digit
rounding are allowed. An original argsort/topk tie may assign target rank1 while
selecting a different tied highest candidate; this is not an added-column error.

The run requires reading approximately 72 GB across new and original files.
It uses four threads, bounded-size chunks and stores progressive file results.
Completed fingerprint audits can resume when input sizes and timestamps show no
subsequent change; rerun with RESUME_COMPLETED_FILES=False for a fresh full audit.
Outputs are under `output/evaluation_audit_20261013/`, with `summary.json` written
only after all files complete. Rank>=3 target values cannot be independently
recomputed without the original weights; these receive consistency checks.

The proposed three target/non-target plots and their analysis units are described
in `target_support_plan.md`.

For faster full-grid checking on Windows, the built-in .NET streaming helper
avoids repeated parsing of unchanged fields:

```powershell
pwsh -File analysis/activation_top/audit_large_csv.ps1
```

It retains the same ordered old-field SHA256 comparison and target/rank checks,
and verifies the 20 co-located ablation files separately by complete byte hashes.
It writes shared audit outputs only after the complete grid has finished. The
Python and compiled streaming fingerprints were checked against each other for
overlapping completed files.

## Target versus strongest non-target: both aggregation units

```powershell
python -X utf8 analysis/activation_top/04_target_non_target_top.py
```

The script requires a completed passing full-grid audit. It reads raw updated
hidden22 evaluations at epoch11, derives target support, strongest non-target
support and their signed difference within each input position, then averages
repeated positions and seeds. The strongest non-target is Top2 when Top1 Char is
the target, otherwise Top1. Candidate identity handles ties without interpreting
rank as a unique winner.

The user selected both explicitly separated units:

- `character_word`: model and human TOP matched to the experimental Character-Word.
- `character_all_contexts`: model values averaged equally across all CLD context
  words, paired with character-level TOP rates as in the initial exploration.

Under `output/target_non_target/`, three PDFs are generated per unit, for target
logit, strongest non-target logit and target-minus-non-target margin against TOP.
Each PDF has separate Huang/Small/Full panels; the signed-margin plot includes
x=0. CSVs retain both unit-level metrics, seed-level values, behavioral pairing
and missing outputs, coverage, Pearson/Spearman associations and metadata.
Missing experimental cue outputs remain missing. No row is excluded for a low
target rank or an incorrect prediction. No fitted lines, significance tests or
new behavioral models are added. Use `--plot-only` to regenerate saved figures.
