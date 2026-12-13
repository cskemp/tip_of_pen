# Complete two-hidden-layer evaluation

## Context-specific measures from full logits

The independent `compute_logit_measures.py` and `compute_logit_measures.sh`
convert the ten existing hidden22/epoch11 NPZs into **two CSVs only**. They do not
load checkpoints or embeddings, modify NPZs, average across different word
contexts, match human data, plot, or fit regressions. Requires NumPy and pandas;
missing dependencies are reported without installation.

### Upload and run

Upload both new files together into Spartan's `train_twolayers/`, then submit
one CPU job processing all ten seeds sequentially:

```bash
cd /data/gpfs/projects/punim2845/train_twolayers
bash compute_logit_measures.sh
```

The shell requests four CPUs, 32 GB RAM, four hours, and **no GPU**. Its
Configuration retains the existing Anaconda module and `nlp` environment. The
CPU partition is left empty to use the cluster default; if Spartan requires an
explicit partition, set `PARTITION` to an available CPU partition before
submission. Remote CPU partition eligibility has not been verified locally.

Inputs are the ten `full_logit/logits_hidden22_epoch11_seed{seed}.npz` files.
The shell refuses missing files or an existing output directory/lock. Do not
create the output folder yourself: the Python script publishes it only after
both files pass validation. Job messages, including normalization statistics,
go to `train_twolayers/log_logit_measures_{jobid}.out`. Success ends with
`Verified and saved both CSVs` and a successful job exit.

Within an allocated CPU job, the equivalent direct command is:

```bash
python -u compute_logit_measures.py \
  --input_dir /data/gpfs/projects/punim2845/train_twolayers/full_logit \
  --output_dir /data/gpfs/projects/punim2845/train_twolayers/logit_measures
```

### Calculation order

For each seed and each original input position, use the raw, pre-softmax logits:

1. `deficit_raw = target_logit - mean(non_target_logits)`.
2. `blocking_raw = target_logit - max(non_target_logits)`.
3. Separately z-score each difference over **all 106,844 original positions in
   that seed**, using sample standard deviation (`ddof=1`).
4. Within each seed, average z-scores over repeated target positions belonging to
   the **same Character-Word**. Then average that Character-Word over all ten
   seeds with equal weight. Do not z-score the final means again.

Both non-target operations explicitly exclude the target column, including when
another candidate ties with it. Values retain their signs: smaller measures
mean weaker relative target support. These names describe provisional theory
measures, not evidence that either mechanism has been uniquely identified.

The normalization population is fixed independently of Wang membership. Every
original position has equal weight in normalization; characters with more
contexts therefore contribute more positions. Different context words are never
collapsed into a single character value.

### Two output files

```text
train_twolayers/logit_measures/
  position_metrics_by_seed.csv
  character_word_measures.csv
```

| File | Rows and columns |
|---|---|
| `position_metrics_by_seed.csv` | 1,068,440 rows; `seed`, `Character`, `Word`, `Position`, `target_id`, `target_logit`, `mean_non_target_logit`, `max_non_target_logit`, `deficit_raw`, `blocking_raw`, `deficit_z`, `blocking_z` |
| `character_word_measures.csv` | 105,617 rows; `Character`, `Word`, `deficit_measure`, `blocking_measure`, `n_positions`, `n_seeds` |

`Position` is zero-based; `target_id` refers to the original NPZ candidate-column
order. `n_positions` is the number of original positions for that Character-Word
**in one seed**, not a sum over seeds. `n_seeds` is always ten. Unicode labels are
preserved with UTF-8 BOM. Float64 calculations use 17 significant digits on CSV
export and pandas `float_precision='round_trip'` on readback; no four-decimal
rounding is applied. The summary is computed **from the saved detail CSV after
readback**, not from an independent in-memory route. No normalization CSV,
character-across-contexts table or extra results file is written. The log records
raw means and sample SDs, which can also be recomputed from the detail CSV.

Download the summary CSV for later local plotting. The two TOP plots match the
Wang 2020 Full experimental Character-Word contexts (expected 1,592 available;
eight missing contexts remain missing). Calculate TOP rates locally from the
canonical human data with the existing eligibility rules. The third plot uses
all Character-Word rows, so a character can appear in multiple contexts; Wang
character membership can be colored locally. The CSV contains no human TOP rates.

### Validation and local checks

Only one complete NPZ matrix (about 2 GB) is loaded at a time. Candidate reductions
are blockwise, with float64 summation/calculation. The CPU job retains 32 GB RAM
for matrix loading and the approximately one-million-row detail CSV readback.

The pipeline checks all seeds and model identifiers, inventory size, finite
values, unique original positions, target-column identity, and identical row and
column indices across seeds. It rejects zero SD, checks seed-wise z-score means
and sample SDs, validates CSV identities/formulas/z-scores on readback, and checks
all ten seeds, position counts and exact summary readback. Outputs are staged in
a temporary directory and published together after validation. Existing output
directories are refused. A sibling `.logit_measures.lock` prevents concurrent
runs targeting the same output. Normal failures clean up temporary data; if a
job is killed, inspect/remove only its stale lock and hidden temporary directory
after confirming the job has stopped. There is no partial-run resume.

Local synthetic tests cover explicit non-target formulas, negative and tied
differences, per-input additive shifts, the standardization axis/order, repeated
positions, preservation of different contexts, ten-seed aggregation, exact CSV
roundtrip, malformed identities, modified CSV scores, incomplete inputs,
publication, overwrite refusal and failure cleanup:

```bash
python -m unittest discover -s models/twolayers_10-random-seeds/tests -v
```

The tests create only tiny temporary fixtures, not research outputs. Formal NPZ
processing and the two full-size CSVs remain for the user's Spartan run.

## Independent full-logit extraction

`extract_full_logits.py` and `extract_full_logits.sh` are independent of the
original evaluator and submission shell. They export all pre-softmax logits from
existing **hidden22, epoch11** checkpoints for the same ten seeds. They do not
train, round, normalize or aggregate the outputs. The independent metric workflow
is documented above.

Upload these two new files together into Spartan's `train_twolayers/`. Keep the
original dictionary/embeddings in `/data/gpfs/projects/punim2845/`, checkpoints in
their existing subfolders, and existing 16-column evaluation CSVs in
`train_twolayers/evaluation/`. The CSVs containing **Target Logit** are required
for complete row-by-row validation; old 15-column CSVs will stop the run.

First submit one pilot job:

```bash
cd /data/gpfs/projects/punim2845/train_twolayers
bash extract_full_logits.sh 42
```

After the job reports **Verified and saved** and exits successfully, submit the
remaining seeds (the completed pilot is deliberately excluded):

```bash
bash extract_full_logits.sh 7 88 123 200 314 456 555 789 999
```

With no arguments, the shell submits all ten seeds. Do not use that default after
the pilot: preflight refuses existing outputs or locks before submitting any job.
The shell retains the original A100 partition, 32 GB memory, four CPUs, four-hour
limit, Anaconda module and `nlp` environment; adjust its Configuration if needed.
Each job's log is in `train_twolayers/log_full_logits_h22_ep11_s{seed}_{jobid}.out`.

Exactly ten final files go directly under `train_twolayers/full_logit/`:

```text
logits_hidden22_epoch11_seed7.npz
logits_hidden22_epoch11_seed42.npz
...
logits_hidden22_epoch11_seed999.npz
```

These are **uncompressed NPZ** archives (`numpy.savez`), each containing:

| Field | Meaning |
|---|---|
| `logits` | float32 matrix, 106,844 original input positions x 4,677 candidates |
| `candidate_chars` | Unicode candidate labels in matrix column order |
| `context_words`, `target_chars` | Unicode input labels in matrix row order |
| `positions` | Original zero-based within-word embedding position, int64 |
| `target_ids` | Target column for each row, int64 |
| `hidden_dim`, `epoch`, `seed` | Scalar int64 model identifiers |

Repeated target positions remain separate, including repeated letters/characters
within the same context word. The row order follows the original dictionary and
the column order follows the original sorted character mapping. Read with
`numpy.load(path, allow_pickle=False)`; no object arrays or pickle are needed.
For example, after `matrix = archive['logits']`, the target for row `i` is
`matrix[i, archive['target_ids'][i]]`.

Each matrix holds 1,998,837,552 bytes (about 2.00 GB), plus small index arrays;
ten final files total about 20 GB. Each job also writes a temporary disk matrix,
so reserve at least **4.3 GB per concurrent job**, or about 43 GB when all ten run
at once. Packaging uses the disk-backed matrix. NPZ readback loads one complete
matrix into RAM for exact verification; 32 GB job memory is retained. NPZ members
do not support direct memory mapping; later analysis should process one seed at
a time rather than loading all ten simultaneously.

Validation checks the inventory size, index order, checkpoint mapping/scaling
when stored, output shape/dtype, finite values, and all target/top1/top2 logits
against the original CSV after the original four-decimal rounding. Tied top
candidate identities do not affect this value comparison. Every saved matrix
value and index is checked again on readback. A discrepancy stops publication;
inspect the row and computing environment rather than relaxing the comparison
silently. Checkpoints lacking mapping/scaling metadata are reported explicitly
and use the original reconstruction plus the full CSV comparison.

The Python command can also be run inside an allocated job:

```bash
python -u extract_full_logits.py --hidden_dim 22 --epoch 11 --seed 42 \
  --model_root /data/gpfs/projects/punim2845/train_twolayers \
  --output_dir /data/gpfs/projects/punim2845/train_twolayers/full_logit
```

Use `--project_dir` to override the dictionary/embedding root, or
`--reference_csv` to supply a relocated original evaluation CSV. The fixed CLD
inventory expectations and numerical checks are centralized in Configuration.
Dependencies are PyTorch, NumPy and tqdm; missing dependencies are reported and
never installed automatically.

On Spartan/Linux output publication uses a same-filesystem hard link, which
atomically refuses replacement; Windows uses its no-replacement rename. A
per-output `.lock` prevents duplicate work. Normal success or
exceptions clean up that job's temporary directory and lock. A killed job or node
failure can leave a lock and hidden temporary directory; after confirming no job
is active for that seed, remove only those failed-run artifacts before retrying.
There is no partial-run resume. Existing final NPZ files are never overwritten.

Local checks cover Python/Bash syntax and synthetic data, not the remote
checkpoints. Formal extraction, pilot reproduction and all ten completed files
must still be verified after the user's Spartan run.

This folder maintains the shared evaluation entry point for all ten seeds. On
Spartan, all trained checkpoints now share the unified folder
`/data/gpfs/projects/punim2845/train_twolayers/`.
Seeds: 7, 42, 88, 123, 200, 314, 456, 555, 789, 999.

The evaluator retains all original diagnostics and adds **Target Logit** next to
**Target Rank**, taken
directly from `logits[0, target_id]`, rounded to four decimals like the original
logit columns. It is available regardless of target rank. No training is performed.
The original single-input forward evaluation, entropy calculation and ranking
logic are retained so this change does not introduce batching-related numerical
differences. Adding the target lookup incurs negligible additional computation;
a complete rerun still evaluates all requested configurations.

## Upload and run on Spartan

Put the updated `evaluate_twolayers.py` and `eval_twolayers_all.sh` **together** in
`train_twolayers/`. The shell locates the evaluator next to itself and uses the
unified folder for every seed. Python uses this same folder by default; a custom
location can be supplied through `--model_root`.

First run a single epoch into a separate pilot CSV:

```bash
cd /data/gpfs/projects/punim2845/train_twolayers
python -u evaluate_twolayers.py --hidden_dim 22 --seed 42 --epochs 11 \
  --output_csv /data/gpfs/projects/punim2845/train_twolayers/evaluation/pilot_hidden22_seed42_ep11.csv
```

Run this Python evaluation within an allocated compute job using the existing
`nlp` environment. It uses CUDA when available. The pilot is not a training run.
Check that it has 106,844 rows for the established CLD input inventory, all original
columns plus Target Logit, and that Target Logit equals Top1/Top2 Logit when the
target has rank 1/2. Compare the original fields with the existing epoch-11 CSV
before running the full collection. Rank>=3 should now have finite Target Logit.

The shared shell retains the existing A100 partition, module and environment;
adjust these in its Configuration section if the Spartan setup differs.

```bash
# Full collection: 15 dimensions x 10 seeds = 150 jobs, epochs 1-25 per job.
bash eval_twolayers_all.sh

# Alternatively, only hidden22: 10 jobs, still complete epochs 1-25 CSVs.
bash eval_twolayers_all.sh 22
```

Choose one command; running both would submit duplicate hidden22 evaluations.

## Inputs, filenames and checks

Dictionary and embeddings keep their original paths directly under
`/data/gpfs/projects/punim2845/`. The checkpoint subfolder naming is unchanged:

```text
train_twolayers/
  CLD_twolayers_ep25_min1_lr4_hidden{dim}_normalized_seed{seed}/
    CLD_twolayers_ep{epoch}_min1_hidden{dim}_seed{seed}.pth
  evaluation/
    evaluation_CLD_twolayers_hidden{dim}_seed{seed}.csv
```

Checkpoints and their remote availability have not been inspected from this local
chat. All requested .pth files and input files are checked before evaluation;
missing files stop the run instead of silently exporting a partial CSV. Where the
checkpoint includes `char_to_id` or `scale_K`, they must match the original input
pipeline. A mismatch stops the run rather than changing the scientific input.

Default complete runs replace the corresponding original evaluation CSV **after**
the full new CSV is successfully written to a temporary file. Filenames, UTF-8 BOM,
all existing columns and epoch/input order are retained; Target Logit follows Target Rank.
The temporary output needs free disk space alongside the existing CSV. Selective
`--epochs` runs require an explicit `--output_csv` to avoid replacing a complete
file with only one epoch. Dependencies (PyTorch, pandas, NumPy, tqdm) must exist;
missing packages are reported without automatic installation.

The supplied Spartan directory tree matches the complete 15-dimension, 10-seed
two-hidden-layer grid. Meaning-only and sound-only subfolders also exist there,
but this submission script evaluates only the `CLD_twolayers_*` checkpoints.

Local validation: Python AST syntax, Target Logit expression and unified paths
checked; Bash `-n` syntax check passed; shell uses LF line endings. No evaluation,
inference, training or Spartan submission has been performed locally for this
change. Runtime reproduction and the completed CSVs remain to be checked after
the user's Spartan run.
