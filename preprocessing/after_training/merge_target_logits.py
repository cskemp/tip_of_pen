"""Merge context-matched target and strongest non-target logits into human trials.

Run from the repository root:
    python -X utf8 preprocessing/after_training/merge_target_logits.py
Reads hidden22 epoch-11 evaluations and data/processed/*_trials_with_entropy.csv.
Writes three *_trials_with_logits.csv files and aggregation/coverage audits under
analysis/mixed_effects_logits/output/. No training, inference, or model fitting.
Requires numpy and pandas; missing dependencies are never installed automatically.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError as error:
    raise SystemExit(f"Missing dependency: {error.name}. Install it manually.")

# ---- Configuration ---------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = ROOT / "models/twolayers_10-random-seeds/checkpoint"
DATA_DIR = ROOT / "data/processed"
AUDIT_DIR = ROOT / "analysis/mixed_effects_logits/output/preprocessing"
DATASETS = ("huang", "wang_small", "wang_full")
SEEDS = (7, 42, 88, 123, 200, 314, 456, 555, 789, 999)
HIDDEN_DIM = 22
EPOCH = 11
CHUNK_ROWS = 200_000
TOLERANCE = 1e-10
CSV_ENCODING = "utf-8-sig"
EXPECTED_ITEMS = {"huang": (200, 200), "wang_small": (200, 200),
                  "wang_full": (1600, 1592)}
KEYS = ["Character", "Word"]
METRICS = ["target_logit", "max_non_target_logit", "logit_gap"]
READ_COLUMNS = ["Epoch", "Target Char", "Context Word", "Top1 Char",
                "Target Logit", "Top1 Logit", "Top2 Logit", "Entropy"]


# ---- Validate inputs and retain reproducible source identities --------------
def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# ---- Define competitors before averaging repeated positions and seeds -------
def aggregate_evaluations(paths):
    seeds = []
    reference_counts = None
    for seed, path in paths.items():
        require(path.is_file(), f"Missing evaluation: {path}")
        parts = []
        for chunk in pd.read_csv(path, usecols=READ_COLUMNS, chunksize=CHUNK_ROWS):
            selected = chunk.loc[chunk["Epoch"].eq(EPOCH)]
            if not selected.empty:
                parts.append(selected)
        require(bool(parts), f"Missing epoch {EPOCH}: {path}")
        frame = pd.concat(parts, ignore_index=True).rename(
            columns={"Target Char": "Character", "Context Word": "Word"})
        require(not frame[KEYS + ["Top1 Char"]].isna().any().any(),
                f"Missing character/context identities: {path}")
        numeric = ["Target Logit", "Top1 Logit", "Top2 Logit", "Entropy"]
        require(np.isfinite(frame[numeric].to_numpy()).all(), f"Nonfinite scores: {path}")
        require((frame["Top1 Logit"] >= frame["Top2 Logit"] - TOLERANCE).all(),
                f"Top-two ordering is inconsistent: {path}")
        require((frame["Target Logit"] <= frame["Top1 Logit"] + TOLERANCE).all(),
                f"Target exceeds top-one logit: {path}")
        correct = frame.Character.eq(frame["Top1 Char"])
        require(np.allclose(frame.loc[correct, "Target Logit"],
                            frame.loc[correct, "Top1 Logit"], atol=TOLERANCE, rtol=0),
                f"Target/top-one identity mismatch: {path}")
        frame["target_logit"] = frame["Target Logit"]
        # Identity, rather than target rank, also handles tied top scores.
        frame["max_non_target_logit"] = np.where(
            correct, frame["Top2 Logit"], frame["Top1 Logit"])
        frame["logit_gap"] = frame.target_logit - frame.max_non_target_logit
        grouped = frame.groupby(KEYS, sort=True)
        counts = grouped.size().rename("n_positions")
        if reference_counts is None:
            reference_counts = counts
        else:
            require(counts.equals(reference_counts), f"Seed coverage/position mismatch: {path}")
        values = grouped[METRICS + ["Entropy"]].mean().join(counts).reset_index()
        values["seed"] = seed
        seeds.append(values)
        print(f"Validated seed {seed}: {len(frame)} positions, {len(values)} items", flush=True)
    per_seed = pd.concat(seeds, ignore_index=True)
    grouped = per_seed.groupby(KEYS, sort=True)
    means = grouped[METRICS + ["Entropy"]].mean()
    means["n_seeds"] = grouped.seed.nunique()
    means["n_positions"] = grouped.n_positions.first()
    require(means.n_seeds.eq(len(SEEDS)).all(), "Incomplete seed coverage")
    require(np.allclose(means.target_logit - means.max_non_target_logit, means.logit_gap,
                        atol=TOLERANCE, rtol=0), "Averaged logit gap is inconsistent")
    return means.reset_index(), per_seed


# ---- Left-join without changing trial identities, order, or existing data ----
def merge_trials(dataset, source, means):
    require(not set(METRICS).intersection(source.columns),
            f"Input already contains logit columns: {dataset}")
    require(not source[KEYS].isna().any().any() and not source[KEYS].eq("").any().any(),
            f"Missing human keys: {dataset}")
    original_columns = source.columns.tolist()
    result = source.merge(means[KEYS + METRICS + ["Entropy"]], on=KEYS,
                          how="left", sort=False, validate="many_to_one")
    pd.testing.assert_frame_equal(source.reset_index(drop=True),
                                  result[original_columns].reset_index(drop=True),
                                  check_exact=True)
    # Entropy is independently re-extracted only to verify the same model/context.
    canonical_entropy = pd.to_numeric(result.entropy.replace("", np.nan), errors="raise")
    require(np.isclose(canonical_entropy, result.Entropy, atol=TOLERANCE,
                       rtol=0, equal_nan=True).all(),
            f"Evaluation entropy differs from canonical trial entropy: {dataset}")
    observed = result[METRICS].notna()
    require((observed.all(axis=1) | ~observed.any(axis=1)).all(),
            f"Partially missing logit metrics: {dataset}")
    finite = result.loc[observed.all(axis=1), METRICS]
    require(np.isfinite(finite.to_numpy()).all(), f"Invalid merged metrics: {dataset}")
    inventory = result[KEYS + METRICS].drop_duplicates()
    expected_total, expected_matched = EXPECTED_ITEMS[dataset]
    matched = int(inventory.target_logit.notna().sum())
    require(len(inventory) == expected_total and matched == expected_matched,
            f"Unexpected item coverage: {dataset}: {len(inventory)} total / {matched} matched")
    coverage = dict(dataset=dataset, n_trials=len(result), n_items=len(inventory),
                    n_matched_items=matched, n_missing_items=len(inventory) - matched,
                    n_missing_trials=int(result.target_logit.isna().sum()))
    missing = inventory.loc[inventory.target_logit.isna(), KEYS].copy()
    missing.insert(0, "dataset", dataset)
    return result[original_columns + METRICS], coverage, missing


# ---- Complete all scientific checks before writing the three trial files -----
def main():
    require(len(SEEDS) == len(set(SEEDS)) and len(SEEDS) > 0, "Invalid seeds")
    evaluations = {seed: EVALUATION_DIR /
                   f"evaluation_CLD_twolayers_hidden{HIDDEN_DIM}_seed{seed}.csv" for seed in SEEDS}
    trial_paths = {dataset: DATA_DIR / f"{dataset}_trials_with_entropy.csv" for dataset in DATASETS}
    for path in [*evaluations.values(), *trial_paths.values()]:
        require(path.is_file(), f"Missing input: {path}")
    source_hashes = {str(path.relative_to(ROOT)): sha256(path)
                     for path in [*evaluations.values(), *trial_paths.values()]}
    means, per_seed = aggregate_evaluations(evaluations)
    results, coverage, missing = {}, [], []
    for dataset, path in trial_paths.items():
        # Preserve literal original fields, including float precision and blank values.
        source = pd.read_csv(path, dtype=str, keep_default_na=False)
        results[dataset], counts, absent = merge_trials(dataset, source, means)
        coverage.append(counts)
        missing.append(absent)
    # Refuse mixed input snapshots if an evaluation changed during extraction.
    require(all(sha256(ROOT / path) == digest for path, digest in source_hashes.items()),
            "Inputs changed during extraction; rerun with stable files")
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    for dataset, frame in results.items():
        path = DATA_DIR / f"{dataset}_trials_with_logits.csv"
        frame.to_csv(path, index=False, encoding=CSV_ENCODING)
        print(f"Saved {path}", flush=True)
    means.to_csv(AUDIT_DIR / "item_logits.csv", index=False, encoding=CSV_ENCODING)
    per_seed.to_csv(AUDIT_DIR / "item_logits_by_seed.csv", index=False, encoding=CSV_ENCODING)
    pd.DataFrame(coverage).to_csv(AUDIT_DIR / "coverage.csv", index=False, encoding=CSV_ENCODING)
    pd.concat(missing, ignore_index=True).to_csv(
        AUDIT_DIR / "missing_items.csv", index=False, encoding=CSV_ENCODING)
    metadata = dict(created_utc=datetime.now(timezone.utc).isoformat(), hidden_dim=HIDDEN_DIM,
                    epoch=EPOCH, seeds=SEEDS, input_sha256=source_hashes,
                    aggregation="Within Character-Word/seed over positions; then equal seed mean",
                    logit_gap="target_logit - max_non_target_logit", tolerance=TOLERANCE,
                    output_sha256={dataset: sha256(DATA_DIR / f"{dataset}_trials_with_logits.csv")
                                   for dataset in DATASETS})
    (AUDIT_DIR / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
