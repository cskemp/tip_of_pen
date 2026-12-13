"""Compare complete model evaluation updates with retained original CSVs.

Run: python -X utf8 analysis/activation_top/03_audit_evaluation_update.py
Reads all new two-hidden-layer CSVs and the original random3/random7 CSVs.
Writes per-file audits, bounded mismatch examples and completion metadata.
No inference, training, behavioral fitting or new association analysis.
Requires pandas and NumPy; dependencies are never installed automatically.
"""

import csv
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import zip_longest
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError as error:
    raise SystemExit(f"Missing dependency: {error.name}. Install it manually.")

# ---- Configuration ---------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
NEW_DIR = ROOT / "models/twolayers_10-random-seeds/checkpoint"
OLD_DIRS = {"random3": ROOT / "models/twolayers_3-random-seeds/checkpoint",
            "random7": ROOT / "models/twolayers_7-random-seeds/checkpoint"}
RANDOM3_SEEDS = {42, 123, 456}
SEEDS = [7, 42, 88, 123, 200, 314, 456, 555, 789, 999]
DIMENSIONS = [4, 8, 10, 12, 14, 16, 20, 22, 24, 26, 28, 32, 64, 128, 256]
EPOCHS = list(range(1, 26))
EXPECTED_POSITIONS_PER_EPOCH = 106844
VOCABULARY_SIZE = 4677
CHUNK_ROWS = 100_000
MAX_WORKERS = 4
RESUME_COMPLETED_FILES = True
FINGERPRINT_BLOCK_BYTES = 8 * 1024 * 1024
MAX_EXAMPLES_PER_FILE = 5
ROUNDING_TOLERANCE = 0.00015
OUTPUT_DIR = ROOT / "analysis/activation_top/output/evaluation_audit_20261013"
FILE_PATTERN = re.compile(r"evaluation_CLD_twolayers_hidden(\d+)_seed(\d+)\.csv$")
OLD_COLUMNS = ["Epoch", "Context Word", "Target Char", "Frequency", "Is Correct",
               "Target Rank", "Top1 Char", "Top2 Char", "Entropy", "Top1 Logit",
               "Top2 Logit", "Logit Gap", "Top1 Prob", "Top2 Prob", "Prob Gap"]
NUMERIC_COLUMNS = ["Frequency", "Target Rank", "Entropy", "Top1 Logit", "Top2 Logit",
                   "Logit Gap", "Top1 Prob", "Top2 Prob", "Prob Gap", "Target Logit"]

# ---- Inventory and schema validation ---------------------------------------
def header(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return next(csv.reader(stream))


def inventory():
    expected = {(dim, seed) for dim in DIMENSIONS for seed in SEEDS}
    paths = sorted(NEW_DIR.glob("evaluation_CLD_twolayers_*.csv"))
    found = set()
    pairs = []
    for path in paths:
        match = FILE_PATTERN.fullmatch(path.name)
        if match is None:
            raise ValueError(f"Unexpected filename: {path.name}")
        dim, seed = map(int, match.groups())
        found.add((dim, seed))
        old_dir = OLD_DIRS["random3" if seed in RANDOM3_SEEDS else "random7"]
        old_path = old_dir / path.name
        if not old_path.is_file():
            raise FileNotFoundError(f"Missing original: {old_path}")
        if header(old_path) != OLD_COLUMNS:
            raise ValueError(f"Unexpected original columns: {old_path}")
        columns = header(path)
        if len(columns) != len(OLD_COLUMNS) + 1 or columns.count("Target Logit") != 1:
            raise ValueError(f"Expected exactly one new Target Logit column: {path}")
        if [column for column in columns if column != "Target Logit"] != OLD_COLUMNS:
            raise ValueError(f"Original column names/order changed: {path}")
        pairs.append((path, old_path, dim, seed))
    if found != expected:
        raise ValueError(f"Grid mismatch; missing={expected-found}; extra={found-expected}")
    return pairs


# ---- Compare every existing value and validate the additional target output --
def audit_pair(pair):
    new_path, old_path, dim, seed = pair
    result = {"file": new_path.name, "hidden_dim": dim, "seed": seed,
              "old_path": str(old_path), "new_bytes": new_path.stat().st_size,
              "old_bytes": old_path.stat().st_size, "rows": 0}
    counts = Counter()
    mismatches = Counter()
    max_differences = Counter()
    target_checks = Counter()
    examples = []
    new_reader = pd.read_csv(new_path, chunksize=CHUNK_ROWS, float_precision="round_trip")
    old_reader = pd.read_csv(old_path, chunksize=CHUNK_ROWS, float_precision="round_trip")
    try:
        for new, old in zip_longest(new_reader, old_reader):
            if new is None or old is None or len(new) != len(old):
                raise ValueError("Different row count/chunk alignment")
            # No tolerance for old values: these should be the same exported decimals.
            same = new[OLD_COLUMNS].eq(old) | (new[OLD_COLUMNS].isna() & old.isna())
            for column in OLD_COLUMNS:
                bad = ~same[column]
                mismatches[column] += int(bad.sum())
                if column in NUMERIC_COLUMNS and bad.any():
                    difference = (new[column] - old[column]).abs().max()
                    max_differences[column] = max(max_differences[column], float(difference))
            row_bad = ~same.all(axis=1)
            target_checks["old_rows_with_any_difference"] += int(row_bad.sum())
            if row_bad.any() and len(examples) < MAX_EXAMPLES_PER_FILE:
                for index in new.index[row_bad][:MAX_EXAMPLES_PER_FILE-len(examples)]:
                    changed = [column for column in OLD_COLUMNS if not same.loc[index, column]]
                    examples.append({"file": new_path.name, "row_number": int(index) + 2,
                                     "epoch": int(new.loc[index, "Epoch"]),
                                     "word": new.loc[index, "Context Word"],
                                     "target": new.loc[index, "Target Char"],
                                     "changed_columns": changed,
                                     "old_values": {column: old.loc[index, column] for column in changed},
                                     "new_values": {column: new.loc[index, column] for column in changed}})
            result["rows"] += len(new)
            counts.update(new.Epoch.value_counts().to_dict())
            values = new[NUMERIC_COLUMNS].to_numpy(dtype=float)
            target_checks["nonfinite_numeric_cells"] += int((~np.isfinite(values)).sum())
            rank = new["Target Rank"]
            target = new["Target Logit"]
            first, second = new["Top1 Logit"], new["Top2 Logit"]
            target_checks["invalid_rank"] += int((~rank.between(1, VOCABULARY_SIZE) | rank.mod(1).ne(0)).sum())
            target_checks["rank1_target_mismatch"] += int((rank.eq(1) & target.ne(first)).sum())
            target_checks["rank2_target_mismatch"] += int((rank.eq(2) & target.ne(second)).sum())
            target_checks["rank3plus_target_above_second"] += int((rank.ge(3) & target.gt(second + ROUNDING_TOLERANCE)).sum())
            target_checks["target_above_maximum"] += int(target.gt(first + ROUNDING_TOLERANCE).sum())
            target_checks["logit_order_violation"] += int(first.lt(second).sum())
            target_checks["correctness_identity_violation"] += int(new["Is Correct"].ne(new["Target Char"].eq(new["Top1 Char"])).sum())
            # argsort and topk may choose different identities at an exact tie.
            rank_correctness = rank.eq(1).ne(new["Is Correct"])
            permissible_tie = rank.eq(1) & ~new["Is Correct"] & target.eq(first)
            target_checks["rank_correctness_violation"] += int((rank_correctness & ~permissible_tie).sum())
            target_checks["missing_item_keys"] += int(new[["Context Word", "Target Char"]].isna().any(axis=1).sum())
            for name, mask in [("rank1_rows", rank.eq(1)), ("rank2_rows", rank.eq(2)), ("rank3plus_rows", rank.ge(3))]:
                target_checks[name] += int(mask.sum())
        result["epochs_complete"] = dict(counts) == {epoch: EXPECTED_POSITIONS_PER_EPOCH for epoch in EPOCHS}
        result["old_values_identical"] = not any(mismatches.values())
        count_names = {"rank1_rows", "rank2_rows", "rank3plus_rows"}
        result["new_target_checks_pass"] = not any(value for name, value in target_checks.items() if name not in count_names and name != "old_rows_with_any_difference")
        result["passed"] = bool(result["epochs_complete"] and result["old_values_identical"] and result["new_target_checks_pass"])
        result.update(target_checks)
        result["mismatches_by_column"] = dict(mismatches)
        result["maximum_numeric_differences"] = dict(max_differences)
    except Exception as error:
        result["passed"] = False
        result["error"] = str(error)
    return result, examples


# ---- Streaming fingerprints avoid materializing unchanged old columns -------
def ordered_fingerprint(path, remove_target=False):
    digest = hashlib.sha256()
    quoted = False
    rows = 0
    with path.open("rb") as stream:
        columns = next(csv.reader([stream.readline().decode("utf-8-sig")]))
        pattern = None
        if remove_target:
            index = columns.index("Target Logit")
            if index == len(columns) - 1:
                pattern = re.compile(rb"(?m),[^,\n]*$")
            else:
                pattern = re.compile(rb"(?m)^((?:[^,\n]*,){" + str(index).encode() + rb"})[^,\n]*,")
        remainder = b""
        while True:
            block = stream.read(FINGERPRINT_BLOCK_BYTES)
            if not block:
                if remainder:
                    raise ValueError(f"Expected newline-terminated CSV: {path}")
                break
            block = remainder + block
            end = block.rfind(b"\n") + 1
            body, remainder = block[:end], block[end:]
            body = body.replace(b"\r\n", b"\n")
            quoted |= b'"' in body
            rows += body.count(b"\n")
            if pattern is not None:
                body = pattern.sub(b"" if index == len(columns) - 1 else rb"\1", body)
            digest.update(body)
    return digest.hexdigest(), rows, quoted


def audit_pair_fast(pair):
    new_path, old_path, dim, seed = pair
    try:
        old_hash, old_rows, old_quoted = ordered_fingerprint(old_path)
        new_hash, new_rows, new_quoted = ordered_fingerprint(new_path, remove_target=True)
        # Quoted fields or different fingerprints need full CSV-aware comparison.
        if old_quoted or new_quoted or old_hash != new_hash or old_rows != new_rows:
            return audit_pair(pair)
        counts = Counter()
        checks = Counter()
        columns = ["Epoch", "Target Rank", "Target Logit", "Top1 Logit", "Top2 Logit"]
        for frame in pd.read_csv(new_path, usecols=columns, chunksize=CHUNK_ROWS,
                                 float_precision="round_trip"):
            counts.update(frame.Epoch.value_counts().to_dict())
            checks["nonfinite_numeric_cells"] += int((~np.isfinite(frame.to_numpy(dtype=float))).sum())
            rank, target = frame["Target Rank"], frame["Target Logit"]
            first, second = frame["Top1 Logit"], frame["Top2 Logit"]
            checks["invalid_rank"] += int((~rank.between(1, VOCABULARY_SIZE) | rank.mod(1).ne(0)).sum())
            checks["rank1_target_mismatch"] += int((rank.eq(1) & target.ne(first)).sum())
            checks["rank2_target_mismatch"] += int((rank.eq(2) & target.ne(second)).sum())
            checks["rank3plus_target_above_second"] += int((rank.ge(3) & target.gt(second + ROUNDING_TOLERANCE)).sum())
            checks["target_above_maximum"] += int(target.gt(first + ROUNDING_TOLERANCE).sum())
            checks["logit_order_violation"] += int(first.lt(second).sum())
            for name, mask in [("rank1_rows", rank.eq(1)), ("rank2_rows", rank.eq(2)), ("rank3plus_rows", rank.ge(3))]:
                checks[name] += int(mask.sum())
        count_names = {"rank1_rows", "rank2_rows", "rank3plus_rows"}
        valid_target = not any(value for name, value in checks.items() if name not in count_names)
        complete = dict(counts) == {epoch: EXPECTED_POSITIONS_PER_EPOCH for epoch in EPOCHS}
        result = {"file": new_path.name, "hidden_dim": dim, "seed": seed, "old_path": str(old_path),
                  "new_bytes": new_path.stat().st_size, "old_bytes": old_path.stat().st_size,
                  "rows": new_rows, "epochs_complete": complete, "old_values_identical": True,
                  "new_target_checks_pass": valid_target, "passed": complete and valid_target,
                  "old_rows_with_any_difference": 0, "comparison_method": "ordered CSV-field SHA256; original columns only; LF-normalized",
                  "old_fingerprint": old_hash, "new_projected_fingerprint": new_hash}
        result.update(checks)
        return result, []
    except Exception as error:
        return {"file": new_path.name, "hidden_dim": dim, "seed": seed, "rows": 0,
                "passed": False, "error": str(error)}, []


# ---- Write evidence progressively and signal completed scope ----------------
def main():
    pairs = inventory()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results, examples = [], []
    # Reuse completed fingerprint audits only while both input files are unchanged.
    progress_path = OUTPUT_DIR / "per_file_audit.csv"
    if RESUME_COMPLETED_FILES and progress_path.is_file():
        cached = pd.read_csv(progress_path).to_dict("records")
        by_name = {result["file"]: result for result in cached}
        remaining = []
        for pair in pairs:
            new_path, old_path, _, _ = pair
            result = by_name.get(new_path.name)
            if (result is not None and result.get("passed") is True
                    and result.get("old_fingerprint") == result.get("new_projected_fingerprint")
                    and result.get("comparison_method") == "ordered CSV-field SHA256; original columns only; LF-normalized"
                    and result.get("new_bytes") == new_path.stat().st_size
                    and result.get("old_bytes") == old_path.stat().st_size
                    and max(new_path.stat().st_mtime_ns, old_path.stat().st_mtime_ns) <= progress_path.stat().st_mtime_ns):
                results.append(result)
            else:
                remaining.append(pair)
        pending = remaining
    else:
        pending = pairs
    print(f"Auditing {len(pairs)} files against retained originals; workers={MAX_WORKERS}", flush=True)
    print(f"Already verified unchanged inputs: {len(results)} files; remaining: {len(pending)}", flush=True)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(audit_pair_fast, pair) for pair in pending]
        for future in as_completed(futures):
            result, differences = future.result()
            results.append(result)
            examples.extend(differences)
            print(f"{len(results)}/{len(pairs)} {result['file']}: passed={result['passed']}, rows={result['rows']}, changed_rows={result.get('old_rows_with_any_difference', 'unknown')}", flush=True)
            pd.DataFrame(results).to_csv(OUTPUT_DIR / "per_file_audit.csv", index=False)
    results.sort(key=lambda result: (result["hidden_dim"], result["seed"]))
    (OUTPUT_DIR / "per_file_details.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    # NumPy scalars in exceptional mismatch examples need explicit serialization.
    (OUTPUT_DIR / "difference_examples.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False, default=lambda value: value.item()), encoding="utf-8")
    summary = {"date": "2026-10-13", "files": len(results), "passed_files": sum(result["passed"] for result in results),
               "rows": sum(result["rows"] for result in results),
               "changed_old_rows": sum(result.get("old_rows_with_any_difference", 0) for result in results),
               "scope": "All 150 complete two-hidden-layer evaluation CSVs; 20 co-located ablation files excluded.",
               "comparison": "Every row and all 15 original columns: SHA256 of ordered CSV field text after removing Target Logit and normalizing line endings. Quoted fields or differing fingerprints fall back to exact round-trip CSV comparison.",
               "limits": "Target ranks 1/2 are directly checked; rank>=3 has finite/rank-order checks only, not an independent .pth recomputation.",
               "all_passed": all(result["passed"] for result in results)}
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)
    if not summary["all_passed"]:
        raise SystemExit("Audit detected differences or invalid target values; inspect saved evidence.")


if __name__ == "__main__":
    main()
