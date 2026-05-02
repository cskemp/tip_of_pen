#!/usr/bin/env python3
"""
merge_crowdedness_freq.py

Purpose: Merge frequency-weighted crowdedness columns from the crowdedness CSV
         into the three trial-level data files (huang, wang_small, wang_full).

         After running, each trial CSV will have 4 new columns:
           - sem_crowdedness_freq
           - log_sem_crowdedness_freq
           - sound_crowdedness_freq
           - log_sound_crowdedness_freq

Input:   data/processed/crowdedness_optimal_lambda.csv
         data/processed/{huang,wang_small,wang_full}_trials.csv

Output:  Overwrites the trial CSVs in place (backs up originals first).

Usage:   python merge_crowdedness_freq.py
"""

import pandas as pd
import shutil
from pyprojroot.here import here

# ── Configuration ────────────────────────────────────────────────────────────

CROWDEDNESS_FILE = here("data/processed/crowdedness_optimal_lambda.csv")

TRIAL_FILES = {
    "huang":      here("data/processed/huang_trials.csv"),
    "wang_small": here("data/processed/wang_small_trials.csv"),
    "wang_full":  here("data/processed/wang_full_trials.csv"),
}

# Columns to merge from crowdedness CSV
COLS_TO_MERGE = [
    "sem_crowdedness_freq",
    "log_sem_crowdedness_freq",
    "sound_crowdedness_freq",
    "log_sound_crowdedness_freq",
]

# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    # Load crowdedness data
    print(f"Loading crowdedness: {CROWDEDNESS_FILE}")
    crowd_df = pd.read_csv(CROWDEDNESS_FILE)
    print(f"  Rows: {len(crowd_df)}, Columns: {list(crowd_df.columns)}")

    # Keep only merge key + target columns
    merge_cols = ["Character", "Word"] + COLS_TO_MERGE
    missing = [c for c in merge_cols if c not in crowd_df.columns]
    if missing:
        raise ValueError(f"Missing columns in crowdedness CSV: {missing}")

    crowd_subset = crowd_df[merge_cols].drop_duplicates(subset=["Character", "Word"])
    print(f"  Unique (Character, Word) pairs: {len(crowd_subset)}")

    # Merge into each trial file
    for name, path in TRIAL_FILES.items():
        print(f"\nProcessing {name}: {path}")
        df = pd.read_csv(path)
        n_before = len(df)
        cols_before = list(df.columns)

        # Drop existing freq-weighted columns if re-running
        existing = [c for c in COLS_TO_MERGE if c in df.columns]
        if existing:
            print(f"  Dropping existing columns: {existing}")
            df = df.drop(columns=existing)

        # Backup original
        backup_path = str(path).replace(".csv", "_backup.csv")
        shutil.copy2(path, backup_path)
        print(f"  Backup saved: {backup_path}")

        # Merge
        df = df.merge(crowd_subset, on=["Character", "Word"], how="left")

        # Verify
        n_after = len(df)
        assert n_after == n_before, f"Row count changed: {n_before} → {n_after}"

        n_matched = df[COLS_TO_MERGE[0]].notna().sum()
        n_missing = df[COLS_TO_MERGE[0]].isna().sum()
        print(f"  Rows: {n_after}")
        print(f"  Matched: {n_matched} ({100*n_matched/n_after:.1f}%)")
        if n_missing > 0:
            print(f"  Missing: {n_missing} ({100*n_missing/n_after:.1f}%)")

        # Save
        df.to_csv(path, index=False)
        print(f"  ✓ Saved: {path}")

    print("\n✓ All trial files updated with frequency-weighted crowdedness.")


if __name__ == "__main__":
    main()
