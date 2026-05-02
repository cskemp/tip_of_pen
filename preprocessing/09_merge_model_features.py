"""
09_merge_model_features.py
==========================
Merge character-level model features into the trial-level analysis files.

Merges:
  1. Crowdedness (from 08_compute_crowdedness.py)
  2. Type frequency (from 07_compute_type_frequency.py)

Input:  data/processed/crowdedness_optimal_lambda.csv
        data/processed/type_frequency.csv
        data/processed/huang_trials.csv
        data/processed/wang_full_trials.csv
        data/processed/wang_small_trials.csv

Output: Updates the same trial files (adds new columns).

Usage:
    python preprocessing/09_merge_model_features.py
"""

import pandas as pd
import os

# ==========================================
# CONFIGURATION
# ==========================================
CROWDEDNESS_CSV    = "data/processed/crowdedness_optimal_lambda.csv"
TYPE_FREQ_CSV      = "data/processed/type_frequency.csv"

TRIAL_FILES = [
    "data/processed/huang_trials.csv",
    "data/processed/wang_full_trials.csv",
    "data/processed/wang_small_trials.csv",
]

CROWD_COLS = [
    "sem_crowdedness", "log_sem_crowdedness",
    "sound_crowdedness", "log_sound_crowdedness",
]

TYPE_FREQ_COLS = [
    "type_frequency", "log_type_frequency",
]

# ==========================================
# MAIN
# ==========================================
def main():
    print("Merging model features into trial-level files...\n")

    # --- Load crowdedness (character + word level) ---
    df_crowd = None
    if os.path.exists(CROWDEDNESS_CSV):
        df_crowd = pd.read_csv(CROWDEDNESS_CSV)
        df_crowd = df_crowd.rename(columns={"character": "Character", "word": "Word"})
        print(f"  Crowdedness: {len(df_crowd)} character-word pairs")
    else:
        print(f"  WARNING: {CROWDEDNESS_CSV} not found — skipping crowdedness")

    # --- Load type frequency (character level) ---
    df_tf = None
    if os.path.exists(TYPE_FREQ_CSV):
        df_tf = pd.read_csv(TYPE_FREQ_CSV)
        df_tf = df_tf.rename(columns={"character": "Character"})
        print(f"  Type frequency: {len(df_tf)} characters")
    else:
        print(f"  WARNING: {TYPE_FREQ_CSV} not found — skipping type frequency")

    # --- Merge into each trial file ---
    for fpath in TRIAL_FILES:
        if not os.path.exists(fpath):
            print(f"\n  SKIP: {fpath} not found")
            continue

        df = pd.read_csv(fpath)
        fname = os.path.basename(fpath)
        print(f"\n  {fname}: {len(df)} trials")

        # Drop existing columns if re-running
        drop_cols = [c for c in CROWD_COLS + TYPE_FREQ_COLS if c in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)

        # Merge crowdedness (by Character + Word)
        if df_crowd is not None:
            df = df.merge(
                df_crowd[["Character", "Word"] + CROWD_COLS],
                on=["Character", "Word"], how="left",
            )
            n_na = df["sem_crowdedness"].isna().sum()
            print(f"    Crowdedness: {len(df) - n_na} matched, {n_na} missing")

        # Merge type frequency (by Character only)
        if df_tf is not None:
            df = df.merge(
                df_tf[["Character"] + TYPE_FREQ_COLS],
                on="Character", how="left",
            )
            n_na = df["type_frequency"].isna().sum()
            print(f"    Type frequency: {len(df) - n_na} matched, {n_na} missing")

        df.to_csv(fpath, index=False, encoding="utf-8-sig")
        print(f"    Saved → {fpath} ({len(df.columns)} columns)")

    print("\n✅ Done!")


if __name__ == "__main__":
    main()
