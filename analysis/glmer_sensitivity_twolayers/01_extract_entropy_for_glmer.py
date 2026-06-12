"""
Step 1: Prepare Trial Data with Entropy (3 Random Seeds)
=========================================================
For each seed, extract character-level entropy for all surviving
hidden_dim × epoch combinations and merge into trial-level CSVs.

Output:
  - huang_trials_seed42.csv, huang_trials_seed123.csv, huang_trials_seed456.csv
  - wang_small_trials_seed42.csv, wang_small_trials_seed123.csv, wang_small_trials_seed456.csv

Each file = original trial data + entropy columns named entropy_h{dim}_ep{epoch}.
These files are uploaded to Spartan for the R glmer analysis.
"""

import os, re, glob
import pandas as pd

# ── Configuration ────────────────────────────────────────────────────
EVAL_DIR = "models/twolayers_3-random-seeds/checkpoint"
SEEDS = [42, 123, 456]
HIDDEN_DIMS = [8, 10, 12, 14, 16, 20, 22, 24, 26, 28, 32]
EPOCHS = range(1, 26)

TRIAL_FILES = {
    "huang": "data/processed/huang_trials.csv",
    "wang_small": "data/processed/wang_small_trials.csv",
}

OUTPUT_DIR = "analysis/glmer_sensitivity_twolayers/output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 1. Extract entropy from evaluation CSVs ─────────────────────────
def extract_entropy_wide(eval_dir, seed, hidden_dims, epochs):
    """
    For a given seed, read all evaluation CSVs and pivot entropy
    into wide format: rows = (Character, Word), columns = entropy_h{dim}_ep{epoch}.
    """
    all_frames = []

    for h in hidden_dims:
        filepath = os.path.join(eval_dir, f"evaluation_CLD_twolayers_hidden{h}_seed{seed}.csv")
        if not os.path.exists(filepath):
            print(f"  WARNING: {filepath} not found, skipping")
            continue

        df = pd.read_csv(filepath, usecols=["Target Char", "Context Word", "Epoch", "Entropy"])
        df = df.rename(columns={"Target Char": "Character", "Context Word": "Word"})

        # Filter to requested epochs
        df = df[df["Epoch"].isin(epochs)].copy()

        # Create column name
        df["col_name"] = "entropy_h" + str(h) + "_ep" + df["Epoch"].astype(str)

        all_frames.append(df)

    df_all = pd.concat(all_frames, ignore_index=True)

    # Pivot to wide format
    df_wide = df_all.pivot_table(
        index=["Character", "Word"],
        columns="col_name",
        values="Entropy",
        aggfunc="first"
    ).reset_index()

    return df_wide


# ── MAIN ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    for seed in SEEDS:
        print(f"\n{'='*60}")
        print(f"  SEED = {seed}")
        print(f"{'='*60}")

        # Extract entropy
        print("  Extracting entropy...")
        df_entropy_wide = extract_entropy_wide(EVAL_DIR, seed, HIDDEN_DIMS, EPOCHS)
        entropy_cols = [c for c in df_entropy_wide.columns if c.startswith("entropy_h")]
        print(f"  Characters: {len(df_entropy_wide)}")
        print(f"  Entropy columns: {len(entropy_cols)}")

        # Merge into each trial file
        for dataset_name, trial_path in TRIAL_FILES.items():
            print(f"\n  Processing: {dataset_name}")

            df_trials = pd.read_csv(trial_path)
            print(f"    Original: {len(df_trials):,} rows × {len(df_trials.columns)} cols")

            df_merged = df_trials.merge(
                df_entropy_wide,
                on=["Character", "Word"],
                how="left"
            )

            # Check merge
            n_missing = df_merged[entropy_cols[0]].isna().sum()
            if n_missing > 0:
                print(f"    ⚠ {n_missing} trials have missing entropy")
            else:
                print(f"    ✓ All trials matched")

            print(f"    Merged: {len(df_merged):,} rows × {len(df_merged.columns)} cols")

            # Save
            out_name = f"{dataset_name}_trials_seed{seed}.csv"
            out_path = os.path.join(OUTPUT_DIR, out_name)
            df_merged.to_csv(out_path, index=False)
            size_mb = os.path.getsize(out_path) / 1e6
            print(f"    → Saved {out_path} ({size_mb:.1f} MB)")

    print(f"\n✅ Done! {len(SEEDS)} seeds × {len(TRIAL_FILES)} datasets = {len(SEEDS) * len(TRIAL_FILES)} files saved.")