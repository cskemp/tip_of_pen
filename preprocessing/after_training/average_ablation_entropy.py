"""
Step 02 (ablation): Average ep11 entropy across 10 seeds, per model_type
========================================================================
Produces the THREE standalone entropy files that tab_ablation.R consumes:
    data/ablation/full_hidden22_ep11.csv
    data/ablation/meaning_hidden22_ep11.csv
    data/ablation/sound_hidden22_ep11.csv

Each output has exactly the columns tab_ablation.R's load_entropy() reads:
    "Target Char", "Context Word", "Entropy"
where Entropy is the mean across seeds at the reported cell (hidden22, ep11).

This is NOT 01_extract_averaged_entropy.py. That one pivots to a wide
entropy_h{dim}_ep{epoch} block and merges into the trial files (for the
sensitivity heatmap). The ablation table instead wants one averaged value
per (Character, Word) per model_type, in the raw eval column names, and joins
them itself. So this script keeps the long format and does NOT touch trials.

IMPORTANT: full / meaning / sound MUST be averaged over the SAME seed set, or
the Full-vs-Meaning-vs-Sound comparison is not apples-to-apples. The per-type
"seeds found" print below makes any mismatch loud (e.g. the older full-model
eval only ran 7 seeds: 7, 88, 200, 314, 555, 789, 999).

Usage:
    python 02_average_ablation_entropy.py
"""

import os
import pandas as pd
import numpy as np

# ── Configuration ────────────────────────────────────────────────────
# full and the two ablations live in DIFFERENT checkpoint folders.
# The full folder also contains every epoch (1..25); EPOCH filtering below
# selects ep11, so the extra epochs are simply ignored.
FULL_DIR     = "models/twolayers_10-random-seeds/checkpoint"
ABLATION_DIR = "models/ablation_10-random-seeds/checkpoint"

SEEDS = [7, 42, 88, 123, 200, 314, 456, 555, 789, 999]
HIDDEN_DIM = 22
EPOCH = 11                       # the reported cell

# output model name -> (folder, filename token in evaluation_CLD_<token>_hidden..._seed....csv)
MODEL_TYPES = {
    "full":    {"dir": FULL_DIR,     "token": "twolayers"},
    "meaning": {"dir": ABLATION_DIR, "token": "meaning"},
    "sound":   {"dir": ABLATION_DIR, "token": "sound"},
}

OUTPUT_DIR = "data/ablation"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def average_one_model(eval_dir, token):
    """Average ep11 entropy across all available seeds for one model_type."""
    per_seed = []
    seeds_found = []

    for seed in SEEDS:
        fp = os.path.join(eval_dir, f"evaluation_CLD_{token}_hidden{HIDDEN_DIM}_seed{seed}.csv")
        if not os.path.exists(fp):
            print(f"    WARNING: missing {os.path.basename(fp)} -> seed {seed} skipped")
            continue

        df = pd.read_csv(fp, usecols=["Target Char", "Context Word", "Epoch", "Entropy"])
        df = df[df["Epoch"] == EPOCH].copy()
        if df.empty:
            print(f"    WARNING: seed {seed} has no rows at epoch {EPOCH} -> skipped")
            continue

        # match tab_ablation.R's distinct(.keep_all = TRUE): one row per (Char, Word)
        df = df.drop_duplicates(subset=["Target Char", "Context Word"], keep="first")
        df = df[["Target Char", "Context Word", "Entropy"]]
        per_seed.append(df)
        seeds_found.append(seed)

    if not per_seed:
        raise SystemExit(f"  No eval CSVs found for token '{token}' in {eval_dir}")

    # average across the seeds that were found
    stacked = pd.concat(per_seed, ignore_index=True)
    avg = (stacked
           .groupby(["Target Char", "Context Word"], as_index=False)["Entropy"]
           .mean())

    print(f"    seeds found ({len(seeds_found)}): {seeds_found}")
    print(f"    rows after averaging: {len(avg):,}")
    return avg, seeds_found


def main():
    print("Averaging ep11 entropy per model_type for the ablation table...\n")
    summary = {}

    for out_name, spec in MODEL_TYPES.items():
        eval_dir, token = spec["dir"], spec["token"]
        print(f"  [{out_name}]  {eval_dir}/evaluation_CLD_{token}_hidden{HIDDEN_DIM}_seed*.csv")
        avg, seeds_found = average_one_model(eval_dir, token)

        out_path = os.path.join(OUTPUT_DIR, f"{out_name}_hidden{HIDDEN_DIM}_ep{EPOCH}.csv")
        avg.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"    -> saved {out_path}\n")
        summary[out_name] = tuple(seeds_found)

    # ── consistency check across the three model types ──────────────────────
    print("=" * 60)
    seed_sets = set(summary.values())
    if len(seed_sets) == 1:
        print(f"OK: full / meaning / sound all averaged over the SAME seeds "
              f"({len(next(iter(seed_sets)))}).")
    else:
        print("!!! SEED MISMATCH across model types -- comparison NOT apples-to-apples:")
        for k, v in summary.items():
            print(f"      {k:8s}: {len(v)} seeds {list(v)}")
        print("    Fix before running tab_ablation.R: complete the missing seeds, "
              "or restrict SEEDS to the common set.")
    print("=" * 60)
    print("\nDone. In tab_ablation.R, change the three EVAL_*_FILE paths from "
          "_ep5 to _ep11 (nothing else).")


if __name__ == "__main__":
    main()
