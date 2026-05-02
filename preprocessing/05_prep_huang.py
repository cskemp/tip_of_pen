"""
05_prep_huang.py
================
Prepare Huang et al. (2021) trial-level data for mixed-effects analysis.

Merges:
  1. Trial-level behavioral data (Data sheet: 64 subjects × 200 items)
  2. Item-to-character mapping (Materials sheet: item → character + context word)
  3. Model entropy from MP2CNet evaluation (character + word → entropy)

Coding decisions:
  - TOP analysis: CW (TOP=0) vs PTOP+NTOP (TOP=1). Excludes InCW, DK.
    Both PTOP and NTOP are genuine TOP states (participant correctly selected
    the target in forced-choice). PTOP/NTOP only differ in partial orthographic
    access. This matches Huang 2021's reported TOP rate of 19%.
  - RT analysis: CW trials only, Latency > 0.
  - All filtering done via flag columns; raw data preserved.

Output: data/processed/huang_trials.csv
        One row per trial (subject × item), all variables raw (not centered).

Usage:
    python preprocessing/05_prep_huang.py
"""

import pandas as pd
import numpy as np
import os

# ==========================================
# CONFIGURATION
# ==========================================
# Input
HUANG_XLSX      = "data/raw/huang2021/huanglxwc_tip_of_pen.xlsx"
SHEET_DATA      = "Data"
SHEET_MATERIALS = "Materials"
EVALUATION_CSV  = "data/processed/model_hidden22_ep5.csv"  # model entropy from evaluate_model.py

# Output
OUTPUT_FILE = "data/processed/huang_trials.csv"

# ==========================================
# 1. Load behavioral data
# ==========================================
print("Step 1: Loading Huang behavioral data...")
df_data = pd.read_excel(HUANG_XLSX, sheet_name=SHEET_DATA)
df_mat = pd.read_excel(HUANG_XLSX, sheet_name=SHEET_MATERIALS)

print(f"  Data sheet: {df_data.shape[0]} trials ({df_data['Subject'].nunique()} subjects × {df_data['Item'].nunique()} items)")
print(f"  Materials sheet: {df_mat.shape[0]} items")

# ==========================================
# 2. Merge item → character + context word
# ==========================================
print("Step 2: Merging item-character mapping...")
# Materials has 210 items; items 201-210 are practice items not in Data
df_mat = df_mat[df_mat["Item"] <= 200].copy()

df = df_data.merge(df_mat[["Item", "Character", "Word"]], on="Item", how="left")

# Verify merge
n_missing = df["Character"].isna().sum()
if n_missing > 0:
    print(f"  WARNING: {n_missing} trials missing character mapping!")
else:
    print(f"  All {len(df)} trials matched successfully.")

# ==========================================
# 3. Merge model entropy
# ==========================================
print("Step 3: Merging model entropy...")
if os.path.exists(EVALUATION_CSV):
    df_eval = pd.read_csv(EVALUATION_CSV)

    # The evaluation file has one row per character-in-word in the full CLD.
    # We need to match by (character, context_word).
    df_entropy = df_eval[["Target Char", "Context Word", "Entropy"]].copy()
    df_entropy = df_entropy.rename(columns={"Target Char": "Character", "Context Word": "Word", "Entropy": "entropy"})

    # Some characters may appear in the same word multiple times (rare).
    # Take the row matching the character (should be unique per char+word).
    df_entropy = df_entropy.drop_duplicates(subset=["Character", "Word"], keep="first")

    df = df.merge(df_entropy, on=["Character", "Word"], how="left")

    n_entropy_na = df["entropy"].isna().sum()
    if n_entropy_na > 0:
        print(f"  WARNING: {n_entropy_na} trials missing entropy ({n_entropy_na / len(df) * 100:.1f}%)")
        # Show which characters are missing
        missing = df[df["entropy"].isna()][["Character", "Word"]].drop_duplicates()
        print(f"  Missing characters: {missing.to_dict('records')[:10]}")
    else:
        print(f"  Entropy merged for all {len(df)} trials.")
else:
    print(f"  WARNING: {EVALUATION_CSV} not found. Entropy column will be NaN.")
    print(f"  Run 'python models/evaluate_model.py' first.")
    df["entropy"] = np.nan

# ==========================================
# 4. Create analysis variables
# ==========================================
print("Step 4: Creating analysis variables...")

# 4a. TOP binary outcome: CW=0, PTOP/NTOP=1
#     Eligible trials: CW + PTOP + NTOP
#     Both PTOP and NTOP are TOP states (correctly selected target in forced-choice)
#     PTOP = TOP with partial orthographic access; NTOP = TOP without
#     This matches Huang 2021's reported TOP rate of ~19%
df["top_binary"] = np.where(df["Response"] == "CW", 0,
                   np.where(df["Response"].isin(["PTOP", "NTOP"]), 1, np.nan))
df["top_eligible"] = df["Response"].isin(["CW", "PTOP", "NTOP"])

# 4b. RT eligibility: CW trials with Latency > 0
df["log_rt"] = np.where(df["Latency"] > 0, np.log(df["Latency"]), np.nan)
df["rt_eligible"] = (df["Response"] == "CW") & (df["Latency"] > 0)

# 4c. Rename covariates for clarity
df = df.rename(columns={
    "Subject": "subject",
    "Item": "item",
    "Response": "response",
    "Latency": "rt",
    "FreqCount": "log_freq",          # already log-transformed in original data
    "AoA": "aoa",
    "zwFamiliarity": "context_familiarity",  # z-scored word familiarity
    "SRO": "phonetic_radical_order",   # 0 or 1 (recode to ±0.5 in analysis)
    "zRegularity": "regularity",       # z-scored spelling regularity
    "nStroke": "n_stroke",
    "Gender": "gender",
})

# 4d. Select and order columns for output
#     Keep only what's needed for mixed-effects models.
#     Everything else is always available in the raw xlsx.
output_cols = [
    # --- Trial identifiers ---
    "subject", "item", "Character", "Word",
    # --- Dependent variables ---
    "response", "top_binary", "top_eligible",
    "rt", "log_rt", "rt_eligible",
    # --- Model predictor ---
    "entropy",
    # --- Covariates (Huang 2021 significant predictors) ---
    "log_freq", "aoa", "context_familiarity",
    "phonetic_radical_order", "regularity", "n_stroke",
    # --- Subject-level (included in Huang 2021 models) ---
    "gender",
]

df_out = df[output_cols].copy()

# ==========================================
# 5. Save
# ==========================================
os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
df_out.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

# ==========================================
# 6. Summary
# ==========================================
print(f"\n{'='*60}")
print(f"OUTPUT: {OUTPUT_FILE}")
print(f"{'='*60}")
print(f"  Total trials:       {len(df_out)}")
print(f"  Subjects:           {df_out['subject'].nunique()}")
print(f"  Items:              {df_out['item'].nunique()}")
print(f"")
print(f"  --- Response breakdown ---")
print(f"  {df_out['response'].value_counts().to_string()}")
print(f"")
print(f"  --- TOP analysis (top_eligible=True) ---")
n_top = df_out.loc[df_out["top_eligible"], "top_binary"]
print(f"  Eligible trials:    {n_top.count()}")
print(f"  CW (TOP=0):         {(n_top == 0).sum()}")
print(f"  TOP (TOP=1):        {(n_top == 1).sum()} (PTOP + NTOP)")
print(f"  TOP rate:            {n_top.mean():.3f}")
print(f"")
print(f"  --- RT analysis (rt_eligible=True) ---")
rt_trials = df_out.loc[df_out["rt_eligible"], "log_rt"]
print(f"  Eligible trials:    {rt_trials.count()}")
print(f"  Mean RT (ms):       {df_out.loc[df_out['rt_eligible'], 'rt'].mean():.1f}")
print(f"  Mean log(RT):       {rt_trials.mean():.3f}")
print(f"")
if "entropy" in df_out.columns and df_out["entropy"].notna().any():
    print(f"  --- Model entropy ---")
    print(f"  Entropy coverage:   {df_out['entropy'].notna().sum()}/{len(df_out)} trials")
    print(f"  Mean entropy:       {df_out['entropy'].mean():.4f}")
print(f"{'='*60}")
print("✅ Done!")
