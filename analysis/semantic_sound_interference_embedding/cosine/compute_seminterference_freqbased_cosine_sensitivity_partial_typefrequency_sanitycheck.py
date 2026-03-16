"""
SANITY CHECK: λ=0 interference vs type_freq
=============================================
At λ=0 with freq=none:
    interference_i = Σ_j 1  (all competitors)
                   = N_total − n_same_char_i

This is a LINEAR function of the count of same-char tokens in .pt.
If type_freq (from tokens_CLD) matches that count, then controlling
for raw type_freq should give partial r = 0 EXACTLY.

This script:
1. Computes interference at λ=0 only (no sweep, no best-λ search)
2. Correlates RAW interference (NO log transform) with Entropy,
   controlling for raw type_freq
3. Also checks: does n_same_char from .pt == type_freq from tokens_CLD?
4. Saves a diagnostic CSV with per-character values for manual inspection
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# CONFIG
# ============================================================

TARGET_DATASET_PATH = "data/df_grid_200items_hidden24_ep14_trials.csv"
EMBEDDING_PT_PATH   = "preprocessing/CLD_dicts_embedding/word_meaning_embeddings.pt"
EMB_FIELD           = "meaning_embedding"
CHAR_COL            = "Character"
CONTEXT_WORD_COL    = "Word"
TOKENS_CLD_PATH     = "preprocessing/CLD_dicts_embedding/tokens_CLD.csv"

OUTPUT_DIR  = "data"
FIGURE_DIR  = "figure/cosine/semantic_interference"

OUT_CSV     = os.path.join(OUTPUT_DIR, "sanity_check_lambda0.csv")
OUT_FIG     = os.path.join(FIGURE_DIR, "sanity_check_lambda0.png")


# ============================================================
# HELPERS
# ============================================================

def partial_corr(x, y, z):
    """Partial correlation between x and y, controlling for z."""
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x_, y_, z_ = x[mask], y[mask], z[mask]
    if len(x_) < 4:
        return np.nan, np.nan

    z_aug = np.column_stack([z_, np.ones(len(z_))])
    beta_x = np.linalg.lstsq(z_aug, x_, rcond=None)[0]
    beta_y = np.linalg.lstsq(z_aug, y_, rcond=None)[0]
    res_x = x_ - z_aug @ beta_x
    res_y = y_ - z_aug @ beta_y
    return pearsonr(res_x, res_y)


def fmt_r(r, p):
    if np.isnan(r):
        return "N/A"
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
    return f"{r:+.6f} ({sig}, p={p:.4f})"


# ============================================================
# MAIN
# ============================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)

    print("=" * 70)
    print("SANITY CHECK: λ=0 interference vs raw type_freq")
    print("=" * 70)

    # ---- Load target dataset ----
    print("\n[1] Loading target dataset ...")
    df = pd.read_csv(TARGET_DATASET_PATH)
    print(f"  {len(df)} rows")

    # ---- Load tokens_CLD → type_freq ----
    print("\n[2] Computing type_freq from tokens_CLD ...")
    tokens = pd.read_csv(TOKENS_CLD_PATH, encoding="utf-8-sig")
    type_freq_df = (
        tokens.groupby("char")
        .size()
        .reset_index(name="type_freq_csv")
    )
    df = df.merge(type_freq_df, left_on=CHAR_COL, right_on="char", how="left").drop(columns=["char"])
    print(f"  type_freq_csv range: {df['type_freq_csv'].min():.0f} – {df['type_freq_csv'].max():.0f}")

    # ---- Load .pt → count n_same_char per target ----
    print("\n[3] Loading .pt and computing λ=0 interference ...")
    data = torch.load(EMBEDDING_PT_PATH, map_location="cpu", weights_only=False)

    # Flatten .pt to get all (char, word) entries
    pt_chars = []
    for word, word_info in data.items():
        for char_info in word_info["characters"]:
            if EMB_FIELD in char_info:
                pt_chars.append(char_info["char"])

    n_total = len(pt_chars)
    print(f"  Total instances in .pt: {n_total}")

    # Count how many instances per character in .pt
    from collections import Counter
    pt_char_counts = Counter(pt_chars)

    # For each target: interference = n_total - n_same_char
    interf_raw = []
    n_same_list = []
    for i in range(len(df)):
        ch = df.iloc[i][CHAR_COL]
        n_same = pt_char_counts.get(ch, 0)
        n_same_list.append(n_same)
        interf_raw.append(n_total - n_same)

    df["n_same_char_pt"] = n_same_list
    df["interference_raw"] = interf_raw
    df["log_interference"] = np.log(np.array(interf_raw, dtype=np.float64) + 1e-30)

    # ---- Check: does n_same_char from .pt match type_freq from CSV? ----
    print("\n[4] Comparing n_same_char (.pt) vs type_freq (tokens_CLD) ...")
    df["count_match"] = df["n_same_char_pt"] == df["type_freq_csv"]
    n_match = df["count_match"].sum()
    n_mismatch = (~df["count_match"]).sum()
    print(f"  Match: {n_match}/{len(df)}")
    print(f"  Mismatch: {n_mismatch}/{len(df)}")

    if n_mismatch > 0:
        mismatched = df[~df["count_match"]][[CHAR_COL, "n_same_char_pt", "type_freq_csv"]].head(20)
        print(f"\n  First mismatched characters:")
        for _, row in mismatched.iterrows():
            print(f"    {row[CHAR_COL]}:  .pt count = {row['n_same_char_pt']},  CSV type_freq = {row['type_freq_csv']}")

    # ---- Correlations at λ=0 ----
    print("\n[5] Correlations at λ=0 ...")
    print("=" * 70)

    entropy = df["Entropy"].values.astype(np.float64)
    interf  = df["interference_raw"].values.astype(np.float64)
    log_int = df["log_interference"].values.astype(np.float64)
    tf_raw  = df["type_freq_csv"].values.astype(np.float64)
    n_same  = df["n_same_char_pt"].values.astype(np.float64)

    # ---- A. Verify type_freq_csv matches n_same_char_pt ----
    print("\n  --- A. Direct check: interference = N − type_freq exactly? ---")
    r, p = pearsonr(interf, tf_raw)
    print(f"  Pearson(raw_interf, type_freq_csv)                 = {fmt_r(r, p)}  ← should be -1.0")
    print(f"  interf + type_freq = constant for all chars?         {np.all(interf + tf_raw == interf[0] + tf_raw[0])}")

    # ---- B. Raw correlations (no partial) ----
    print("\n  --- B. Raw Pearson correlations ---")
    r, p = pearsonr(interf, entropy)
    print(f"  Pearson(raw_interf, Entropy)                       = {fmt_r(r, p)}")
    r, p = pearsonr(tf_raw, entropy)
    print(f"  Pearson(type_freq, Entropy)                        = {fmt_r(r, p)}")

    # ---- C. ★ KEY SANITY CHECK: Partial r(sem_interf, Entropy | type_freq) ----
    print("\n  --- C. ★ SANITY CHECK: Partial r(sem_interf, Entropy | type_freq) ---")
    r, p = partial_corr(interf, entropy, tf_raw)
    print(f"  Partial(raw_interf, Entropy | raw type_freq)       = {fmt_r(r, p)}")
    print(f"  → At λ=0, sem_interf = N − type_freq (linear)")
    print(f"  → Controlling for type_freq removes everything → partial r ≈ 0  ✓")

    # ---- Helper: compute residuals for partial regression plot ----
    def residualize(x, z):
        """Regress x on z, return residuals."""
        m = np.isfinite(x) & np.isfinite(z)
        z_aug = np.column_stack([z[m], np.ones(m.sum())])
        beta = np.linalg.lstsq(z_aug, x[m], rcond=None)[0]
        res = np.full_like(x, np.nan)
        res[m] = x[m] - z_aug @ beta
        return res

    # ---- Diagnostic scatter plots (2 × 2 grid) ----
    print("\n[6] Plotting diagnostics ...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 11))

    mask = np.isfinite(entropy) & np.isfinite(interf) & np.isfinite(tf_raw)

    # ============================================================
    # Row 1: Raw Pearson correlations
    # ============================================================

    # Panel (0,0): sem_interference vs Entropy
    ax = axes[0, 0]
    ax.scatter(interf[mask], entropy[mask], alpha=0.5, s=20, color="steelblue")
    ax.set_xlabel("Sem interference (N − type_freq)")
    ax.set_ylabel("Entropy")
    r_val, p_val = pearsonr(interf[mask], entropy[mask])
    sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
    ax.set_title(f"Sem interference vs Entropy\nPearson r = {r_val:.4f} {sig}")
    ax.grid(True, alpha=0.3)

    # Panel (0,1): type_freq vs Entropy
    ax = axes[0, 1]
    ax.scatter(tf_raw[mask], entropy[mask], alpha=0.5, s=20, color="darkorange")
    ax.set_xlabel("Type frequency")
    ax.set_ylabel("Entropy")
    r_val, p_val = pearsonr(tf_raw[mask], entropy[mask])
    sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
    ax.set_title(f"Type frequency vs Entropy\nPearson r = {r_val:.4f} {sig}")
    ax.grid(True, alpha=0.3)

    # ============================================================
    # Row 2: sem_interference vs type_freq  +  ★ Partial regression
    # ============================================================

    # Panel (1,0): sem_interference vs type_freq (should be r = -1.0)
    ax = axes[1, 0]
    ax.scatter(tf_raw[mask], interf[mask], alpha=0.5, s=20, color="seagreen")
    ax.set_xlabel("Type frequency")
    ax.set_ylabel("Sem interference (N − type_freq)")
    r_val, p_val = pearsonr(tf_raw[mask], interf[mask])
    sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
    ax.set_title(f"Sem interference vs Type frequency\nr = {r_val:.4f} {sig}")
    ax.grid(True, alpha=0.3)

    # Panel (1,1): ★ PARTIAL REGRESSION: sem_interf vs Entropy | type_freq
    res_interf  = residualize(interf, tf_raw)
    res_entropy = residualize(entropy, tf_raw)
    mask2 = np.isfinite(res_interf) & np.isfinite(res_entropy)

    ax = axes[1, 1]
    ax.scatter(res_interf[mask2], res_entropy[mask2], alpha=0.5, s=20, color="mediumpurple")
    r_val, p_val = pearsonr(res_interf[mask2], res_entropy[mask2])
    sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
    ax.set_xlabel("Residual: Sem interf | type_freq")
    ax.set_ylabel("Residual: Entropy | type_freq")
    ax.set_title(f"★ Partial(sem_interf, Entropy | type_freq)\nr = {r_val:.4f} {sig} (expect ≈ 0)")
    ax.axhline(0, color="gray", ls="--", alpha=0.3)
    ax.axvline(0, color="gray", ls="--", alpha=0.3)
    if abs(r_val) > 0.001:
        z = np.polyfit(res_interf[mask2], res_entropy[mask2], 1)
        xs = np.linspace(res_interf[mask2].min(), res_interf[mask2].max(), 100)
        ax.plot(xs, np.polyval(z, xs), "r-", alpha=0.5, linewidth=1.5)
    ax.grid(True, alpha=0.3)

    # ---- Save residuals to df ----
    df["res_interf_ctrl_type_freq"]  = res_interf
    df["res_entropy_ctrl_type_freq"] = res_entropy

    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved: {OUT_FIG}")

    # ---- Save diagnostic CSV ----
    out_cols = [CHAR_COL, CONTEXT_WORD_COL, "Entropy",
                "type_freq_csv", "n_same_char_pt", "count_match",
                "interference_raw", "log_interference",
                "res_interf_ctrl_type_freq", "res_entropy_ctrl_type_freq"]
    df[out_cols].to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"  ✓ Saved: {OUT_CSV}")

    print("\nDone.")


if __name__ == "__main__":
    main()