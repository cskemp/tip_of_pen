"""
Frequency-weighted SEMANTIC interference (cosine distance) — λ sensitivity
==========================================================================
** PARTIAL-CORRELATION VERSION — v2 SANITY CHECK **

Changes from the previous partial-correlation version:
------------------------------------------------------
1. Merges BOTH raw type_freq AND log_type_freq into the target df.
2. Runs partial correlations controlling for:
   (a) log_type_freq   (original)
   (b) raw type_freq    (NEW — the key sanity check)
3. At λ=0, interference = Σ w_j  (all competitors) which is a LINEAR
   function of type_freq when freq_transform="none".  So controlling
   for raw type_freq should yield partial r ≈ 0 at λ=0.
   Controlling for log_type_freq may NOT go to exactly 0 because the
   relationship is linear, not log-linear.
4. Adds a 3-panel comparison figure: raw Pearson | partial (log) | partial (raw)
   so the sanity check is visually obvious.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# PART 0: CONFIGURATION
# ============================================================

TARGET_DATASET_PATH = "data/df_grid_200items_hidden24_ep14_trials.csv"
EMBEDDING_PT_PATH   = "preprocessing/CLD_dicts_embedding/word_meaning_embeddings.pt"
EMB_FIELD           = "meaning_embedding"

CHAR_COL         = "Character"
CONTEXT_WORD_COL = "Word"

TOKENS_CLD_PATH = "preprocessing/CLD_dicts_embedding/tokens_CLD.csv"

LAMBDA_VALUES: List[float] = [0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20]
FREQ_TRANSFORMS: List[str] = ["none", "raw", "log"]
TOP_K: Optional[int] = None

DVS_CANDIDATES: List[str] = ["Entropy", "TOP_Huang", "TOP_Wang", "logRT_Huang", "logRT_Wang"]

OUTPUT_DIR = "data"
FIGURE_DIR = "figure/cosine/semantic_interference"

OUT_PREFIX = "SEMANTIC_cosine_partial_sanity"

OUT_DF_CSV   = os.path.join(OUTPUT_DIR,  f"{OUT_PREFIX}_df.csv")
OUT_CORR_CSV = os.path.join(OUTPUT_DIR,  f"{OUT_PREFIX}_correlations.csv")

FIG_SANITY_3PANEL = os.path.join(FIGURE_DIR, f"{OUT_PREFIX}_3panel_raw_vs_partial.png")
FIG_PARTIAL_LOG   = os.path.join(FIGURE_DIR, f"{OUT_PREFIX}_lambda_partial_log.png")
FIG_PARTIAL_RAW   = os.path.join(FIGURE_DIR, f"{OUT_PREFIX}_lambda_partial_raw.png")


# ============================================================
# PART 0.5: COMPUTE TYPE FREQUENCY (raw + log)
# ============================================================

def compute_type_frequency(tokens_path: str) -> pd.DataFrame:
    """
    type_freq = number of unique context words per character.
    Returns: [char, type_freq, log_type_freq]
    """
    print(f"  Loading tokens: {tokens_path}")
    tokens = pd.read_csv(tokens_path, encoding="utf-8-sig")
    print(f"  Tokens shape: {tokens.shape}")

    type_freq = (
        tokens.groupby("char")["word"]
        .nunique()
        .reset_index()
        .rename(columns={"word": "type_freq"})
    )
    type_freq["log_type_freq"] = np.log(type_freq["type_freq"])

    print(f"  Unique chars with type_freq: {len(type_freq)}")
    print(f"  type_freq range: {type_freq['type_freq'].min()} – {type_freq['type_freq'].max()}")
    return type_freq


# ============================================================
# PART 0.6: PARTIAL CORRELATION HELPER
# ============================================================

def partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[float, float]:
    """Partial correlation between x and y, controlling for z (residualization)."""
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x_, y_, z_ = x[mask], y[mask], z[mask]
    if len(x_) < 4:
        return (np.nan, np.nan)

    z_aug = np.column_stack([z_, np.ones(len(z_))])
    beta_x = np.linalg.lstsq(z_aug, x_, rcond=None)[0]
    beta_y = np.linalg.lstsq(z_aug, y_, rcond=None)[0]
    res_x = x_ - z_aug @ beta_x
    res_y = y_ - z_aug @ beta_y

    r, p = pearsonr(res_x, res_y)
    return (float(r), float(p))


# ============================================================
# PART 1: LOAD .pt
# ============================================================

def load_and_flatten_pt(pt_path: str, emb_field: str):
    print(f"  Loading embeddings: {pt_path}")
    data = torch.load(pt_path, map_location="cpu", weights_only=False)

    characters, context_words, positions = [], [], []
    emb_list, freq_list = [], []
    missing = 0

    for word, word_info in data.items():
        word_freq = word_info.get("frequency", 1)
        for char_info in word_info["characters"]:
            if emb_field not in char_info:
                missing += 1
                continue
            emb = char_info[emb_field]
            vec = (emb.detach().cpu().numpy().astype(np.float64)
                   if isinstance(emb, torch.Tensor)
                   else np.array(emb, dtype=np.float64))
            if vec.ndim > 1:
                vec = vec.flatten()
            characters.append(char_info["char"])
            context_words.append(word)
            positions.append(int(char_info["position"]))
            emb_list.append(vec)
            freq_list.append(float(word_freq))

    embeddings  = np.stack(emb_list, axis=0)
    frequencies = np.array(freq_list, dtype=np.float64)
    print(f"  Instances: {len(characters)}, dim: {embeddings.shape[1]}, "
          f"unique chars: {len(set(characters))}, missing_emb: {missing}")
    return characters, context_words, positions, embeddings, frequencies


# ============================================================
# PART 1.5: PRECOMPUTE LOOKUPS
# ============================================================

@dataclass
class CLDIndex:
    cw_lookup: Dict[Tuple[str, str], int]
    char_to_indices: Dict[str, np.ndarray]


def build_cld_index(characters, context_words):
    cw_lookup = {}
    char_to_indices = {}
    for idx, (ch, w) in enumerate(zip(characters, context_words)):
        cw_lookup.setdefault((ch, w), idx)
        char_to_indices.setdefault(ch, []).append(idx)
    char_to_indices_np = {ch: np.asarray(idxs, dtype=np.int64)
                          for ch, idxs in char_to_indices.items()}
    return CLDIndex(cw_lookup=cw_lookup, char_to_indices=char_to_indices_np)


# ============================================================
# PART 2: COMPUTE INTERFERENCE (sweep all λ)
# ============================================================

def _make_freq_weights(frequencies, freq_transform):
    if freq_transform == "raw":
        return frequencies.copy()
    if freq_transform == "log":
        return np.log(frequencies + 1.0)
    if freq_transform == "none":
        return np.ones_like(frequencies)
    raise ValueError(f"Unknown freq_transform: {freq_transform}")


def compute_interference_sweep(
    target_df, cld, characters, context_words, embeddings, frequencies,
    lam_values, freq_transform, label, top_k=None,
):
    lam_values = [float(l) for l in lam_values]
    n_targets = len(target_df)
    n_cld = len(characters)

    results = {lam: np.full(n_targets, np.nan, dtype=np.float64) for lam in lam_values}
    weights_all = _make_freq_weights(frequencies, freq_transform)
    mask_cache = {}
    not_found = []
    t0 = time.time()

    for i in range(n_targets):
        t_char = target_df.iloc[i][CHAR_COL]
        t_word = target_df.iloc[i][CONTEXT_WORD_COL]
        key = (t_char, t_word)

        if key not in cld.cw_lookup:
            not_found.append(key)
            continue

        t_idx = cld.cw_lookup[key]
        t_emb = embeddings[t_idx:t_idx+1]

        if t_char not in mask_cache:
            mask = np.ones(n_cld, dtype=bool)
            same_idxs = cld.char_to_indices.get(t_char, None)
            if same_idxs is not None and len(same_idxs) > 0:
                mask[same_idxs] = False
            mask_cache[t_char] = mask

        comp_mask = mask_cache[t_char]
        comp_embs = embeddings[comp_mask]
        comp_weights = weights_all[comp_mask]
        dists = cdist(t_emb, comp_embs, metric="cosine")[0]

        if top_k is not None and top_k > 0 and top_k < len(dists):
            sel = np.argpartition(dists, top_k)[:top_k]
            dists = dists[sel]
            comp_weights = comp_weights[sel]

        for lam in lam_values:
            results[lam][i] = float(np.sum(comp_weights * np.exp(-lam * dists)))

        if (i + 1) % 50 == 0 or (i + 1) == n_targets:
            print(f"    {label}: freq={freq_transform}: {i+1:>4d}/{n_targets} ({time.time()-t0:.1f}s)")

    if not_found:
        print(f"  ⚠ {len(not_found)} targets not found (first 10): {not_found[:10]}")
    n_valid = int(np.sum(~np.isnan(next(iter(results.values())))))
    print(f"  ✓ {n_valid}/{n_targets} valid interference values")
    return results


# ============================================================
# PART 3: SENSITIVITY (raw + partial_log + partial_raw)
# ============================================================

def run_sensitivity(target_df, label, lam_values, cld, characters,
                    context_words, embeddings, frequencies, freq_transform, top_k):
    """
    Returns:
        all_results          — {lambda: array}
        raw_corr_table       — {lambda: {dv: (r, p)}}
        partial_log_table    — {lambda: {dv: (r, p)}}   ctrl log_type_freq
        partial_raw_table    — {lambda: {dv: (r, p)}}   ctrl raw type_freq  ← NEW
        best_lam             — chosen by |partial_raw r| with Entropy
    """
    dvs = [d for d in DVS_CANDIDATES if d in target_df.columns]
    assert "log_type_freq" in target_df.columns
    assert "type_freq" in target_df.columns, "type_freq (raw) not found — merge it first!"

    cov_log = target_df["log_type_freq"].values.astype(np.float64)
    cov_raw = target_df["type_freq"].values.astype(np.float64)

    print(f"\n{'='*78}")
    print(f"SENSITIVITY: {label} | freq={freq_transform} | cosine | TOP_K={top_k}")
    print(f"{'='*78}")

    all_results = compute_interference_sweep(
        target_df, cld, characters, context_words, embeddings, frequencies,
        lam_values, freq_transform, label, top_k,
    )

    raw_corr_table      = {}
    partial_log_table   = {}
    partial_raw_table   = {}
    best_abs_r = -1.0
    best_lam = None

    for lam in [float(l) for l in lam_values]:
        interf = all_results[lam]
        log_interf = np.log(interf + 1e-30)
        valid = ~np.isnan(log_interf)

        raw_corr_table[lam]    = {}
        partial_log_table[lam] = {}
        partial_raw_table[lam] = {}

        for dv in dvs:
            mask = valid & target_df[dv].notna().values & np.isfinite(cov_log) & np.isfinite(cov_raw)

            if int(mask.sum()) > 4:
                x = log_interf[mask]
                y = target_df.loc[mask, dv].values.astype(np.float64)

                # Raw Pearson
                r_raw, p_raw = pearsonr(x, y)
                raw_corr_table[lam][dv] = (float(r_raw), float(p_raw))

                # Partial controlling log_type_freq
                r_plog, p_plog = partial_corr(x, y, cov_log[mask])
                partial_log_table[lam][dv] = (float(r_plog), float(p_plog))

                # Partial controlling raw type_freq  ← KEY SANITY CHECK
                r_praw, p_praw = partial_corr(x, y, cov_raw[mask])
                partial_raw_table[lam][dv] = (float(r_praw), float(p_praw))
            else:
                raw_corr_table[lam][dv]    = (np.nan, np.nan)
                partial_log_table[lam][dv] = (np.nan, np.nan)
                partial_raw_table[lam][dv] = (np.nan, np.nan)

        # Best λ by |partial_raw r| with Entropy
        r_ent = partial_raw_table[lam].get("Entropy", (np.nan,))[0]
        if not np.isnan(r_ent) and abs(r_ent) > best_abs_r:
            best_abs_r = abs(r_ent)
            best_lam = lam

    # ---- Print table ----
    _print_sensitivity_table(dvs, lam_values, raw_corr_table, partial_log_table, partial_raw_table)
    print(f"\n  ★ Best λ (by |partial_raw r| with Entropy) = {best_lam}  (|r|={best_abs_r:.4f})")

    return all_results, raw_corr_table, partial_log_table, partial_raw_table, float(best_lam if best_lam is not None else np.nan)


def _print_sensitivity_table(dvs, lam_values, raw_tbl, plog_tbl, praw_tbl):
    """Print a compact comparison table for the three correlation types."""

    def _fmt(r, p):
        if np.isnan(r):
            return f"{'N/A':>9s}"
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        return f"{r:+.4f}{sig:<3s}"

    # Only show Entropy for compactness
    dv = "Entropy"
    if dv not in dvs:
        return

    print(f"\n  {'λ':>10s} | {'Raw r':>12s} | {'Part(log)':>12s} | {'Part(raw)':>12s}  ← Entropy")
    print(f"  {'-'*10}-+-{'-'*12}-+-{'-'*12}-+-{'-'*12}")
    for lam in lam_values:
        lam = float(lam)
        r1 = _fmt(*raw_tbl[lam].get(dv, (np.nan, np.nan)))
        r2 = _fmt(*plog_tbl[lam].get(dv, (np.nan, np.nan)))
        r3 = _fmt(*praw_tbl[lam].get(dv, (np.nan, np.nan)))
        marker = "  ◄ SANITY: should ≈ 0" if lam == 0.0 else ""
        print(f"  {lam:>10.6g} | {r1:>12s} | {r2:>12s} | {r3:>12s}{marker}")


# ============================================================
# PART 3.5: COLLECT ALL CORRELATIONS TO LONG DF
# ============================================================

def corr_tables_to_long_df(raw_tables, plog_tables, praw_tables):
    rows = []
    for freq in raw_tables:
        for lam in raw_tables[freq]:
            for dv in raw_tables[freq][lam]:
                r_raw, p_raw   = raw_tables[freq][lam][dv]
                r_plog, p_plog = plog_tables[freq][lam][dv]
                r_praw, p_praw = praw_tables[freq][lam][dv]
                rows.append({
                    "freq": freq,
                    "lambda": lam,
                    "dv": dv,
                    "r_raw": r_raw,      "p_raw": p_raw,
                    "r_partial_log": r_plog, "p_partial_log": p_plog,
                    "r_partial_raw": r_praw, "p_partial_raw": p_praw,
                })
    return pd.DataFrame(rows)


# ============================================================
# PART 4: VISUALIZATION — 3-PANEL COMPARISON
# ============================================================

def plot_3panel_comparison(
    raw_tables, plog_tables, praw_tables,
    lam_values, title, save_path,
):
    """
    3-panel figure:
      Left:   Raw Pearson r
      Center: Partial r (controlling log type_freq)
      Right:  Partial r (controlling raw type_freq)  ← sanity: λ=0 should → 0
    """
    fig, axes = plt.subplots(1, 3, figsize=(20, 6), sharey=True)

    colors  = {"none": "gray", "raw": "steelblue", "log": "darkorange"}
    markers = {"none": "o",    "raw": "s",         "log": "^"}

    panels = [
        (raw_tables,  "Raw Pearson r"),
        (plog_tables, "Partial r\n(ctrl log type_freq)"),
        (praw_tables, "Partial r\n(ctrl RAW type_freq)\n★ Sanity check"),
    ]

    for ax_idx, (tables, panel_title) in enumerate(panels):
        ax = axes[ax_idx]
        for freq_label, table in tables.items():
            rs = []
            for lam in lam_values:
                r, _ = table.get(float(lam), {}).get("Entropy", (np.nan, np.nan))
                rs.append(r)

            ax.plot(
                range(len(lam_values)), rs,
                marker=markers.get(freq_label, "o"),
                color=colors.get(freq_label, "black"),
                label=f"freq={freq_label}",
                linewidth=2, markersize=7,
            )

            # Annotate best
            valid_rs = np.array(rs)
            if np.any(~np.isnan(valid_rs)):
                best_idx = int(np.nanargmax(np.abs(valid_rs)))
                ax.annotate(
                    f"λ={lam_values[best_idx]}\nr={valid_rs[best_idx]:.4f}",
                    xy=(best_idx, valid_rs[best_idx]),
                    xytext=(12, 12), textcoords="offset points", fontsize=7,
                    color=colors.get(freq_label, "black"),
                    arrowprops=dict(arrowstyle="->", color=colors.get(freq_label, "black")),
                )

        # Mark λ=0 on the sanity panel
        if ax_idx == 2:
            ax.axvline(x=0, color="red", linestyle=":", alpha=0.7, linewidth=1.5)
            ax.annotate("λ=0\nshould ≈ 0", xy=(0, 0), xytext=(30, -30),
                        textcoords="offset points", fontsize=8, color="red",
                        arrowprops=dict(arrowstyle="->", color="red"))

        ax.set_xticks(range(len(lam_values)))
        ax.set_xticklabels([str(l) for l in lam_values], rotation=45, ha="right", fontsize=7)
        ax.set_xlabel("λ", fontsize=11)
        ax.set_title(panel_title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

    axes[0].set_ylabel("Correlation with Entropy", fontsize=11)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved 3-panel figure: {save_path}")


def plot_single_panel(tables, lam_values, ylabel, title, save_path, sanity_mark_lam0=False):
    """Single-panel lambda curve."""
    fig, ax = plt.subplots(figsize=(9, 5))
    colors  = {"none": "gray", "raw": "steelblue", "log": "darkorange"}
    markers = {"none": "o",    "raw": "s",         "log": "^"}

    for freq_label, table in tables.items():
        rs = [table.get(float(lam), {}).get("Entropy", (np.nan,))[0] for lam in lam_values]
        ax.plot(range(len(lam_values)), rs,
                marker=markers.get(freq_label, "o"),
                color=colors.get(freq_label, "black"),
                label=f"freq={freq_label}", linewidth=2, markersize=7)

        valid_rs = np.array(rs)
        if np.any(~np.isnan(valid_rs)):
            best_idx = int(np.nanargmax(np.abs(valid_rs)))
            ax.annotate(f"λ={lam_values[best_idx]}\nr={valid_rs[best_idx]:.4f}",
                        xy=(best_idx, valid_rs[best_idx]),
                        xytext=(12, 12), textcoords="offset points", fontsize=8,
                        color=colors.get(freq_label, "black"),
                        arrowprops=dict(arrowstyle="->", color=colors.get(freq_label, "black")))

    if sanity_mark_lam0:
        ax.axvline(x=0, color="red", linestyle=":", alpha=0.7, linewidth=1.5)

    ax.set_xticks(range(len(lam_values)))
    ax.set_xticklabels([str(l) for l in lam_values], rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("λ", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved figure: {save_path}")


# ============================================================
# PART 5: MAIN
# ============================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)

    print("=" * 78)
    print(f"{OUT_PREFIX}: SEMANTIC INTERFERENCE — SANITY CHECK (raw + log type_freq)")
    print("=" * 78)

    # ---- Load target dataset ----
    print("\n[1/5] Loading target dataset ...")
    df = pd.read_csv(TARGET_DATASET_PATH)
    print(f"  Loaded {len(df)} rows")

    # ---- Compute & merge BOTH raw and log type frequency ----
    print("\n[2/5] Computing type frequency ...")
    type_freq_df = compute_type_frequency(TOKENS_CLD_PATH)

    df = df.merge(
        type_freq_df[["char", "type_freq", "log_type_freq"]],   # ← merge BOTH columns
        left_on=CHAR_COL,
        right_on="char",
        how="left",
    ).drop(columns=["char"])

    n_miss = df["type_freq"].isna().sum()
    if n_miss > 0:
        print(f"  ⚠ {n_miss} chars missing type_freq")

    print(f"  type_freq     — min: {df['type_freq'].min():.0f}, max: {df['type_freq'].max():.0f}, "
          f"mean: {df['type_freq'].mean():.1f}")
    print(f"  log_type_freq — min: {df['log_type_freq'].min():.3f}, max: {df['log_type_freq'].max():.3f}, "
          f"mean: {df['log_type_freq'].mean():.3f}")

    # ---- Load embeddings ----
    print("\n[3/5] Loading embeddings .pt ...")
    characters, context_words, _pos, embeddings, frequencies = \
        load_and_flatten_pt(EMBEDDING_PT_PATH, EMB_FIELD)
    cld = build_cld_index(characters, context_words)

    # ---- Run λ sweep ----
    print("\n[4/5] Running λ sensitivity (raw + partial_log + partial_raw) ...")
    raw_tables     = {}
    plog_tables    = {}
    praw_tables    = {}
    best_by_freq   = {}

    for freq_t in FREQ_TRANSFORMS:
        all_results, raw_corrs, plog_corrs, praw_corrs, best_lam = run_sensitivity(
            target_df=df, label=OUT_PREFIX, lam_values=list(LAMBDA_VALUES),
            cld=cld, characters=characters, context_words=context_words,
            embeddings=embeddings, frequencies=frequencies,
            freq_transform=freq_t, top_k=TOP_K,
        )
        raw_tables[freq_t]  = raw_corrs
        plog_tables[freq_t] = plog_corrs
        praw_tables[freq_t] = praw_corrs
        best_by_freq[freq_t] = (best_lam, all_results[best_lam])

    # ---- Save correlation table ----
    corr_long = corr_tables_to_long_df(raw_tables, plog_tables, praw_tables)
    corr_long.to_csv(OUT_CORR_CSV, index=False, encoding="utf-8-sig")
    print(f"\n  ✓ Saved correlations: {OUT_CORR_CSV}")

    # ---- Sanity check summary ----
    print("\n" + "=" * 78)
    print("SANITY CHECK SUMMARY  (λ=0, Entropy)")
    print("=" * 78)
    print(f"  {'freq_mode':>10s} | {'Raw r':>12s} | {'Part(log)':>12s} | {'Part(raw)':>12s}")
    print(f"  {'-'*10}-+-{'-'*12}-+-{'-'*12}-+-{'-'*12}")
    for freq_t in FREQ_TRANSFORMS:
        def _f(tbl, dv="Entropy"):
            r, p = tbl.get(0.0, {}).get(dv, (np.nan, np.nan))
            if np.isnan(r): return "N/A"
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            return f"{r:+.4f} {sig}"
        r1 = _f(raw_tables[freq_t])
        r2 = _f(plog_tables[freq_t])
        r3 = _f(praw_tables[freq_t])
        print(f"  {freq_t:>10s} | {r1:>12s} | {r2:>12s} | {r3:>12s}")
    print(f"\n  Expect: Part(raw) at λ=0, freq=none → ≈ 0")
    print(f"          Part(raw) at λ=0, freq=raw/log → may NOT be exactly 0")
    print(f"          (because freq weighting changes the linear relationship)")

    # ---- Plot ----
    print("\n[5/5] Plotting ...")

    plot_3panel_comparison(
        raw_tables, plog_tables, praw_tables,
        list(LAMBDA_VALUES),
        title=f"Semantic Interference: Raw vs Partial Correlations with Entropy\n"
              f"(Sanity check: partial(raw type_freq) at λ=0 should ≈ 0 for freq=none)",
        save_path=FIG_SANITY_3PANEL,
    )

    plot_single_panel(
        plog_tables, list(LAMBDA_VALUES),
        ylabel="Partial r (ctrl log type_freq)",
        title="Partial r with Entropy — controlling log(type_freq)",
        save_path=FIG_PARTIAL_LOG,
    )

    plot_single_panel(
        praw_tables, list(LAMBDA_VALUES),
        ylabel="Partial r (ctrl raw type_freq)",
        title="Partial r with Entropy — controlling RAW type_freq  (sanity check)",
        save_path=FIG_PARTIAL_RAW,
        sanity_mark_lam0=True,
    )

    # ---- Save best interference to df ----
    for freq_t in FREQ_TRANSFORMS:
        best_lam, best_interf = best_by_freq[freq_t]
        suffix = f"freq{freq_t}"
        col_raw = f"{OUT_PREFIX}_Interf_{suffix}"
        col_log = f"log{OUT_PREFIX}_Interf_{suffix}"
        df[col_raw] = best_interf
        df[col_log] = np.log(best_interf + 1e-30)

    df.to_csv(OUT_DF_CSV, index=False, encoding="utf-8-sig")
    print(f"\n  ✓ Saved df: {OUT_DF_CSV}")
    print("\nDone.")


if __name__ == "__main__":
    main()