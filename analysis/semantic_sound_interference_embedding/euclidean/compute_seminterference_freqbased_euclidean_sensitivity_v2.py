"""
Frequency-weighted SEMANTIC interference (Euclidean distance) — λ sensitivity
==========================================================================

Interference(c, w0) = Σ_{(x,w)∈CLD, x≠c} f(w) · exp(-λ · d(emb_{c,w0}, emb_{x,w}))

- f(w): context word frequency weighting (none/raw/log)
- d: Euclidean distance in the embedding space
- λ: steepness / length-scale parameter (sweep in LAMBDA_VALUES)

Notes
-----
1) Numerical value of λ is only meaningful relative to the distance scale of the embeddings.
2) This version computes distances ONCE per target item per frequency mode, and reuses them
   across all λ values (much faster than recomputing distances per λ).
3) Optional TOP_K lets you restrict competitors to K nearest neighbors (after excluding same char).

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
# PART 0: CONFIGURATION — Edit paths/names here ONLY
# ============================================================

# ---- Inputs ----
TARGET_DATASET_PATH = "data/df_grid_200items_hidden24_ep14_trials.csv"

EMBEDDING_PT_PATH = "preprocessing/CLD_dicts_embedding/word_meaning_embeddings.pt"
EMB_FIELD = "meaning_embedding"  # field name inside each character dict in the .pt

CHAR_COL = "Character"
CONTEXT_WORD_COL = "Word"

# ---- λ sweep ----
LAMBDA_VALUES: List[float] = [1e-3, 5e-3, 1e-2, 3e-2, 5e-2, 7e-2, 1e-1, 2e-1,3e-1, 5e-1, 1, 3]

# ---- Frequency weighting modes ----
FREQ_TRANSFORMS: List[str] = ["none", "raw", "log"]

# ---- Optional locality by KNN ----
TOP_K: Optional[int] = None  # e.g., 500; set None to use all competitors

# ---- DVs to correlate against (auto-filtered by column existence) ----
DVS_CANDIDATES: List[str] = ["Entropy", "TOP_Huang", "TOP_Wang", "logRT_Huang", "logRT_Wang"]

# ---- Outputs (filenames) ----
OUTPUT_DIR = "data"
FIGURE_DIR = "figure/euclidean/semantic_interference"

OUT_PREFIX = "SEMANTIC"

OUT_DF_CSV = os.path.join(OUTPUT_DIR, f"{OUT_PREFIX}_df_with_best_interference.csv")
OUT_CORR_CSV = os.path.join(OUTPUT_DIR, f"{OUT_PREFIX}_correlations_by_lambda.csv")

FIG_HEATMAP = os.path.join(FIGURE_DIR, f"{OUT_PREFIX}_heatmap_corr.png")
FIG_LAMBDA_CURVE = os.path.join(FIGURE_DIR, f"{OUT_PREFIX}_lambda_curve_entropy.png")
FIG_SCATTER_TEMPLATE = os.path.join(FIGURE_DIR, f"{OUT_PREFIX}_scatter_best_freq{{freq}}.png")


# ============================================================
# PART 1: LOAD AND FLATTEN .pt (with frequency)
# ============================================================

def load_and_flatten_pt(pt_path: str, emb_field: str) -> Tuple[List[str], List[str], List[int], np.ndarray, np.ndarray]:
    """
    Load .pt → parallel arrays (char, word, pos, embeddings, freq).

    Returns
    -------
    characters    : list[str]
    context_words : list[str]
    positions     : list[int]
    embeddings    : np.ndarray (N, D)
    frequencies   : np.ndarray (N,)   — word frequency for each instance
    """
    print(f"  Loading embeddings: {pt_path}")
    data = torch.load(pt_path, map_location="cpu", weights_only=False)

    characters: List[str] = []
    context_words: List[str] = []
    positions: List[int] = []
    emb_list: List[np.ndarray] = []
    freq_list: List[float] = []
    missing = 0

    for word, word_info in data.items():
        word_freq = word_info.get("frequency", 1)

        for char_info in word_info["characters"]:
            if emb_field not in char_info:
                missing += 1
                continue

            emb = char_info[emb_field]
            vec = (
                emb.detach().cpu().numpy().astype(np.float64)
                if isinstance(emb, torch.Tensor)
                else np.array(emb, dtype=np.float64)
            )
            if vec.ndim > 1:
                vec = vec.flatten()

            characters.append(char_info["char"])
            context_words.append(word)
            positions.append(int(char_info["position"]))
            emb_list.append(vec)
            freq_list.append(float(word_freq))

    embeddings = np.stack(emb_list, axis=0)
    frequencies = np.array(freq_list, dtype=np.float64)

    print(
        f"  Instances: {len(characters)}, dim: {embeddings.shape[1]}, "
        f"unique chars: {len(set(characters))}, missing_emb: {missing}"
    )
    print(
        f"  Frequency — min: {frequencies.min():.1f}, max: {frequencies.max():.1f}, "
        f"mean: {frequencies.mean():.1f}, median: {np.median(frequencies):.1f}"
    )
    return characters, context_words, positions, embeddings, frequencies


# ============================================================
# PART 1.5: PRECOMPUTE LOOKUPS
# ============================================================

@dataclass
class CLDIndex:
    cw_lookup: Dict[Tuple[str, str], int]             # (char, word) -> row index
    char_to_indices: Dict[str, np.ndarray]            # char -> indices where that char occurs


def build_cld_index(characters: List[str], context_words: List[str]) -> CLDIndex:
    cw_lookup: Dict[Tuple[str, str], int] = {}
    char_to_indices: Dict[str, List[int]] = {}

    for idx, (ch, w) in enumerate(zip(characters, context_words)):
        cw_lookup.setdefault((ch, w), idx)  # keep first occurrence
        char_to_indices.setdefault(ch, []).append(idx)

    char_to_indices_np = {ch: np.asarray(idxs, dtype=np.int64) for ch, idxs in char_to_indices.items()}
    return CLDIndex(cw_lookup=cw_lookup, char_to_indices=char_to_indices_np)


# ============================================================
# PART 2: COMPUTE FREQUENCY-WEIGHTED INTERFERENCE (sweep all λ)
# ============================================================

def _make_freq_weights(frequencies: np.ndarray, freq_transform: str) -> np.ndarray:
    if freq_transform == "raw":
        return frequencies.copy()
    if freq_transform == "log":
        return np.log(frequencies + 1.0)
    if freq_transform == "none":
        return np.ones_like(frequencies)
    raise ValueError(f"Unknown freq_transform: {freq_transform}")


def compute_interference_sweep(
    target_df: pd.DataFrame,
    cld: CLDIndex,
    characters: List[str],
    context_words: List[str],
    embeddings: np.ndarray,
    frequencies: np.ndarray,
    lam_values: List[float],
    freq_transform: str,
    label: str,
    top_k: Optional[int] = None,
) -> Dict[float, np.ndarray]:
    """
    Compute interference for ALL λ values in one pass (per frequency mode).

    Returns: dict {lambda: np.ndarray of shape (n_targets,)}
    """
    lam_values = [float(l) for l in lam_values]
    n_targets = len(target_df)
    n_cld = len(characters)

    results_by_lam: Dict[float, np.ndarray] = {lam: np.full(n_targets, np.nan, dtype=np.float64) for lam in lam_values}
    weights_all = _make_freq_weights(frequencies, freq_transform=freq_transform)

    mask_cache: Dict[str, np.ndarray] = {}
    not_found: List[Tuple[str, str]] = []

    t0 = time.time()
    for i in range(n_targets):
        t_char = target_df.iloc[i][CHAR_COL]
        t_word = target_df.iloc[i][CONTEXT_WORD_COL]
        key = (t_char, t_word)

        if key not in cld.cw_lookup:
            not_found.append(key)
            continue

        t_idx = cld.cw_lookup[key]
        t_emb = embeddings[t_idx : t_idx + 1]  # (1, D)

        if t_char not in mask_cache:
            mask = np.ones(n_cld, dtype=bool)
            same_idxs = cld.char_to_indices.get(t_char, None)
            if same_idxs is not None and len(same_idxs) > 0:
                mask[same_idxs] = False
            mask_cache[t_char] = mask

        comp_mask = mask_cache[t_char]
        comp_embs = embeddings[comp_mask]
        comp_weights = weights_all[comp_mask]

        dists = cdist(t_emb, comp_embs, metric="euclidean")[0]  # (N_comp,)

        if top_k is not None:
            if top_k <= 0:
                raise ValueError("TOP_K must be positive if set.")
            if top_k < len(dists):
                sel = np.argpartition(dists, top_k)[:top_k]
                dists = dists[sel]
                comp_weights = comp_weights[sel]

        for lam in lam_values:
            results_by_lam[lam][i] = float(np.sum(comp_weights * np.exp(-lam * dists)))

        if (i + 1) % 50 == 0 or (i + 1) == n_targets:
            extra = f", topK={top_k}" if top_k is not None else ""
            print(f"    {label}: freq={freq_transform}{extra}: {i+1:>4d}/{n_targets} ({time.time()-t0:.1f}s)")

    if not_found:
        print(f"  ⚠ {len(not_found)} targets not found in .pt lookup (showing first 10): {not_found[:10]}")

    n_valid = int(np.sum(~np.isnan(next(iter(results_by_lam.values())))))
    print(f"  ✓ {n_valid}/{n_targets} valid interference values")
    return results_by_lam


# ============================================================
# PART 3: SENSITIVITY ANALYSIS
# ============================================================

def run_sensitivity(
    target_df: pd.DataFrame,
    label: str,
    lam_values: List[float],
    cld: CLDIndex,
    characters: List[str],
    context_words: List[str],
    embeddings: np.ndarray,
    frequencies: np.ndarray,
    freq_transform: str,
    top_k: Optional[int],
) -> Tuple[Dict[float, np.ndarray], Dict[float, Dict[str, Tuple[float, float]]], float]:
    dvs = [d for d in DVS_CANDIDATES if d in target_df.columns]
    if not dvs:
        raise ValueError(f"None of DVS_CANDIDATES exist in df columns. Candidates: {DVS_CANDIDATES}")

    print("\n" + "=" * 78)
    print(f"SENSITIVITY: {label} | freq={freq_transform} | Euclidean | TOP_K={top_k}")
    print("=" * 78)

    all_results = compute_interference_sweep(
        target_df=target_df,
        cld=cld,
        characters=characters,
        context_words=context_words,
        embeddings=embeddings,
        frequencies=frequencies,
        lam_values=lam_values,
        freq_transform=freq_transform,
        label=label,
        top_k=top_k,
    )

    corr_table: Dict[float, Dict[str, Tuple[float, float]]] = {}
    best_abs_r = -1.0
    best_lam = None

    for lam in lam_values:
        lam = float(lam)
        interf = all_results[lam]
        log_interf = np.log(interf + 1e-30)
        valid = ~np.isnan(log_interf)

        corr_table[lam] = {}
        for dv in dvs:
            mask = valid & target_df[dv].notna().values
            if int(mask.sum()) > 2:
                r, p = pearsonr(log_interf[mask], target_df.loc[mask, dv].values)
                corr_table[lam][dv] = (float(r), float(p))
            else:
                corr_table[lam][dv] = (np.nan, np.nan)

        r_entropy = corr_table[lam].get("Entropy", (np.nan, np.nan))[0]
        if not np.isnan(r_entropy) and abs(r_entropy) > best_abs_r:
            best_abs_r = abs(r_entropy)
            best_lam = lam

    print("\n  " + f"{'λ':>10s}" + " | " + " | ".join([f"{d[:12]:>12s}" for d in dvs]) + " |")
    print("  " + "-" * (14 + 16 * len(dvs)))
    for lam in lam_values:
        lam = float(lam)
        row = f"  {lam:>10.6g} |"
        for dv in dvs:
            r, p = corr_table[lam][dv]
            if np.isnan(r):
                row += f"  {'N/A':>9s}  |"
            else:
                sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
                row += f"  {r:+.4f}{sig:<3s}  |"
        print(row)

    print(f"\n  ★ Best λ (by |r| with Entropy) = {best_lam}  (|r|={best_abs_r:.4f})")
    return all_results, corr_table, float(best_lam if best_lam is not None else np.nan)


def corr_tables_to_long_df(
    corr_tables: Dict[str, Dict[float, Dict[str, Tuple[float, float]]]]
) -> pd.DataFrame:
    rows = []
    for freq, table in corr_tables.items():
        for lam, dv_map in table.items():
            for dv, (r, p) in dv_map.items():
                rows.append({"freq": freq, "lambda": lam, "dv": dv, "r": r, "p": p})
    return pd.DataFrame(rows)


# ============================================================
# PART 4: VISUALIZATION
# ============================================================

def plot_sensitivity_heatmap(
    corr_tables: Dict[str, Dict[float, Dict[str, Tuple[float, float]]]],
    lam_values: List[float],
    title: str,
    save_path: str,
) -> None:
    # Determine DVs present (using the first freq+lambda entry)
    any_freq = next(iter(corr_tables.keys()))
    any_lam = next(iter(corr_tables[any_freq].keys()))
    dvs_present = list(corr_tables[any_freq][any_lam].keys())
    dvs = [d for d in DVS_CANDIDATES if d in dvs_present]

    freq_labels = list(corr_tables.keys())
    n_freq = len(freq_labels)

    fig, axes = plt.subplots(1, n_freq, figsize=(7 * n_freq, 5), squeeze=False)

    for col, freq_label in enumerate(freq_labels):
        ax = axes[0, col]
        table = corr_tables[freq_label]

        matrix = np.full((len(lam_values), len(dvs)), np.nan)
        annotations = [["" for _ in dvs] for _ in lam_values]

        for i, lam in enumerate(lam_values):
            lam = float(lam)
            for j, dv in enumerate(dvs):
                r, p = table.get(lam, {}).get(dv, (np.nan, np.nan))
                matrix[i, j] = r
                if not np.isnan(r):
                    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
                    annotations[i][j] = f"{r:+.3f}{sig}"

        im = ax.imshow(matrix, cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto")

        for i in range(len(lam_values)):
            for j in range(len(dvs)):
                val = matrix[i, j]
                ax.text(
                    j, i, annotations[i][j],
                    ha="center", va="center", fontsize=8,
                    color="black" if (np.isnan(val) or abs(val) < 0.3) else "white",
                )

        ax.set_xticks(range(len(dvs)))
        ax.set_xticklabels([d.replace("_", "\n") for d in dvs], fontsize=9)
        ax.set_yticks(range(len(lam_values)))
        ax.set_yticklabels([str(l) for l in lam_values], fontsize=9)
        ax.set_ylabel("λ", fontsize=11)
        ax.set_title(f"freq = {freq_label}", fontsize=11)

        if "Entropy" in dvs:
            entropy_rs = [abs(table.get(float(l), {}).get("Entropy", (np.nan, np.nan))[0]) for l in lam_values]
            if np.any(~np.isnan(entropy_rs)):
                best_idx = int(np.nanargmax(entropy_rs))
                ax.add_patch(
                    plt.Rectangle((-0.5, best_idx - 0.5), len(dvs), 1,
                                  fill=False, edgecolor="gold", linewidth=2.5)
                )

    fig.colorbar(im, ax=axes.ravel().tolist(), label="Pearson r (log interference)", shrink=0.8)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved figure: {save_path}")


def plot_lambda_curve_entropy(
    corr_tables: Dict[str, Dict[float, Dict[str, Tuple[float, float]]]],
    lam_values: List[float],
    title: str,
    save_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    colors = {"none": "gray", "raw": "steelblue", "log": "darkorange"}
    markers = {"none": "o", "raw": "s", "log": "^"}

    for freq_label, table in corr_tables.items():
        rs = []
        for lam in lam_values:
            r, _p = table.get(float(lam), {}).get("Entropy", (np.nan, np.nan))
            rs.append(r)

        ax.plot(
            range(len(lam_values)), rs,
            marker=markers.get(freq_label, "o"),
            color=colors.get(freq_label, "black"),
            label=f"freq={freq_label}",
            linewidth=2,
            markersize=7,
        )

        if np.any(~np.isnan(rs)):
            best_idx = int(np.nanargmax(np.abs(rs)))
            ax.annotate(
                f"λ={lam_values[best_idx]}\nr={rs[best_idx]:.3f}",
                xy=(best_idx, rs[best_idx]),
                xytext=(10, 10),
                textcoords="offset points",
                fontsize=8,
                color=colors.get(freq_label, "black"),
                arrowprops=dict(arrowstyle="->", color=colors.get(freq_label, "black")),
            )

    ax.set_xticks(range(len(lam_values)))
    ax.set_xticklabels([str(l) for l in lam_values])
    ax.set_xlabel("λ", fontsize=12)
    ax.set_ylabel("Pearson r with Entropy", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved figure: {save_path}")


def plot_best_scatter(
    target_df: pd.DataFrame,
    best_interf: np.ndarray,
    best_lam: float,
    freq_label: str,
    label: str,
    save_path: str,
) -> None:
    dvs = [d for d in DVS_CANDIDATES if d in target_df.columns]
    log_interf = np.log(best_interf + 1e-30)

    fig, axes = plt.subplots(2, len(dvs), figsize=(4 * len(dvs), 8))
    if len(dvs) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for j, dv in enumerate(dvs):
        valid = ~np.isnan(best_interf) & target_df[dv].notna().values

        ax = axes[0, j]
        ax.scatter(best_interf[valid], target_df.loc[valid, dv].values, alpha=0.5, s=20)
        r, p = pearsonr(best_interf[valid], target_df.loc[valid, dv].values)
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        ax.set_title(f"raw: r={r:.3f}{sig}", fontsize=9)
        ax.set_xlabel(f"{label} (raw)", fontsize=9)
        ax.set_ylabel(dv, fontsize=10)

        ax = axes[1, j]
        ax.scatter(log_interf[valid], target_df.loc[valid, dv].values, alpha=0.5, s=20)
        z = np.polyfit(log_interf[valid], target_df.loc[valid, dv].values, 1)
        xline = np.linspace(log_interf[valid].min(), log_interf[valid].max(), 100)
        ax.plot(xline, np.polyval(z, xline), "--", linewidth=1.5)
        r, p = pearsonr(log_interf[valid], target_df.loc[valid, dv].values)
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        ax.set_title(f"log: r={r:.3f}{sig}", fontsize=9)
        ax.set_xlabel(f"log({label})", fontsize=9)
        ax.set_ylabel(dv, fontsize=10)

    fig.suptitle(
        f"{label} (freq={freq_label}, best λ={best_lam}) vs DVs\nTop: raw | Bottom: log",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved figure: {save_path}")


# ============================================================
# PART 5: MAIN
# ============================================================

def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)

    print("=" * 78)
    print(f"{OUT_PREFIX}: FREQUENCY-WEIGHTED INTERFERENCE (Euclidean)")
    print("=" * 78)

    print("\n[1/4] Loading target dataset ...")
    df = pd.read_csv(TARGET_DATASET_PATH)
    print(f"  Loaded {len(df)} rows from: {TARGET_DATASET_PATH}")

    required = {CHAR_COL, CONTEXT_WORD_COL}
    missing = sorted(list(required - set(df.columns)))
    if missing:
        raise ValueError(f"Target dataset missing columns: {missing}.")

    print("\n[2/4] Loading embeddings .pt ...")
    characters, context_words, _pos, embeddings, frequencies = load_and_flatten_pt(EMBEDDING_PT_PATH, EMB_FIELD)
    cld = build_cld_index(characters, context_words)

    print("\n[3/4] Running λ sensitivity ...")
    corr_tables: Dict[str, Dict[float, Dict[str, Tuple[float, float]]]] = {}
    best_by_freq: Dict[str, Tuple[float, np.ndarray]] = {}

    for freq_t in FREQ_TRANSFORMS:
        all_results, corrs, best_lam = run_sensitivity(
            target_df=df,
            label=OUT_PREFIX,
            lam_values=list(LAMBDA_VALUES),
            cld=cld,
            characters=characters,
            context_words=context_words,
            embeddings=embeddings,
            frequencies=frequencies,
            freq_transform=freq_t,
            top_k=TOP_K,
        )
        corr_tables[freq_t] = corrs
        best_by_freq[freq_t] = (best_lam, all_results[best_lam])

    corr_long = corr_tables_to_long_df(corr_tables)
    corr_long.to_csv(OUT_CORR_CSV, index=False, encoding="utf-8-sig")
    print(f"\n  ✓ Saved correlations: {OUT_CORR_CSV}")

    print("\n[4/4] Plotting and saving best columns ...")

    plot_sensitivity_heatmap(
        corr_tables=corr_tables,
        lam_values=list(LAMBDA_VALUES),
        title=f"{OUT_PREFIX}: corr(log Interference, DV) across λ and freq (TOP_K={TOP_K})",
        save_path=FIG_HEATMAP,
    )

    plot_lambda_curve_entropy(
        corr_tables=corr_tables,
        lam_values=list(LAMBDA_VALUES),
        title=f"{OUT_PREFIX}: r(log Interference, Entropy) across λ (TOP_K={TOP_K})",
        save_path=FIG_LAMBDA_CURVE,
    )

    for freq_t in FREQ_TRANSFORMS:
        best_lam, best_interf = best_by_freq[freq_t]
        suffix = f"freq{freq_t}"

        col_raw = f"{OUT_PREFIX}_Interf_{suffix}"
        col_log = f"log{OUT_PREFIX}_Interf_{suffix}"
        df[col_raw] = best_interf
        df[col_log] = np.log(best_interf + 1e-30)

        plot_best_scatter(
            target_df=df,
            best_interf=best_interf,
            best_lam=best_lam,
            freq_label=freq_t,
            label=col_raw,
            save_path=FIG_SCATTER_TEMPLATE.format(freq=freq_t),
        )

        if "Entropy" in df.columns:
            tmp = df[[col_log, "Entropy"]].dropna()
            if len(tmp) > 2:
                r, p = pearsonr(tmp[col_log].values, tmp["Entropy"].values)
                sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
                print(f"  Entropy check ({freq_t}): r={r:+.4f} ({sig}) at best λ={best_lam}")

    df.to_csv(OUT_DF_CSV, index=False, encoding="utf-8-sig")
    print(f"\n  ✓ Saved df with best interference: {OUT_DF_CSV}")
    print("\nDone.")


if __name__ == "__main__":
    main()
