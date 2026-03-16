"""
Regression Interaction Analysis — Cosine Distance — Frequency-Weighted
======================================================================

Extension of the original interaction script to include frequency weighting.

For each frequency mode (none / raw / log) and each (λ_sem, λ_sound) pair,
fits three nested OLS models per DV:

  Model 0 (baseline):  DV ~ log(SemInterf)
  Model 1 (main):      DV ~ log(SemInterf) + log(SoundInterf)
  Model 2 (full):      DV ~ log(SemInterf) + log(SoundInterf)
                              + log(SemInterf) × log(SoundInterf)

Interference formula:
  Interference(c, w0) = Σ_{(x,w)∈CLD, x≠c} f(w) · exp(-λ · d_cosine(emb_{c,w0}, emb_{x,w}))

  where f(w) depends on freq_mode:
    - "none": f(w) = 1  (unweighted, same as original script)
    - "raw":  f(w) = frequency(w)
    - "log":  f(w) = log(frequency(w) + 1)

Records for each (freq_mode, λ_sem, λ_sound, DV):
  - β1, β2, β3 (standardised) and their p-values
  - R² for each model
  - ΔR² (Model0→1, Model1→2)
  - F-change p-value for each ΔR²
  - r(SemInterf, SoundInterf) — multicollinearity check

Outputs:
  - CSV with full results table (all freq modes combined)
  - Heatmaps of β3 (interaction) — one figure per freq mode, 5 DV panels each
  - Heatmaps of β1, β2, ΔR² — one figure per freq mode
  - Summary table at best (λ_sem, λ_sound) printed to console
"""

import numpy as np
import pandas as pd
import torch
import statsmodels.api as sm
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, f as f_dist
from itertools import product as iterproduct
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import time
import os
from typing import List, Dict, Tuple, Optional

# ============================================================
# CONFIGURATION
# ============================================================

TARGET_DATASET_PATH  = "data/df_grid_200items_hidden24_ep14_trials.csv"
SEM_EMBEDDING_PATH   = "preprocessing/CLD_dicts_embedding/word_meaning_embeddings.pt"
SOUND_EMBEDDING_PATH = "preprocessing/CLD_dicts_embedding/word_pinyin_embeddings.pt"

CHAR_COL         = "Character"
CONTEXT_WORD_COL = "Word"
SEM_EMB_FIELD    = "meaning_embedding"
SOUND_EMB_FIELD  = "pinyin_embedding"

# Cosine distance scale: sem~0.64, sound~0.95
LAMBDA_SEM_VALUES:   List[float] = [0, 1e-5,1e-4,1e-3,1e-2, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20]
LAMBDA_SOUND_VALUES: List[float] = [0, 1e-5,1e-4,1e-3,1e-2, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20]

# Frequency weighting modes
FREQ_TRANSFORMS: List[str] = ["none", "raw", "log"]

DVS = ["Entropy", "TOP_Huang", "TOP_Wang", "logRT_Huang", "logRT_Wang"]

FIGURE_DIR = "figure/cosine/interaction"
OUTPUT_DIR = "result"
OUT_CSV    = os.path.join(OUTPUT_DIR, "regression_interaction_cosine_freq.csv")


# ============================================================
# LOAD & PRECOMPUTE
# ============================================================

def load_and_flatten_pt(pt_path: str, emb_field: str):
    """Load .pt file → parallel arrays of (characters, context_words, embeddings, frequencies)."""
    print(f"  Loading: {pt_path}")
    data = torch.load(pt_path, map_location='cpu', weights_only=False)
    characters, context_words, emb_list, freq_list = [], [], [], []
    for word, word_info in data.items():
        word_freq = word_info.get('frequency', 1)
        for char_info in word_info['characters']:
            if emb_field not in char_info:
                continue
            emb = char_info[emb_field]
            vec = (emb.detach().cpu().numpy().astype(np.float64)
                   if isinstance(emb, torch.Tensor)
                   else np.array(emb, dtype=np.float64))
            if vec.ndim > 1:
                vec = vec.flatten()
            characters.append(char_info['char'])
            context_words.append(word)
            emb_list.append(vec)
            freq_list.append(float(word_freq))
    embeddings  = np.stack(emb_list)
    frequencies = np.array(freq_list, dtype=np.float64)
    print(f"  Instances: {len(characters)}, dim: {embeddings.shape[1]}, "
          f"unique chars: {len(set(characters))}")
    print(f"  Frequency — min: {frequencies.min():.1f}, max: {frequencies.max():.1f}, "
          f"mean: {frequencies.mean():.1f}, median: {np.median(frequencies):.1f}")
    return characters, context_words, embeddings, frequencies


def build_lookups(characters, context_words):
    cw_lookup   = {}
    char_to_idx = {}
    for idx, (ch, w) in enumerate(zip(characters, context_words)):
        if (ch, w) not in cw_lookup:
            cw_lookup[(ch, w)] = idx
        char_to_idx.setdefault(ch, []).append(idx)
    char_to_idx_np = {ch: np.asarray(v, dtype=np.int64)
                      for ch, v in char_to_idx.items()}
    return cw_lookup, char_to_idx_np


def precompute_distances_and_masks(target_df, characters, context_words,
                                    embeddings, label: str):
    """
    Compute cosine distances AND return competitor masks (for frequency indexing).
    
    Returns:
        all_dists:  list of np.ndarray (one per target), cosine distances to competitors
        all_masks:  list of np.ndarray (bool), which CLD entries are competitors for each target
    """
    n_targets = len(target_df)
    n_cld     = len(characters)
    cw_lookup, char_to_idx_np = build_lookups(characters, context_words)

    all_dists = [None] * n_targets
    all_masks = [None] * n_targets
    mask_cache = {}
    t0 = time.time()

    for i in range(n_targets):
        t_char = target_df.iloc[i][CHAR_COL]
        t_word = target_df.iloc[i][CONTEXT_WORD_COL]
        key    = (t_char, t_word)
        if key not in cw_lookup:
            continue
        t_idx = cw_lookup[key]
        t_emb = embeddings[t_idx : t_idx + 1]

        if t_char not in mask_cache:
            mask = np.ones(n_cld, dtype=bool)
            same = char_to_idx_np.get(t_char)
            if same is not None:
                mask[same] = False
            mask_cache[t_char] = mask

        comp_mask    = mask_cache[t_char]
        comp_embs    = embeddings[comp_mask]
        all_dists[i] = cdist(t_emb, comp_embs, metric='cosine')[0]
        all_masks[i] = comp_mask

        if (i + 1) % 50 == 0 or i + 1 == n_targets:
            print(f"    {label}: {i+1:>4d}/{n_targets} ({time.time()-t0:.1f}s)")

    return all_dists, all_masks


def _make_freq_weights(frequencies: np.ndarray, freq_transform: str) -> np.ndarray:
    """Convert raw frequencies to weights based on transform mode."""
    if freq_transform == "raw":
        return frequencies.copy()
    if freq_transform == "log":
        return np.log(frequencies + 1.0)
    if freq_transform == "none":
        return np.ones_like(frequencies)
    raise ValueError(f"Unknown freq_transform: {freq_transform}")


def interference_from_distances_freq(
    all_dists: list,
    all_masks: list,
    frequencies: np.ndarray,
    lam_values: List[float],
    freq_transform: str,
) -> Dict[float, np.ndarray]:
    """
    Compute frequency-weighted interference for all λ values.
    
    Interference_i = Σ_j  f(w_j) · exp(-λ · d_ij)
    
    where f(w_j) is the frequency weight of competitor j's context word.
    """
    n = len(all_dists)
    weights_all = _make_freq_weights(frequencies, freq_transform)
    results = {float(l): np.full(n, np.nan) for l in lam_values}

    for i, (dists, mask) in enumerate(zip(all_dists, all_masks)):
        if dists is None or mask is None:
            continue
        comp_weights = weights_all[mask]
        for lam in lam_values:
            results[float(lam)][i] = float(np.sum(comp_weights * np.exp(-lam * dists)))

    return results


# ============================================================
# REGRESSION HELPERS
# ============================================================

def delta_r2_ftest(r2_full: float, r2_reduced: float,
                   n: int, p_full: int, p_reduced: int) -> float:
    """F-test for ΔR² when adding (p_full - p_reduced) predictors. Returns p-value."""
    delta_r2 = r2_full - r2_reduced
    df1      = p_full - p_reduced
    df2      = n - p_full - 1
    if df1 <= 0 or df2 <= 0 or delta_r2 <= 0:
        return np.nan
    F = (delta_r2 / df1) / ((1 - r2_full) / df2)
    return float(f_dist.sf(F, df1, df2))


def standardise(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / s if s > 0 else np.zeros_like(x)


def fit_nested_models(sem: np.ndarray, sound: np.ndarray,
                      dv: np.ndarray) -> Optional[dict]:
    """
    Fit three nested OLS models on standardised variables.
    Returns dict of results or None if too few observations.
    """
    valid = ~(np.isnan(sem) | np.isnan(sound) | np.isnan(dv))
    n     = valid.sum()
    if n < 10:
        return None

    S  = standardise(sem[valid])
    P  = standardise(sound[valid])
    Y  = standardise(dv[valid])
    SP = S * P

    r_sp, _ = pearsonr(S, P)

    # Model 0: DV ~ SemInterf
    X0   = sm.add_constant(S)
    res0 = sm.OLS(Y, X0).fit()
    r2_0 = res0.rsquared

    # Model 1: DV ~ SemInterf + SoundInterf
    X1   = sm.add_constant(np.column_stack([S, P]))
    res1 = sm.OLS(Y, X1).fit()
    r2_1 = res1.rsquared
    b1   = res1.params
    pv1  = res1.pvalues

    # Model 2: DV ~ SemInterf + SoundInterf + SemInterf×SoundInterf
    X2   = sm.add_constant(np.column_stack([S, P, SP]))
    res2 = sm.OLS(Y, X2).fit()
    r2_2 = res2.rsquared
    b2   = res2.params
    pv2  = res2.pvalues

    p_m0_to_m1 = delta_r2_ftest(r2_1, r2_0, n, p_full=2, p_reduced=1)
    p_m1_to_m2 = delta_r2_ftest(r2_2, r2_1, n, p_full=3, p_reduced=2)

    return dict(
        n           = n,
        r_sem_snd   = r_sp,

        r2_m0       = r2_0,

        r2_m1       = r2_1,
        b_sem_m1    = b1[1],
        b_snd_m1    = b1[2],
        p_sem_m1    = pv1[1],
        p_snd_m1    = pv1[2],
        dR2_m0_m1   = r2_1 - r2_0,
        p_dR2_m0_m1 = p_m0_to_m1,

        r2_m2       = r2_2,
        b_sem_m2    = b2[1],
        b_snd_m2    = b2[2],
        b_int_m2    = b2[3],
        p_sem_m2    = pv2[1],
        p_snd_m2    = pv2[2],
        p_int_m2    = pv2[3],
        dR2_m1_m2   = r2_2 - r2_1,
        p_dR2_m1_m2 = p_m1_to_m2,
    )


# ============================================================
# PLOTTING
# ============================================================

def sig_label(p: float) -> str:
    if np.isnan(p):  return ""
    if p < 0.001:    return "***"
    if p < 0.01:     return "**"
    if p < 0.05:     return "*"
    return ""


def plot_multi_dv_heatmaps(results_df: pd.DataFrame,
                            value_col: str, pval_col: str,
                            title_prefix: str, fname_prefix: str,
                            cbar_label: str):
    """One heatmap panel per DV with dynamic sizing."""
    n_dv = len(DVS)

    lsem  = sorted(results_df['lambda_sem'].unique())
    lsnd  = sorted(results_df['lambda_sound'].unique())
    nrow, ncol = len(lsem), len(lsnd)
    row_l = [f"{v:.4g}" for v in lsem]
    col_l = [f"{v:.4g}" for v in lsnd]

    cell_w        = 1.05
    cell_h        = 0.75
    panel_w       = max(4.5, ncol * cell_w)
    panel_h       = max(4.0, nrow * cell_h + 1.5)
    fig_w         = panel_w * n_dv + 1.0
    cell_fontsize = max(5, min(9, int(72 / ncol)))

    fig, axes = plt.subplots(1, n_dv, figsize=(fig_w, panel_h))
    if n_dv == 1:
        axes = [axes]

    for ax, dv in zip(axes, DVS):
        sub = results_df[results_df['dv'] == dv]
        mat = np.full((nrow, ncol), np.nan)
        pmt = np.full((nrow, ncol), np.nan)

        for _, row in sub.iterrows():
            r = lsem.index(row['lambda_sem'])
            c = lsnd.index(row['lambda_sound'])
            mat[r, c] = row[value_col]
            pmt[r, c] = row[pval_col]

        vmax = np.nanmax(np.abs(mat))
        vmin = -vmax

        im = ax.imshow(mat, cmap='RdBu_r', aspect='auto', vmin=vmin, vmax=vmax)
        plt.colorbar(im, ax=ax, label=cbar_label, fraction=0.046, pad=0.04)

        ax.set_xticks(range(ncol))
        ax.set_xticklabels(col_l, rotation=45, ha='right', fontsize=7)
        ax.set_yticks(range(nrow))
        ax.set_yticklabels(row_l, fontsize=7)
        ax.set_xlabel('λ_sound', fontsize=9)
        ax.set_ylabel('λ_sem',   fontsize=9)
        ax.set_title(dv, fontsize=10, fontweight='bold')

        for r in range(nrow):
            for c in range(ncol):
                val = mat[r, c]
                p   = pmt[r, c]
                if np.isnan(val):
                    continue
                star  = sig_label(p)
                color = 'white' if abs(val) > 0.6 * vmax else 'black'
                ax.text(c, r, f"{val:+.2f}{star}", ha='center', va='center',
                        fontsize=cell_fontsize, color=color)

        # Highlight best cell (by absolute value)
        best_idx = sub[value_col].abs().idxmax() if not sub.empty else None
        if best_idx is not None:
            best = sub.loc[best_idx]
            br   = lsem.index(best['lambda_sem'])
            bc   = lsnd.index(best['lambda_sound'])
            ax.add_patch(plt.Rectangle((bc - 0.5, br - 0.5), 1, 1,
                                       fill=False, edgecolor='gold',
                                       linewidth=2.5))

    fig.suptitle(f"{title_prefix}",
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(FIGURE_DIR, f"{fname_prefix}.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {path}")


# ============================================================
# MAIN
# ============================================================

def main():
    os.makedirs(FIGURE_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    total_models = (len(FREQ_TRANSFORMS)
                    * len(LAMBDA_SEM_VALUES)
                    * len(LAMBDA_SOUND_VALUES)
                    * len(DVS))

    print("=" * 70)
    print("REGRESSION INTERACTION ANALYSIS — cosine distance — frequency-weighted")
    print(f"  Freq modes:  {FREQ_TRANSFORMS}")
    print(f"  λ_sem grid   ({len(LAMBDA_SEM_VALUES)}): {LAMBDA_SEM_VALUES}")
    print(f"  λ_sound grid ({len(LAMBDA_SOUND_VALUES)}): {LAMBDA_SOUND_VALUES}")
    print(f"  Total models: {total_models}")
    print("=" * 70)

    # ---- Load data ----
    df = pd.read_csv(TARGET_DATASET_PATH)
    print(f"\n  {len(df)} targets loaded")

    print("\n  Loading SEMANTIC embeddings ...")
    sem_ch, sem_w, sem_emb, sem_freq = load_and_flatten_pt(SEM_EMBEDDING_PATH, SEM_EMB_FIELD)
    print("\n  Loading SOUND embeddings ...")
    snd_ch, snd_w, snd_emb, snd_freq = load_and_flatten_pt(SOUND_EMBEDDING_PATH, SOUND_EMB_FIELD)

    # ---- Precompute cosine distances (once — reused across all freq modes) ----
    print("\n  Precomputing SEMANTIC cosine distances ...")
    sem_dists, sem_masks = precompute_distances_and_masks(
        df, sem_ch, sem_w, sem_emb, "SEM")
    print("\n  Precomputing SOUND cosine distances ...")
    snd_dists, snd_masks = precompute_distances_and_masks(
        df, snd_ch, snd_w, snd_emb, "SOUND")

    # ---- Loop over frequency modes ----
    all_records = []

    for freq_t in FREQ_TRANSFORMS:
        print(f"\n{'='*70}")
        print(f"  FREQ MODE: {freq_t}")
        print(f"{'='*70}")

        # Compute frequency-weighted interference for all λ
        print(f"  Computing SEMANTIC interference (freq={freq_t}) ...")
        sem_interf = interference_from_distances_freq(
            sem_dists, sem_masks, sem_freq,
            LAMBDA_SEM_VALUES, freq_transform=freq_t)

        print(f"  Computing SOUND interference (freq={freq_t}) ...")
        snd_interf = interference_from_distances_freq(
            snd_dists, snd_masks, snd_freq,
            LAMBDA_SOUND_VALUES, freq_transform=freq_t)

        # Regression loop
        print(f"  Running regressions (freq={freq_t}) ...")
        t0 = time.time()
        freq_records = []

        for ls, lsnd in iterproduct(LAMBDA_SEM_VALUES, LAMBDA_SOUND_VALUES):
            ls, lsnd = float(ls), float(lsnd)

            log_sem   = np.log(sem_interf[ls]   + 1e-30)
            log_sound = np.log(snd_interf[lsnd] + 1e-30)

            for dv in DVS:
                if dv not in df.columns:
                    continue
                dv_vals = df[dv].values.astype(float)

                res = fit_nested_models(log_sem, log_sound, dv_vals)
                if res is None:
                    continue

                rec = dict(freq=freq_t, lambda_sem=ls, lambda_sound=lsnd, dv=dv)
                rec.update(res)
                freq_records.append(rec)

        print(f"  Done in {time.time()-t0:.1f}s — {len(freq_records)} rows")
        all_records.extend(freq_records)

        # ---- Plots for this freq mode ----
        freq_df = pd.DataFrame(freq_records)

        # β3 (interaction) — the main plot of interest
        plot_multi_dv_heatmaps(
            freq_df, 'b_int_m2', 'p_int_m2',
            f'β3 (interaction): b_int_m2 across λ_sem × λ_sound (cosine, freq={freq_t})',
            f'heatmap_beta_interaction_freq_{freq_t}',
            'β3 (std)')

        # β1 (semantic main effect) — sanity check
        plot_multi_dv_heatmaps(
            freq_df, 'b_sem_m1', 'p_sem_m1',
            f'β1 (semantic main): freq={freq_t} (cosine)',
            f'heatmap_beta_semantic_freq_{freq_t}',
            'β1 (std)')

        # β2 (sound main effect)
        plot_multi_dv_heatmaps(
            freq_df, 'b_snd_m1', 'p_snd_m1',
            f'β2 (sound main): freq={freq_t} (cosine)',
            f'heatmap_beta_sound_main_freq_{freq_t}',
            'β2 (std)')

        # ΔR² Model0 → Model1 (does sound add above semantics?)
        plot_multi_dv_heatmaps(
            freq_df, 'dR2_m0_m1', 'p_dR2_m0_m1',
            f'ΔR² (M0→M1, sound added): freq={freq_t} (cosine)',
            f'heatmap_dR2_sound_main_freq_{freq_t}',
            'ΔR²')

        # ΔR² Model1 → Model2 (does interaction add above main effects?)
        plot_multi_dv_heatmaps(
            freq_df, 'dR2_m1_m2', 'p_dR2_m1_m2',
            f'ΔR² (M1→M2, interaction added): freq={freq_t} (cosine)',
            f'heatmap_dR2_interaction_freq_{freq_t}',
            'ΔR²')

    # ---- Save combined CSV ----
    results_df = pd.DataFrame(all_records)
    results_df.to_csv(OUT_CSV, index=False, encoding='utf-8-sig')
    print(f"\n  ✓ Saved full results: {OUT_CSV}")

    # ---- Console summary: best per DV per freq mode ----
    print("\n" + "=" * 70)
    print("SUMMARY: Best (λ_sem, λ_sound) per DV per freq mode — by |β3|")
    print("=" * 70)

    for freq_t in FREQ_TRANSFORMS:
        print(f"\n  ── freq = {freq_t} ──")
        sub_freq = results_df[results_df['freq'] == freq_t]

        for dv in DVS:
            sub = sub_freq[sub_freq['dv'] == dv].copy()
            if sub.empty:
                continue
            best = sub.loc[sub['b_int_m2'].abs().idxmax()]
            print(f"\n    DV = {dv}")
            print(f"      Best λ_sem={best['lambda_sem']:.4g}, "
                  f"λ_sound={best['lambda_sound']:.4g}")
            print(f"      β1(sem)  = {best['b_sem_m2']:+.4f}  p={best['p_sem_m2']:.4f}"
                  f"  {sig_label(best['p_sem_m2'])}")
            print(f"      β2(snd)  = {best['b_snd_m2']:+.4f}  p={best['p_snd_m2']:.4f}"
                  f"  {sig_label(best['p_snd_m2'])}")
            print(f"      β3(int)  = {best['b_int_m2']:+.4f}  p={best['p_int_m2']:.4f}"
                  f"  {sig_label(best['p_int_m2'])}")
            print(f"      R²: M0={best['r2_m0']:.4f}  M1={best['r2_m1']:.4f}  "
                  f"M2={best['r2_m2']:.4f}")
            print(f"      ΔR²(M0→M1)={best['dR2_m0_m1']:.4f}  "
                  f"p={best['p_dR2_m0_m1']:.4f}  {sig_label(best['p_dR2_m0_m1'])}")
            print(f"      ΔR²(M1→M2)={best['dR2_m1_m2']:.4f}  "
                  f"p={best['p_dR2_m1_m2']:.4f}  {sig_label(best['p_dR2_m1_m2'])}")
            print(f"      r(Sem,Snd) = {best['r_sem_snd']:+.4f}")

    # ---- Cross-freq comparison for β3 on key DVs ----
    print("\n" + "=" * 70)
    print("CROSS-FREQ COMPARISON: β3 interaction at best λ per freq mode")
    print("=" * 70)

    for dv in DVS:
        print(f"\n  DV = {dv}")
        for freq_t in FREQ_TRANSFORMS:
            sub = results_df[(results_df['freq'] == freq_t) &
                             (results_df['dv'] == dv)].copy()
            if sub.empty:
                continue
            best = sub.loc[sub['b_int_m2'].abs().idxmax()]
            sig = sig_label(best['p_int_m2'])
            print(f"    freq={freq_t:>4s}: β3={best['b_int_m2']:+.4f} {sig:<3s}  "
                  f"(λ_sem={best['lambda_sem']:.4g}, λ_snd={best['lambda_sound']:.4g})  "
                  f"R²_M2={best['r2_m2']:.4f}")

    print("\n  Done!")


if __name__ == "__main__":
    main()