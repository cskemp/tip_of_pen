"""
Diagnostic: Interference Distribution across λ values (cosine distance)
========================================================================

Purpose: Understand how correlations change across λ for SEMANTIC and SOUND
separately, using modality-specific λ grids and cosine distance.

For each λ value, plots:
  1. Distribution of raw interference values
  2. Distribution of log(interference) values
  3. Scatter of log(interference) vs Entropy
  4. What drives variation: N_comp vs mean_dist

Bug fixes vs original cosine version:
  - plot_interference_distributions: fixed misaligned scatter (e_valid mask
    was applied inconsistently to log_interf and entropy arrays)
  - compute_interference: replaced set-based mask with numpy mask
  - diagnose_variation_source: same numpy mask fix
  - Structural: distances precomputed ONCE and reused across all λ values
  - Separate LAMBDA_SEM_VALUES / LAMBDA_SOUND_VALUES grids
"""

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist, pdist
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import time
import os
from typing import List

# ============================================================
# CONFIGURATION
# ============================================================

TARGET_DATASET_PATH  = "data/df_grid_200items_hidden24_ep14_trials.csv"
SEM_EMBEDDING_PATH   = "preprocessing/CLD_dicts_embedding/word_meaning_embeddings.pt"
SOUND_EMBEDDING_PATH = "preprocessing/CLD_dicts_embedding/word_pinyin_embeddings.pt"

CHAR_COL         = "Character"
CONTEXT_WORD_COL = "Word"

SEM_EMB_FIELD   = "meaning_embedding"
SOUND_EMB_FIELD = "pinyin_embedding"

# Separate λ grids for each modality (cosine distance scale: sem~0.64, sound~0.95)
# Lower edge (0.01, 0.05) tests the flat/artifact region
# Upper edge (10, 20) tests very aggressive nearest-neighbor weighting
LAMBDA_SEM_VALUES:   List[float] = [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20]
LAMBDA_SOUND_VALUES: List[float] = [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20]

FIGURE_DIR = "figure/cosine/diagnose"
OUTPUT_DIR = "data"


# ============================================================
# LOAD FUNCTIONS
# ============================================================

def load_and_flatten_pt(pt_path, emb_field):
    """Load .pt → parallel arrays (characters, context_words, embeddings, frequencies)."""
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
    return characters, context_words, embeddings, frequencies


def build_lookups(characters, context_words):
    """Build cw_lookup and numpy-based char_to_idx."""
    cw_lookup   = {}
    char_to_idx = {}
    for idx, (ch, w) in enumerate(zip(characters, context_words)):
        if (ch, w) not in cw_lookup:
            cw_lookup[(ch, w)] = idx
        char_to_idx.setdefault(ch, []).append(idx)
    char_to_idx_np = {ch: np.asarray(v, dtype=np.int64) for ch, v in char_to_idx.items()}
    return cw_lookup, char_to_idx_np


# ============================================================
# CORE: Precompute cosine distances (reused across all λ)
# ============================================================

def precompute_distances(target_df, characters, context_words, embeddings, label):
    """
    For each target, compute cosine distances to all non-same-char competitors.
    Returns list of distance arrays (None if target not found).
    """
    n_targets = len(target_df)
    n_cld     = len(characters)

    cw_lookup, char_to_idx_np = build_lookups(characters, context_words)

    all_dists      = [None] * n_targets
    n_comp_arr     = np.full(n_targets, np.nan)
    mean_dist_arr  = np.full(n_targets, np.nan)
    n_excluded_arr = np.full(n_targets, np.nan)
    mask_cache     = {}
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

        comp_embs = embeddings[mask_cache[t_char]]
        dists     = cdist(t_emb, comp_embs, metric='cosine')[0]

        all_dists[i]      = dists
        n_comp_arr[i]     = len(dists)
        mean_dist_arr[i]  = np.mean(dists)
        n_excluded_arr[i] = n_cld - len(dists)

        if (i + 1) % 50 == 0 or i + 1 == n_targets:
            print(f"    {label}: {i+1:>4d}/{n_targets} ({time.time()-t0:.1f}s)")

    return all_dists, n_comp_arr, mean_dist_arr, n_excluded_arr


def interference_from_distances(all_dists, lam_values):
    """
    Given precomputed distances, compute interference for each λ.
    Returns dict {lam: np.ndarray of shape (n_targets,)}.
    """
    n       = len(all_dists)
    results = {float(l): np.full(n, np.nan) for l in lam_values}
    for i, dists in enumerate(all_dists):
        if dists is None:
            continue
        for lam in lam_values:
            results[float(lam)][i] = float(np.sum(np.exp(-lam * dists)))
    return results


# ============================================================
# DIAGNOSTIC 1: Distance Distribution
# ============================================================

def plot_distance_distributions(characters, embeddings, label, lam_values, save_path):
    """Plot pairwise cosine distance distribution and exp(-λ·d) at actual scale."""
    n = len(characters)
    np.random.seed(42)
    idx          = np.random.choice(n, min(3000, n), replace=False)
    sample       = embeddings[idx]
    chars_sample = [characters[i] for i in idx]

    dists = pdist(sample, metric='cosine')

    same_dists, diff_dists = [], []
    for i in range(min(1000, len(idx))):
        for j in range(i + 1, min(1000, len(idx))):
            norm_i = np.linalg.norm(sample[i])
            norm_j = np.linalg.norm(sample[j])
            if norm_i > 0 and norm_j > 0:
                d = 1 - np.dot(sample[i], sample[j]) / (norm_i * norm_j)
            else:
                continue
            if chars_sample[i] == chars_sample[j]:
                same_dists.append(d)
            else:
                diff_dists.append(d)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: All pairwise distances
    axes[0].hist(dists, bins=100, color='steelblue', alpha=0.7, density=True)
    axes[0].axvline(np.mean(dists),   color='red',    linestyle='--',
                    label=f'mean={np.mean(dists):.2f}')
    axes[0].axvline(np.median(dists), color='orange', linestyle='--',
                    label=f'median={np.median(dists):.2f}')
    axes[0].set_title(f'{label}: All pairwise distances', fontsize=11)
    axes[0].set_xlabel('cosine distance')
    axes[0].legend(fontsize=9)

    # Panel 2: Same vs different character
    if same_dists:
        axes[1].hist(same_dists, bins=50, color='red', alpha=0.5, density=True,
                     label=f'Same char (N={len(same_dists)})')
    axes[1].hist(diff_dists[:10000], bins=50, color='blue', alpha=0.5, density=True,
                 label=f'Diff char (N={min(len(diff_dists), 10000)})')
    axes[1].set_title(f'{label}: Same vs Different character', fontsize=11)
    axes[1].set_xlabel('cosine distance')
    axes[1].legend(fontsize=9)

    # Panel 3: exp(-λ·d) at actual cosine scale
    d_range = np.linspace(0, np.percentile(dists, 99), 500)
    for lam in lam_values:
        axes[2].plot(d_range, np.exp(-lam * d_range), label=f'λ={lam}', linewidth=1.5)
    axes[2].set_title(f'{label}: exp(-λ·d) at ACTUAL cosine distance scale', fontsize=11)
    axes[2].set_xlabel('cosine distance')
    axes[2].set_ylabel('exp(-λ·d)')
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    plt.suptitle(f'Distance Diagnostic: {label} (cosine)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {save_path}")

    print(f"\n  {label} cosine distance stats:")
    print(f"    All:  mean={np.mean(dists):.4f}, sd={np.std(dists):.4f}, "
          f"min={np.min(dists):.4f}, max={np.max(dists):.4f}, "
          f"CV={np.std(dists)/np.mean(dists):.4f}")
    if same_dists:
        print(f"    Same: mean={np.mean(same_dists):.4f}, "
              f"N_near_zero={sum(1 for d in same_dists if d < 0.001)}")
    print(f"    Diff: mean={np.mean(diff_dists):.4f}")


# ============================================================
# DIAGNOSTIC 2: Interference distributions across λ
# ============================================================

def plot_interference_distributions(target_df, interf_dict, lam_values, label, save_path):
    """
    For each λ, plot:
      Row 0: raw interference distribution
      Row 1: log(interference) distribution
      Row 2: log(interference) vs Entropy scatter  ← BUG FIXED
    """
    n_lam   = len(lam_values)
    entropy = target_df['Entropy'].values

    fig, axes = plt.subplots(3, n_lam, figsize=(4 * n_lam, 12))

    for col, lam in enumerate(lam_values):
        lam    = float(lam)
        interf = interf_dict[lam]

        # --- Row 0: raw distribution ---
        valid = ~np.isnan(interf)
        ax    = axes[0, col]
        ax.hist(interf[valid], bins=30, color='steelblue', alpha=0.7)
        ax.set_title(f'λ={lam}\nraw', fontsize=9)
        ax.tick_params(labelsize=7)
        cv    = np.std(interf[valid]) / np.mean(interf[valid])
        stats = (f"mean={np.mean(interf[valid]):.2e}\n"
                 f"sd={np.std(interf[valid]):.2e}\n"
                 f"CV={cv:.4f}")
        ax.text(0.05, 0.95, stats, transform=ax.transAxes,
                fontsize=7, va='top', ha='left',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # --- Row 1: log distribution ---
        log_interf_valid = np.log(interf[valid] + 1e-30)
        ax = axes[1, col]
        ax.hist(log_interf_valid, bins=30, color='darkorange', alpha=0.7)
        ax.set_title(f'λ={lam}\nlog', fontsize=9)
        ax.tick_params(labelsize=7)
        stats = (f"mean={np.mean(log_interf_valid):.2f}\n"
                 f"sd={np.std(log_interf_valid):.4f}\n"
                 f"range={np.ptp(log_interf_valid):.4f}")
        ax.text(0.05, 0.95, stats, transform=ax.transAxes,
                fontsize=7, va='top', ha='left',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # --- Row 2: log(interf) vs Entropy  [BUG FIX] ---
        # Single combined mask ensures log_interf and entropy arrays align exactly
        e_valid      = valid & target_df['Entropy'].notna().values
        log_interf_e = np.log(interf[e_valid] + 1e-30)
        entropy_e    = entropy[e_valid]

        ax = axes[2, col]
        ax.scatter(log_interf_e, entropy_e, alpha=0.4, s=15, color='forestgreen')
        ax.set_xlabel('log(Interf)', fontsize=8)
        ax.set_ylabel('Entropy', fontsize=8)
        ax.tick_params(labelsize=7)

        if len(log_interf_e) > 2:
            r, p = pearsonr(log_interf_e, entropy_e)
            sig  = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
            ax.set_title(f'λ={lam}\nr={r:.3f}{sig}', fontsize=9)
        else:
            ax.set_title(f'λ={lam}\nn/a', fontsize=9)

    fig.suptitle(f'{label}: Interference distributions across λ (cosine)\n'
                 f'Row 1: raw | Row 2: log | Row 3: log vs Entropy',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {save_path}")


# ============================================================
# DIAGNOSTIC 3: What drives variation?
# ============================================================

def plot_variation_source(target_df, interf_dict, n_comp_arr, mean_dist_arr,
                          n_excluded_arr, lam_values, label, save_path):
    """
    For each λ, plot:
      Row 0: N_comp vs log(interference)
      Row 1: mean_dist vs log(interference)
    Also prints a summary table.
    """
    n_lam = len(lam_values)
    fig, axes = plt.subplots(2, n_lam, figsize=(4 * n_lam, 8))

    print(f"\n  {label}: Variation source analysis (cosine)")
    print(f"  {'λ':>8s} | {'r(N_comp)':>12s} | {'r(mean_dist)':>12s} | "
          f"{'r(Entropy)':>12s} | {'CV(interf)':>12s}")
    print(f"  {'-' * 65}")

    for col, lam in enumerate(lam_values):
        lam    = float(lam)
        interf = interf_dict[lam]
        valid  = ~np.isnan(interf)
        log_i  = np.log(interf[valid] + 1e-30)

        # Row 0: N_comp
        ax = axes[0, col]
        ax.scatter(n_comp_arr[valid], log_i, alpha=0.4, s=15, color='steelblue')
        r_nc, _ = pearsonr(n_comp_arr[valid], log_i)
        ax.set_title(f'λ={lam}\nr(N_comp)={r_nc:.3f}', fontsize=9)
        ax.set_xlabel('N_comp', fontsize=8)
        ax.set_ylabel('log(Interf)', fontsize=8)
        ax.tick_params(labelsize=7)

        # Row 1: mean_dist
        ax = axes[1, col]
        ax.scatter(mean_dist_arr[valid], log_i, alpha=0.4, s=15, color='darkorange')
        r_md, _ = pearsonr(mean_dist_arr[valid], log_i)
        ax.set_title(f'λ={lam}\nr(mean_dist)={r_md:.3f}', fontsize=9)
        ax.set_xlabel('mean_dist (cosine)', fontsize=8)
        ax.set_ylabel('log(Interf)', fontsize=8)
        ax.tick_params(labelsize=7)

        # Entropy correlation
        e_valid  = valid & target_df['Entropy'].notna().values
        log_i_e  = np.log(interf[e_valid] + 1e-30)
        r_ent, p_ent = pearsonr(log_i_e, target_df.loc[e_valid, 'Entropy'].values)
        sig = "***" if p_ent < .001 else "**" if p_ent < .01 else "*" if p_ent < .05 else ""
        cv  = np.std(interf[valid]) / np.mean(interf[valid])

        print(f"  {lam:>8.4f} | {r_nc:>+12.4f} | {r_md:>+12.4f} | "
              f"{r_ent:>+10.4f}{sig:<3s} | {cv:>12.6f}")

    # N_excluded vs Entropy
    e_valid = ~np.isnan(n_excluded_arr) & target_df['Entropy'].notna().values
    r, p    = pearsonr(n_excluded_arr[e_valid], target_df.loc[e_valid, 'Entropy'].values)
    sig     = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
    print(f"\n  N_excluded (instances of target char) vs Entropy: r={r:+.4f} {sig}")
    print(f"  (High r here → measure capturing character productivity, not crowding)")

    fig.suptitle(f'{label}: What drives interference variation? (cosine)\n'
                 f'Row 1: N_competitors | Row 2: Mean cosine distance to competitors',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {save_path}")


# ============================================================
# MAIN
# ============================================================

def main():
    os.makedirs(FIGURE_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("INTERFERENCE DIAGNOSTIC — cosine distance")
    print(f"  λ_sem:   {LAMBDA_SEM_VALUES}")
    print(f"  λ_sound: {LAMBDA_SOUND_VALUES}")
    print("=" * 70)

    df = pd.read_csv(TARGET_DATASET_PATH)
    print(f"\n  {len(df)} targets loaded")

    print("\n  Loading SEMANTIC embeddings ...")
    sem_ch, sem_w, sem_emb, sem_freq = load_and_flatten_pt(SEM_EMBEDDING_PATH, SEM_EMB_FIELD)

    print("\n  Loading SOUND embeddings ...")
    snd_ch, snd_w, snd_emb, snd_freq = load_and_flatten_pt(SOUND_EMBEDDING_PATH, SOUND_EMB_FIELD)

    # ---- Diagnostic 1: Distance distributions ----
    print("\n[1/3] Distance distributions ...")
    plot_distance_distributions(
        sem_ch, sem_emb, "SEMANTIC", LAMBDA_SEM_VALUES,
        os.path.join(FIGURE_DIR, "diag_distance_SEMANTIC_cosine.png"))
    plot_distance_distributions(
        snd_ch, snd_emb, "SOUND", LAMBDA_SOUND_VALUES,
        os.path.join(FIGURE_DIR, "diag_distance_SOUND_cosine.png"))

    # ---- Precompute cosine distances (reused across all λ) ----
    print("\n  Precomputing SEMANTIC cosine distances ...")
    sem_dists, sem_n_comp, sem_mean_dist, sem_n_excl = precompute_distances(
        df, sem_ch, sem_w, sem_emb, "SEM")

    print("\n  Precomputing SOUND cosine distances ...")
    snd_dists, snd_n_comp, snd_mean_dist, snd_n_excl = precompute_distances(
        df, snd_ch, snd_w, snd_emb, "SOUND")

    # ---- Compute interference for all λ ----
    print("\n  Computing interference across λ ...")
    sem_interf_dict = interference_from_distances(sem_dists, LAMBDA_SEM_VALUES)
    snd_interf_dict = interference_from_distances(snd_dists, LAMBDA_SOUND_VALUES)

    # ---- Diagnostic 2: Interference distributions ----
    print("\n[2/3] Interference distributions ...")
    plot_interference_distributions(
        df, sem_interf_dict, LAMBDA_SEM_VALUES, "SEMANTIC",
        os.path.join(FIGURE_DIR, "diag_interf_dist_SEMANTIC_cosine.png"))
    plot_interference_distributions(
        df, snd_interf_dict, LAMBDA_SOUND_VALUES, "SOUND",
        os.path.join(FIGURE_DIR, "diag_interf_dist_SOUND_cosine.png"))

    # ---- Diagnostic 3: Variation source ----
    print("\n[3/3] Variation source analysis ...")
    plot_variation_source(
        df, sem_interf_dict, sem_n_comp, sem_mean_dist, sem_n_excl,
        LAMBDA_SEM_VALUES, "SEM",
        os.path.join(FIGURE_DIR, "diag_variation_SEMANTIC_cosine.png"))
    plot_variation_source(
        df, snd_interf_dict, snd_n_comp, snd_mean_dist, snd_n_excl,
        LAMBDA_SOUND_VALUES, "SOUND",
        os.path.join(FIGURE_DIR, "diag_variation_SOUND_cosine.png"))

    # ---- Save diagnostic dataframe ----
    diag_all = df.copy()

    for lam in LAMBDA_SEM_VALUES:
        lam = float(lam)
        diag_all[f'SEM_interf_lam{lam}']     = sem_interf_dict[lam]
        diag_all[f'SEM_log_interf_lam{lam}'] = np.log(sem_interf_dict[lam] + 1e-30)
    diag_all['SEM_N_comp']    = sem_n_comp
    diag_all['SEM_mean_dist'] = sem_mean_dist
    diag_all['SEM_N_excl']    = sem_n_excl

    for lam in LAMBDA_SOUND_VALUES:
        lam = float(lam)
        diag_all[f'SOUND_interf_lam{lam}']     = snd_interf_dict[lam]
        diag_all[f'SOUND_log_interf_lam{lam}'] = np.log(snd_interf_dict[lam] + 1e-30)
    diag_all['SOUND_N_comp']    = snd_n_comp
    diag_all['SOUND_mean_dist'] = snd_mean_dist
    diag_all['SOUND_N_excl']    = snd_n_excl

    out_csv = os.path.join(OUTPUT_DIR, "df_interference_diagnostic_cosine.csv")
    diag_all.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f"\n  ✓ Saved diagnostic dataframe: {out_csv}")
    print("\n  Done!")


if __name__ == "__main__":
    main()