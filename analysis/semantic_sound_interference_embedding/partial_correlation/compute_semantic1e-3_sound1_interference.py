"""
Compute Semantic & Sound Interference (Cosine Distance)
========================================================

For each of the 200 target characters, computes:

  Interference(c, w0) = Σ_{(x,w)∈CLD, x≠c} exp(-λ · d_cosine(emb_{c,w0}, emb_{x,w}))

where:
  - c is the target character, w0 is the context word
  - x iterates over all tokens in CLD whose character ≠ c
  - d_cosine is cosine distance
  - No frequency weighting (f(w) = 1)

Fixed hyperparameters:
  - λ_sem   = 1e-3  (sweep point for semantic)
  - λ_sound = 1     (no significant effect of sound, so set to 1)

Outputs:
  - Updated CSV with columns:
      sem_interf_lam1e-03, log_sem_interf_lam1e-03,
      sound_interf_lam1, log_sound_interf_lam1
"""

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
import time

# ============================================================
# CONFIGURATION
# ============================================================

TARGET_DATASET_PATH  = "data/df_grid_200items_hidden24_ep14_trials_with_type_freq.csv"
SEM_EMBEDDING_PATH   = "preprocessing/CLD_dicts_embedding/word_meaning_embeddings.pt"
SOUND_EMBEDDING_PATH = "preprocessing/CLD_dicts_embedding/word_pinyin_embeddings.pt"

CHAR_COL         = "Character"
CONTEXT_WORD_COL = "Word"
SEM_EMB_FIELD    = "meaning_embedding"
SOUND_EMB_FIELD  = "pinyin_embedding"

LAMBDA_SEM   = 1e-3
LAMBDA_SOUND = 1.0

OUTPUT_PATH = "data/df_grid_200items_hidden24_ep14_trials_with_type_freq_interference.csv"


# ============================================================
# HELPER FUNCTIONS (from interaction script)
# ============================================================

def load_and_flatten_pt(pt_path: str, emb_field: str):
    """Load .pt file → parallel arrays of (characters, context_words, embeddings)."""
    print(f"  Loading: {pt_path}")
    data = torch.load(pt_path, map_location='cpu', weights_only=False)
    characters, context_words, emb_list = [], [], []
    for word, word_info in data.items():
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
    embeddings = np.stack(emb_list)
    print(f"    Instances: {len(characters)}, dim: {embeddings.shape[1]}, "
          f"unique chars: {len(set(characters))}")
    return characters, context_words, embeddings


def build_lookups(characters, context_words):
    """Build lookup dicts: (char, word) → index, and char → [indices]."""
    cw_lookup   = {}
    char_to_idx = {}
    for idx, (ch, w) in enumerate(zip(characters, context_words)):
        if (ch, w) not in cw_lookup:
            cw_lookup[(ch, w)] = idx
        char_to_idx.setdefault(ch, []).append(idx)
    char_to_idx_np = {ch: np.asarray(v, dtype=np.int64)
                      for ch, v in char_to_idx.items()}
    return cw_lookup, char_to_idx_np


def compute_interference(target_df, characters, context_words,
                         embeddings, lam, label):
    """
    Compute interference for each target character at a given λ.

    Interference(c, w0) = Σ_{(x,w)∈CLD, x≠c} exp(-λ · d_cosine(emb_{c,w0}, emb_{x,w}))

    Returns: np.ndarray of shape (n_targets,)
    """
    n_targets = len(target_df)
    n_cld     = len(characters)
    cw_lookup, char_to_idx_np = build_lookups(characters, context_words)

    result     = np.full(n_targets, np.nan)
    mask_cache = {}
    t0 = time.time()

    for i in range(n_targets):
        t_char = target_df.iloc[i][CHAR_COL]
        t_word = target_df.iloc[i][CONTEXT_WORD_COL]
        key    = (t_char, t_word)

        if key not in cw_lookup:
            print(f"    WARNING: ({t_char}, {t_word}) not found in embeddings!")
            continue

        t_idx = cw_lookup[key]
        t_emb = embeddings[t_idx : t_idx + 1]  # shape (1, dim)

        # Build competitor mask: exclude all tokens of the SAME character
        if t_char not in mask_cache:
            mask = np.ones(n_cld, dtype=bool)
            same_indices = char_to_idx_np.get(t_char)
            if same_indices is not None:
                mask[same_indices] = False
            mask_cache[t_char] = mask

        comp_mask = mask_cache[t_char]
        comp_embs = embeddings[comp_mask]

        # Cosine distance → interference
        dists = cdist(t_emb, comp_embs, metric='cosine')[0]
        result[i] = np.sum(np.exp(-lam * dists))

        if (i + 1) % 50 == 0 or i + 1 == n_targets:
            elapsed = time.time() - t0
            print(f"    {label}: {i+1:>4d}/{n_targets} ({elapsed:.1f}s)")

    return result


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("COMPUTE SEMANTIC & SOUND INTERFERENCE (cosine distance)")
    print(f"  λ_sem   = {LAMBDA_SEM}")
    print(f"  λ_sound = {LAMBDA_SOUND}")
    print("=" * 70)

    # ---- Load target data ----
    df = pd.read_csv(TARGET_DATASET_PATH)
    print(f"\n  Loaded {len(df)} targets from: {TARGET_DATASET_PATH}")

    # ---- Load embeddings ----
    print("\n  Loading SEMANTIC embeddings ...")
    sem_ch, sem_w, sem_emb = load_and_flatten_pt(SEM_EMBEDDING_PATH, SEM_EMB_FIELD)

    print("\n  Loading SOUND embeddings ...")
    snd_ch, snd_w, snd_emb = load_and_flatten_pt(SOUND_EMBEDDING_PATH, SOUND_EMB_FIELD)

    # ---- Compute semantic interference (λ = 1e-3) ----
    print(f"\n  Computing SEMANTIC interference (λ={LAMBDA_SEM}) ...")
    sem_interf = compute_interference(
        df, sem_ch, sem_w, sem_emb, lam=LAMBDA_SEM, label="SEM")

    # ---- Compute sound interference (λ = 1) ----
    print(f"\n  Computing SOUND interference (λ={LAMBDA_SOUND}) ...")
    snd_interf = compute_interference(
        df, snd_ch, snd_w, snd_emb, lam=LAMBDA_SOUND, label="SOUND")

    # ---- Add to dataframe ----
    # Column names include lambda value for clarity
    sem_col     = f"sem_interf_lam{LAMBDA_SEM:.0e}"
    sem_log_col = f"log_sem_interf_lam{LAMBDA_SEM:.0e}"
    snd_col     = f"sound_interf_lam{LAMBDA_SOUND:.0g}"
    snd_log_col = f"log_sound_interf_lam{LAMBDA_SOUND:.0g}"

    df[sem_col]     = sem_interf
    df[sem_log_col] = np.log(sem_interf + 1e-30)
    df[snd_col]     = snd_interf
    df[snd_log_col] = np.log(snd_interf + 1e-30)

    # ---- Summary stats ----
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)

    for col_name, vals in [(sem_col, sem_interf), (snd_col, snd_interf)]:
        valid = ~np.isnan(vals)
        print(f"\n  {col_name}:")
        print(f"    N valid: {valid.sum()}")
        print(f"    Min:    {vals[valid].min():.6f}")
        print(f"    Max:    {vals[valid].max():.6f}")
        print(f"    Mean:   {vals[valid].mean():.6f}")
        print(f"    Median: {np.median(vals[valid]):.6f}")
        print(f"    Std:    {vals[valid].std():.6f}")
        log_vals = np.log(vals[valid] + 1e-30)
        print(f"    Log — Min: {log_vals.min():.4f}, Max: {log_vals.max():.4f}, "
              f"Mean: {log_vals.mean():.4f}")

    # Check correlation between the two
    valid_both = ~(np.isnan(sem_interf) | np.isnan(snd_interf))
    if valid_both.sum() > 10:
        from scipy.stats import pearsonr
        r, p = pearsonr(np.log(sem_interf[valid_both] + 1e-30),
                        np.log(snd_interf[valid_both] + 1e-30))
        print(f"\n  Correlation log(sem_interf) vs log(sound_interf): r={r:.4f}, p={p:.4g}")

    # ---- Save ----
    df.to_csv(OUTPUT_PATH, index=False, encoding='utf-8-sig')
    print(f"\n  Saved to: {OUTPUT_PATH}")
    print(f"  Columns: {list(df.columns)}")
    print("\n  Done!")


if __name__ == "__main__":
    main()