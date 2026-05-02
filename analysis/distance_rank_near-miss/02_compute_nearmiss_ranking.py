"""
02_compute_nearmiss_ranks.py
=============================
Run after 01_process_nearmiss_embeddings.py.

For ALL ~106k tokens in the CLD:
  1. Identify the near-miss character (top2 if correct, top1 if incorrect).
  2. Using character-level averaged embeddings, compute the rank of the near-miss
     among all 4,676 other characters (excluding the target), separately for
     meaning and sound.
  3. Save results for all tokens.

Efficiency: Since many tokens share the same target character, we pre-compute the
full pairwise distance matrix (4,677 x 4,677) for meaning and sound, then just
look up ranks per token. This takes seconds rather than hours.

Inputs (from Script 01):
  - all_token_predictions.csv
  - char_level_meaning_embeddings.pt
  - char_level_sound_embeddings.pt

Outputs:
  - all_token_nearmiss_ranks.csv: every token with its near-miss and ranks
"""

import torch
import numpy as np
import pandas as pd
import os
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================
INPUT_DIR = "analysis/distance_rank_near-miss"
OUTPUT_DIR = "analysis/distance_rank_near-miss"

# Distance metric
DISTANCE_METRIC = 'cosine'  # 'euclidean' or 'cosine'


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ==========================================
    # STEP 1: Load data
    # ==========================================
    print("=" * 60)
    print("STEP 1: Loading data")
    print("=" * 60)

    # All-token predictions from Script 01
    pred_path = os.path.join(INPUT_DIR, "all_token_predictions.csv")
    df = pd.read_csv(pred_path)
    print(f"  Loaded {len(df)} token predictions.")

    # Character-level averaged embeddings
    meaning_emb_path = os.path.join(INPUT_DIR, "char_level_meaning_embeddings.pt")
    sound_emb_path = os.path.join(INPUT_DIR, "char_level_sound_embeddings.pt")
    char_meaning = torch.load(meaning_emb_path, map_location='cpu', weights_only=False)
    char_sound = torch.load(sound_emb_path, map_location='cpu', weights_only=False)

    # Build sorted character list and index mapping
    all_chars = sorted(char_meaning.keys())
    n_chars = len(all_chars)
    char_to_idx = {c: i for i, c in enumerate(all_chars)}
    print(f"  Total unique characters: {n_chars}")

    # ==========================================
    # STEP 2: Pre-compute pairwise distance matrices
    # ==========================================
    print("\n" + "=" * 60)
    print("STEP 2: Pre-computing pairwise distance matrices")
    print("=" * 60)

    # Stack into matrices: (n_chars, 768)
    meaning_matrix = torch.stack([char_meaning[c] for c in all_chars])
    sound_matrix = torch.stack([char_sound[c] for c in all_chars])

    if DISTANCE_METRIC == 'euclidean':
        print("  Computing Euclidean distance matrices...")
        meaning_dist_matrix = torch.cdist(meaning_matrix, meaning_matrix, p=2)  # (n, n)
        sound_dist_matrix = torch.cdist(sound_matrix, sound_matrix, p=2)
    elif DISTANCE_METRIC == 'cosine':
        print("  Computing cosine distance matrices...")
        meaning_norm = meaning_matrix / (meaning_matrix.norm(dim=1, keepdim=True) + 1e-12)
        sound_norm = sound_matrix / (sound_matrix.norm(dim=1, keepdim=True) + 1e-12)
        meaning_dist_matrix = 1 - torch.mm(meaning_norm, meaning_norm.t())
        sound_dist_matrix = 1 - torch.mm(sound_norm, sound_norm.t())

    print(f"  Distance matrix shape: {meaning_dist_matrix.shape}")

    # ==========================================
    # STEP 3: Pre-compute ranking matrices
    # ==========================================
    print("\n" + "=" * 60)
    print("STEP 3: Pre-computing ranking matrices")
    print("=" * 60)

    # For each character (row), set self-distance to inf, then argsort
    meaning_dist_matrix.fill_diagonal_(float('inf'))
    sound_dist_matrix.fill_diagonal_(float('inf'))

    # argsort gives indices sorted by distance (closest first)
    meaning_sorted = torch.argsort(meaning_dist_matrix, dim=1)  # (n, n)
    sound_sorted = torch.argsort(sound_dist_matrix, dim=1)

    # Convert sorted indices to rank matrices:
    # rank_matrix[i, j] = rank of character j relative to character i (1-based)
    print("  Building rank lookup matrices...")
    meaning_rank_matrix = torch.zeros_like(meaning_sorted)
    sound_rank_matrix = torch.zeros_like(sound_sorted)

    for i in tqdm(range(n_chars), desc="  Ranking", unit="char"):
        meaning_rank_matrix[i].scatter_(0, meaning_sorted[i], torch.arange(n_chars))
        sound_rank_matrix[i].scatter_(0, sound_sorted[i], torch.arange(n_chars))

    # Convert to 1-based ranks (currently 0-based)
    meaning_rank_matrix += 1
    sound_rank_matrix += 1

    print(f"  Rank matrix shape: {meaning_rank_matrix.shape}")
    print(f"  Rank range: 1 to {n_chars - 1} (excluding self)")

    # ==========================================
    # STEP 4: Look up near-miss ranks for all tokens
    # ==========================================
    print("\n" + "=" * 60)
    print("STEP 4: Looking up near-miss ranks for all tokens")
    print("=" * 60)

    # Identify near-miss for each token
    nearmiss_chars = []
    meaning_ranks = []
    sound_ranks = []
    meaning_dists = []
    sound_dists = []

    # Reset diagonal to 0 for distance lookup (we set it to inf for ranking)
    meaning_dist_matrix.fill_diagonal_(0)
    sound_dist_matrix.fill_diagonal_(0)

    n_skipped = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="  Processing tokens", unit="token"):
        target_char = row['char']
        top1_char = row['top1_char']
        top2_char = row['top2_char']
        is_correct = row['correct']

        # Determine near-miss
        if is_correct:
            nearmiss = top2_char
        else:
            nearmiss = top1_char

        # Look up indices
        target_idx = char_to_idx.get(target_char)
        nearmiss_idx = char_to_idx.get(nearmiss)

        if target_idx is None or nearmiss_idx is None:
            nearmiss_chars.append(nearmiss)
            meaning_ranks.append(None)
            sound_ranks.append(None)
            meaning_dists.append(None)
            sound_dists.append(None)
            n_skipped += 1
            continue

        # Look up ranks from pre-computed matrices
        m_rank = meaning_rank_matrix[target_idx, nearmiss_idx].item()
        s_rank = sound_rank_matrix[target_idx, nearmiss_idx].item()

        # Look up distances
        m_dist = meaning_dist_matrix[target_idx, nearmiss_idx].item()
        s_dist = sound_dist_matrix[target_idx, nearmiss_idx].item()

        nearmiss_chars.append(nearmiss)
        meaning_ranks.append(m_rank)
        sound_ranks.append(s_rank)
        meaning_dists.append(round(m_dist, 6))
        sound_dists.append(round(s_dist, 6))

    # Add columns to dataframe
    df['nearmiss_char'] = nearmiss_chars
    df['meaning_rank'] = meaning_ranks
    df['sound_rank'] = sound_ranks
    df['meaning_dist'] = meaning_dists
    df['sound_dist'] = sound_dists

    # Determine which dimension the near-miss is closer in
    df_valid = df.dropna(subset=['meaning_rank', 'sound_rank']).copy()
    df.loc[df_valid.index, 'closer_in'] = df_valid.apply(
        lambda r: 'meaning' if r['meaning_rank'] < r['sound_rank']
        else ('sound' if r['sound_rank'] < r['meaning_rank'] else 'tied'),
        axis=1
    )

    print(f"\n  Processed {len(df)} tokens, skipped {n_skipped}")

    # ==========================================
    # STEP 5: Save results
    # ==========================================
    print("\n" + "=" * 60)
    print("STEP 5: Saving results")
    print("=" * 60)

    output_path = os.path.join(OUTPUT_DIR, "all_token_nearmiss_ranks.csv")
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"  Saved {len(df)} rows to {output_path}")

    # Quick summary
    df_valid = df.dropna(subset=['meaning_rank', 'sound_rank'])
    print(f"\n  Quick summary ({len(df_valid)} valid tokens):")
    print(f"    Mean meaning_rank: {df_valid['meaning_rank'].mean():.1f}")
    print(f"    Mean sound_rank:   {df_valid['sound_rank'].mean():.1f}")
    closer_counts = df_valid['closer_in'].value_counts()
    for label, count in closer_counts.items():
        print(f"    Closer in {label}: {count} ({count / len(df_valid) * 100:.1f}%)")

    print("\nDone!")


if __name__ == "__main__":
    main()
