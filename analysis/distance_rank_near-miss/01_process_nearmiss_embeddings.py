"""
01_process_nearmiss_embeddings.py
=================================
Run on Spartan HPC where model checkpoints and embedding files reside.

This script does three things:
1. Re-evaluate the trained model (hidden=22, epoch=5, normalized sound embeddings)
   on ALL tokens in the CLD. For each token, record top-1 through top-5 predictions,
   probabilities, entropy, and accuracy.
2. Aggregate token-level results to character-level (200-item grid can be extracted
   from this for cross-checking with previous analysis).
3. Compute character-level meaning and sound (pinyin) embeddings by averaging all
   contextualized token embeddings for each unique character.

Outputs:
  - all_token_predictions.csv: per-token model predictions (top1-5, entropy, acc)
  - char_level_predictions_summary.csv: aggregated per-character (entropy, acc, top1-5)
  - char_level_meaning_embeddings.pt: {char: mean_embedding_vector} for all unique chars
  - char_level_sound_embeddings.pt: {char: mean_embedding_vector} for all unique chars
  - char_token_counts.csv: how many tokens were averaged per character
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import json
import os
import math
from collections import defaultdict
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================
# Data files
JSON_DICT_FILE = "data/processed/word_centric_dict.json"
MEANING_FILE = "data/embeddings/word_meaning_embeddings.pt"
PINYIN_FILE = "data/embeddings/word_pinyin_embeddings.pt"

# Model checkpoint (normalized sound embeddings, hidden=22, epoch=5)
CHECKPOINT_PATH = "models/CLD_simple_ep20_min1_lr4_hidden22_spartan_normalized/CLD_simple_ep5_min1_hidden22.pth"

# Output directory
OUTPUT_DIR = "analysis/distance_rank_near-miss"

# Model hyperparameters (must match training)
HIDDEN_DIM = 22
INPUT_DIM = 1536  # 768 meaning + 768 pinyin

# Batch size for inference (no gradient needed, can be larger)
EVAL_BATCH_SIZE = 1024

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ==========================================
# MODEL DEFINITION (same as training script)
# ==========================================
class MP2CNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, num_classes)

    def forward(self, meaning, pinyin):
        x = torch.cat([meaning, pinyin], dim=1)
        x = self.layer1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.layer2(x)
        x = self.relu(x)
        logits = self.output_layer(x)
        return logits


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ==========================================
    # STEP 1: Load data
    # ==========================================
    print("=" * 60)
    print("STEP 1: Loading data")
    print("=" * 60)

    print("  Loading metadata...")
    with open(JSON_DICT_FILE, 'r', encoding='utf-8') as f:
        meta_data = json.load(f)

    print("  Loading meaning embeddings...")
    meaning_data = torch.load(MEANING_FILE, map_location='cpu', weights_only=False)

    print("  Loading pinyin embeddings...")
    pinyin_data = torch.load(PINYIN_FILE, map_location='cpu', weights_only=False)

    # --- Normalize pinyin embeddings to match meaning scale ---
    print("  Normalizing pinyin embeddings to match meaning scale...")
    meaning_norms = []
    pinyin_norms = []
    for word in meaning_data:
        if word not in pinyin_data:
            continue
        for char_info in meaning_data[word]["characters"]:
            meaning_norms.append(torch.norm(char_info["meaning_embedding"]).item())
        for char_info in pinyin_data[word]["characters"]:
            pinyin_norms.append(torch.norm(char_info["pinyin_embedding"]).item())

    avg_meaning_norm = np.mean(meaning_norms)
    avg_pinyin_norm = np.mean(pinyin_norms)
    scale_K = avg_meaning_norm / avg_pinyin_norm
    print(f"    Scale factor K = {scale_K:.4f}")

    for word in pinyin_data:
        for char_info in pinyin_data[word]["characters"]:
            char_info["pinyin_embedding"] = char_info["pinyin_embedding"] * scale_K
    print(f"    Pinyin embeddings scaled by K={scale_K:.4f}")

    # ==========================================
    # STEP 2: Build sample list and character vocabulary
    # ==========================================
    print("\n" + "=" * 60)
    print("STEP 2: Building sample list and vocabulary")
    print("=" * 60)

    unique_chars = set()
    sample_list = []

    for word, info in meta_data.items():
        if word not in meaning_data or word not in pinyin_data:
            continue
        word_freq = info.get('frequency', 0.0001)
        for char_info in info['characters']:
            target_char = char_info['char']
            pos = char_info['position']
            pinyin = char_info.get('pinyin', '')
            unique_chars.add(target_char)
            sample_list.append({
                'parent_word': word,
                'char_text': target_char,
                'vec_index': pos,
                'pinyin': pinyin,
                'word_freq': word_freq
            })

    char_to_id = {c: i for i, c in enumerate(sorted(unique_chars))}
    id_to_char = {i: c for c, i in char_to_id.items()}
    num_classes = len(char_to_id)
    print(f"  Total tokens: {len(sample_list)}")
    print(f"  Unique characters: {num_classes}")

    # ==========================================
    # STEP 3: Load trained model
    # ==========================================
    print("\n" + "=" * 60)
    print("STEP 3: Loading model checkpoint")
    print("=" * 60)

    print(f"  Checkpoint: {CHECKPOINT_PATH}")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)

    model = MP2CNet(INPUT_DIM, HIDDEN_DIM, num_classes).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()  # evaluation mode: disables dropout
    print("  Model loaded successfully (eval mode, dropout disabled).")

    # Verify char_to_id matches
    saved_char_to_id = checkpoint.get('char_to_id', None)
    if saved_char_to_id is not None:
        if saved_char_to_id == char_to_id:
            print("  char_to_id verified: matches checkpoint.")
        else:
            print("  WARNING: char_to_id mismatch! Using checkpoint's mapping.")
            char_to_id = saved_char_to_id
            id_to_char = {i: c for c, i in char_to_id.items()}
            num_classes = len(char_to_id)

    # ==========================================
    # STEP 4: Evaluate ALL tokens
    # ==========================================
    print("\n" + "=" * 60)
    print("STEP 4: Evaluating all tokens")
    print("=" * 60)

    all_results = []
    n_tokens = len(sample_list)

    with torch.no_grad():
        for batch_start in tqdm(range(0, n_tokens, EVAL_BATCH_SIZE),
                                 desc="Evaluating", unit="batch"):
            batch_end = min(batch_start + EVAL_BATCH_SIZE, n_tokens)
            batch_samples = sample_list[batch_start:batch_end]

            # Collect batch tensors
            batch_meaning = []
            batch_pinyin = []
            batch_labels = []
            batch_meta = []

            for sample in batch_samples:
                word = sample['parent_word']
                pos = sample['vec_index']
                char = sample['char_text']

                meaning_vec = meaning_data[word]['characters'][pos]['meaning_embedding'].float()
                pinyin_vec = pinyin_data[word]['characters'][pos]['pinyin_embedding'].float()
                label_id = char_to_id[char]

                batch_meaning.append(meaning_vec)
                batch_pinyin.append(pinyin_vec)
                batch_labels.append(label_id)
                batch_meta.append(sample)

            tensor_meaning = torch.stack(batch_meaning).to(device)
            tensor_pinyin = torch.stack(batch_pinyin).to(device)
            tensor_labels = torch.tensor(batch_labels, dtype=torch.long).to(device)

            # Forward pass
            logits = model(tensor_meaning, tensor_pinyin)
            probs = torch.softmax(logits, dim=1)

            # Entropy
            log_probs = torch.log(probs + 1e-12)
            entropies = -torch.sum(probs * log_probs, dim=1)

            # Top-5 predictions
            top_values, top_indices = torch.topk(probs, k=5, dim=1)

            # Target probabilities
            target_probs = probs[range(len(batch_labels)), batch_labels]

            # Process each sample in batch
            for j in range(len(batch_meta)):
                sample = batch_meta[j]
                target_id = batch_labels[j]
                target_char = sample['char_text']

                # Get target rank
                sorted_indices = torch.argsort(probs[j], descending=True)
                target_rank = (sorted_indices == target_id).nonzero(as_tuple=True)[0].item() + 1

                top1_id = top_indices[j, 0].item()
                top1_char = id_to_char[top1_id]

                result = {
                    'word': sample['parent_word'],
                    'char': target_char,
                    'pinyin': sample['pinyin'],
                    'position': sample['vec_index'],
                    'word_freq': sample['word_freq'],
                    'target_id': target_id,
                    # Top-5 predictions
                    'top1_char': top1_char,
                    'top1_prob': round(top_values[j, 0].item(), 6),
                    'top2_char': id_to_char[top_indices[j, 1].item()],
                    'top2_prob': round(top_values[j, 1].item(), 6),
                    'top3_char': id_to_char[top_indices[j, 2].item()],
                    'top3_prob': round(top_values[j, 2].item(), 6),
                    'top4_char': id_to_char[top_indices[j, 3].item()],
                    'top4_prob': round(top_values[j, 3].item(), 6),
                    'top5_char': id_to_char[top_indices[j, 4].item()],
                    'top5_prob': round(top_values[j, 4].item(), 6),
                    # Target info
                    'target_rank': target_rank,
                    'target_prob': round(target_probs[j].item(), 6),
                    'entropy': round(entropies[j].item(), 6),
                    'correct': (top1_char == target_char),
                }
                all_results.append(result)

    # Save all-token predictions
    df_all = pd.DataFrame(all_results)
    all_path = os.path.join(OUTPUT_DIR, "all_token_predictions.csv")
    df_all.to_csv(all_path, index=False, encoding='utf-8-sig')
    print(f"\n  Saved all token predictions ({len(df_all)} rows) to {all_path}")

    # Summary stats
    acc = df_all['correct'].mean()
    mean_entropy = df_all['entropy'].mean()
    print(f"  Overall accuracy: {acc*100:.2f}%")
    print(f"  Mean entropy: {mean_entropy:.4f}")

    # ==========================================
    # STEP 5: Aggregate to character-level summary
    # ==========================================
    print("\n" + "=" * 60)
    print("STEP 5: Aggregating to character-level summary")
    print("=" * 60)

    # For each unique character, compute mean entropy across all its tokens
    char_summary = df_all.groupby('char').agg(
        n_tokens=('entropy', 'size'),
        mean_entropy=('entropy', 'mean'),
        sd_entropy=('entropy', 'std'),
        accuracy=('correct', 'mean'),
        mean_target_rank=('target_rank', 'mean'),
        mean_target_prob=('target_prob', 'mean'),
    ).reset_index()

    # For each character, find the most common top1, top2 across its tokens
    def most_common_topk(group):
        top1_mode = group['top1_char'].mode()
        top2_mode = group['top2_char'].mode()
        return pd.Series({
            'most_common_top1': top1_mode.iloc[0] if len(top1_mode) > 0 else None,
            'most_common_top2': top2_mode.iloc[0] if len(top2_mode) > 0 else None,
        })

    char_topk = df_all.groupby('char').apply(most_common_topk).reset_index()
    char_summary = char_summary.merge(char_topk, on='char', how='left')

    char_summary_path = os.path.join(OUTPUT_DIR, "char_level_predictions_summary.csv")
    char_summary.to_csv(char_summary_path, index=False, encoding='utf-8-sig')
    print(f"  Saved character-level summary ({len(char_summary)} chars) to {char_summary_path}")

    # ==========================================
    # STEP 6: Compute character-level embeddings for ALL unique characters
    # ==========================================
    print("\n" + "=" * 60)
    print("STEP 6: Computing character-level averaged embeddings")
    print("=" * 60)
    print("  (Averaging all contextualized token embeddings per character)")

    # Accumulators
    meaning_sums = defaultdict(lambda: torch.zeros(768))
    sound_sums = defaultdict(lambda: torch.zeros(768))
    char_counts = defaultdict(int)

    for i, sample in enumerate(tqdm(sample_list, desc="Averaging embeddings", unit="token")):
        word = sample['parent_word']
        pos = sample['vec_index']
        char = sample['char_text']

        meaning_vec = meaning_data[word]['characters'][pos]['meaning_embedding'].float()
        pinyin_vec = pinyin_data[word]['characters'][pos]['pinyin_embedding'].float()

        meaning_sums[char] += meaning_vec
        sound_sums[char] += pinyin_vec
        char_counts[char] += 1

    # Compute means
    char_level_meaning = {}
    char_level_sound = {}
    for char in sorted(char_counts.keys()):
        count = char_counts[char]
        char_level_meaning[char] = meaning_sums[char] / count
        char_level_sound[char] = sound_sums[char] / count

    print(f"  Computed character-level embeddings for {len(char_level_meaning)} characters.")

    # Save
    meaning_emb_path = os.path.join(OUTPUT_DIR, "char_level_meaning_embeddings.pt")
    sound_emb_path = os.path.join(OUTPUT_DIR, "char_level_sound_embeddings.pt")
    torch.save(char_level_meaning, meaning_emb_path)
    torch.save(char_level_sound, sound_emb_path)
    print(f"  Saved meaning embeddings to {meaning_emb_path}")
    print(f"  Saved sound embeddings to {sound_emb_path}")

    # Save token counts
    counts_df = pd.DataFrame([
        {'char': c, 'token_count': char_counts[c]}
        for c in sorted(char_counts.keys())
    ])
    counts_path = os.path.join(OUTPUT_DIR, "char_token_counts.csv")
    counts_df.to_csv(counts_path, index=False, encoding='utf-8-sig')
    print(f"  Saved token counts to {counts_path}")

    # Token count stats
    counts_array = np.array([char_counts[c] for c in char_counts])
    print(f"\n  Token count stats:")
    print(f"    Min:    {counts_array.min()}")
    print(f"    Max:    {counts_array.max()}")
    print(f"    Mean:   {counts_array.mean():.1f}")
    print(f"    Median: {np.median(counts_array):.0f}")

    print("\n" + "=" * 60)
    print(f"DONE! All outputs saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
