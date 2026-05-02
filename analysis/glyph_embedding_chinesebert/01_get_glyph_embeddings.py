"""
01_get_glyph_embeddings.py
===========================
Extract RAW glyph embeddings (1728-dim) for each character from ChineseBERT.

Unlike meaning embeddings, glyph embeddings are NOT contextual — each character
always maps to the same visual form embedding regardless of word context.
We use only the raw glyph embedding layer from ChineseBERT (not the full model).

Why raw (1728-dim) instead of projected (768-dim)?
  - glyph_embeddings → 1728-dim: actual rendered font pixels (3 fonts × 24×24)
  - glyph_map → 768-dim: projected for BERT's language modeling fusion
  The projected 768-dim version has almost no variance in pairwise distances
  (mean cosine distance ≈ 0.995, SD of crowdedness ≈ 0.4%), because glyph_map
  was optimized for fusion with word/pinyin embeddings, not for preserving
  fine-grained visual similarity.
  The raw 1728-dim vectors directly represent the character's visual form,
  so characters sharing radicals (e.g., 猫/猪/狗 all have 犭) should be
  genuinely closer in this space.

Model: iioSnail/ChineseBERT-base (glyph_embeddings layer only, 1728-dim output)
Method: character → tokenizer → token_id → glyph_embeddings → 1728-dim vector

Input:  word_centric_dict.json
Output: word_glyph_embeddings.pt

Output structure (same as pinyin embeddings, with 'glyph_embedding' tensor added):
{
    "自然": {
        "frequency": 115.37,
        "characters": [
            {"char": "自", "pinyin": "zi4", "position": 0, "glyph_embedding": tensor(1728)},
            {"char": "然", "pinyin": "ran2", "position": 1, "glyph_embedding": tensor(1728)}
        ]
    }
}
"""

import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

# ==========================================
# CONFIGURATION — adjust paths here
# ==========================================
# Input
DICT_FILE = "data/processed/word_centric_dict.json"

# Output
OUTPUT_FILE = "analysis/glyph_embedding_chinesebert/word_glyph_embeddings_chinesebert.pt"

# Model
MODEL_NAME = "iioSnail/ChineseBERT-base"

# ==========================================
# 1. Load resources
# ==========================================
print("Step 1: Loading dictionary...")
with open(DICT_FILE, "r", encoding="utf-8") as f:
    word_dict = json.load(f)
print(f"  Loaded {len(word_dict)} words.")

# Collect all unique characters (for progress reporting)
all_chars = set()
for word, data in word_dict.items():
    for char_info in data["characters"]:
        all_chars.add(char_info["char"])
print(f"  Unique characters: {len(all_chars)}")

print("Step 2: Loading ChineseBERT...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True, use_fast=False)
model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True)
model.eval()

# Get the raw glyph layer (NOT glyph_map)
glyph_layer = model.bert.embeddings.glyph_embeddings
print(f"  Glyph layer: {type(glyph_layer).__name__}")

# ==========================================
# 2. Helper function
# ==========================================
def encode_glyph(char, tokenizer, glyph_layer):
    """
    Convert a character to a 1728-dim raw glyph embedding
    using ChineseBERT's glyph_embeddings layer.

    Returns: tensor(1728) or None if encoding fails.
    """
    try:
        token_id = tokenizer.convert_tokens_to_ids(char)
        unk_id = tokenizer.convert_tokens_to_ids("[UNK]")

        if token_id == unk_id:
            return None

        input_ids = torch.tensor([[token_id]], dtype=torch.long)

        with torch.no_grad():
            # Only raw font pixels, NO glyph_map projection
            raw = glyph_layer(input_ids).squeeze()  # → (1728,)

        return raw

    except Exception:
        return None

# ==========================================
# 3. Pre-extract character-level embeddings (cache)
# ==========================================
# Glyph embeddings are non-contextual (same char → same vector),
# so we extract once per unique character, then attach to each word.
print("Step 3: Extracting raw glyph embeddings (1728-dim)...")

char_cache = {}
n_missing = 0

for char in tqdm(sorted(all_chars), desc="Extracting characters"):
    vec = encode_glyph(char, tokenizer, glyph_layer)
    if vec is not None:
        char_cache[char] = vec
    else:
        n_missing += 1
        if n_missing <= 10:
            print(f"  Warning: '{char}' mapped to [UNK] or failed")

print(f"  Successfully encoded: {len(char_cache)} / {len(all_chars)} characters")
if n_missing > 0:
    print(f"  Missing: {n_missing}")

# Sanity check
if char_cache:
    sample = next(iter(char_cache))
    print(f"  Sample: '{sample}' → shape {char_cache[sample].shape}")

# ==========================================
# 4. Build word-centric output
# ==========================================
print("Step 4: Building word-centric embeddings...")
final_data = {}
n_char_missing = 0

for word, data in tqdm(word_dict.items(), total=len(word_dict), desc="Building words"):
    new_char_list = []

    for char_info in data["characters"]:
        char = char_info["char"]
        char_entry = char_info.copy()

        if char in char_cache:
            char_entry["glyph_embedding"] = char_cache[char]
        else:
            n_char_missing += 1

        new_char_list.append(char_entry)

    final_data[word] = {
        "frequency": data["frequency"],
        "characters": new_char_list,
    }

# ==========================================
# 5. Save
# ==========================================
print(f"Step 5: Saving → {OUTPUT_FILE}")
torch.save(final_data, OUTPUT_FILE)

print(f"  Total words saved: {len(final_data)}")
if n_char_missing > 0:
    print(f"  Character tokens missing glyph embedding: {n_char_missing}")
print(f"  Embedding dimension: 1728")

print("\n✅ Done!")