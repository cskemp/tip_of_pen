import pandas as pd
import json
import os
from tqdm import tqdm

# ==========================================
# Configuration
# ==========================================
CLD_PATH = 'rawdata/CLD_chineselexicaldatabase/chineselexicaldatabase2.1.txt'
CLEAN_TOKENS_PATH = 'preprocessing/CLD/tokens_CLD_clean.csv'
OUTPUT_DIR = 'preprocessing/CLD_dicts_embedding'
os.makedirs(OUTPUT_DIR, exist_ok=True)  # Ensure output directory exists


# 1. Load the cleaned tokens (cleaned word: all characters can be tokenized by ChineseBERT)
print("Loading clean words whitelist...")
df_clean = pd.read_csv(CLEAN_TOKENS_PATH)
valid_words_set = set(df_clean['word'].astype(str))
print(f"Valid words count: {len(valid_words_set)}") # Valid words count: 48428 (48644 - 216'UNK')


# 2. Load CLD Metadata (Word, Frequency, and Pinyin)
# We need specific columns. 'Frequency' is usually per million words.
cols_needed = [
    'Word', 'Frequency', 
    'C1', 'C2', 'C3', 'C4', 
    'C1Pinyin', 'C2Pinyin', 'C3Pinyin', 'C4Pinyin'
]
# Load CLD with columns we need
df_CLD = pd.read_csv(CLD_PATH, usecols=cols_needed, on_bad_lines='skip', dtype=str)
df_CLD['Frequency'] = pd.to_numeric(df_CLD['Frequency'], errors='coerce')
# Filter to only clean words
df_target = df_CLD[df_CLD['Word'].isin(valid_words_set)].copy()


# ==========================================
# 3. Build Word-Centric Dictionary
# ==========================================
# Dictionary Structure:
# {
#   "自然": {
#       "frequency": 123.4,
#       "chars": [
#           { "char": "自", "pinyin": "zi4", "position": 0 },
#           { "char": "然", "pinyin": "ran2", "position": 1 }
#       ]
#   }
# }
word_dict = {}
for _, row in tqdm(df_target.iterrows(), total=len(df_target), desc="Processing"):
    word = row['Word']
    freq = row['Frequency']
    char_list = []
    for i in range(1, 5):
        char_col = f'C{i}'
        pinyin_col = f'C{i}Pinyin'
        
        if char_col in row and pd.notna(row[char_col]):
            char_list.append({
                'char': row[char_col],
                'pinyin': row[pinyin_col],
                'position': i - 1  # 0-based index
            })

    if char_list: # Only add if we found valid chars
        word_dict[word] = {
            'frequency': float(freq) if pd.notna(freq) else 0.0,
            'characters': char_list
        }
# Optional: Sort dictionary by frequency (highest first)
sorted_items = sorted(word_dict.items(), key=lambda x: x[1]['frequency'], reverse=True)
sorted_word_dict = {k: v for k, v in sorted_items}

# ==========================================
# 4. Save
# ==========================================
output_file = os.path.join(OUTPUT_DIR, 'word_centric_dict.json')

print(f"--- Step 3: Saving to {output_file} ---")
with open(output_file, "w", encoding='utf-8') as f:
    json.dump(sorted_word_dict, f, ensure_ascii=False, indent=2)
print("✅ Success! Dictionary built.")


# ==========================================
# 5. Quick Check
# ==========================================
print("\n--- Structure Preview (First 3 Items) ---")
count = 0
for word, data in sorted_word_dict.items():
    if count >= 3: break
    
    print(f"📂 Word: {word} (Freq: {data['frequency']})")
    
    for char_info in data['characters']:
        print(f"   └── Char: '{char_info['char']}' | Pinyin: {char_info['pinyin']} | Pos: {char_info['position']}")
        
    count += 1
print("-" * 30)