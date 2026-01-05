import json
import os
from tqdm import tqdm

INPUT_FILE = 'preprocessing/CLD_dicts_embedding/word_centric_dict.json'
OUTPUT_DIR = 'preprocessing/CLD_dicts_embedding/'

print("--- 1. Loading Word Dict ---")
with open(INPUT_FILE, 'r', encoding='utf-8') as f:
    word_dict = json.load(f)

print("--- 2. Aggregating Character Frequency ---")
char_freq_stats = {}

# read through each word
for word, data in tqdm(word_dict.items()):
    word_freq = data['frequency']
    
    # read through each character in the word
    for char_info in data['characters']:
        char = char_info['char']
        
        if char not in char_freq_stats:
            char_freq_stats[char] = 0.0
        
        # weighted frequency accumulation
        char_freq_stats[char] += word_freq

print(f"Found {len(char_freq_stats)} unique characters.")  # Found 4677 unique characters.


print("--- 3. Sorting Chars & Assigning IDs ---")
# sort by weighted frequency
sorted_chars = sorted(char_freq_stats.items(), key=lambda x: x[1], reverse=True)

char_to_idx = {}
char_meta = [] # 用列表存元数据，方便转 DataFrame 查看

# ID 0, 1 预留
char_to_idx['<PAD>'] = 0
char_to_idx['<UNK>'] = 1
current_id = 2

for char, freq in sorted_chars:
    # 1. 核心映射表
    char_to_idx[char] = current_id
    
    # 2. 详情表 (方便你写论文统计用)
    char_meta.append({
        "char": char,
        "id": current_id,
        "weighted_frequency": freq
    })
    
    current_id += 1

print("--- 4. Saving Files ---")
# 保存 ID 映射
with open(os.path.join(OUTPUT_DIR, 'char_to_idx.json'), 'w', encoding='utf-8') as f:
    json.dump(char_to_idx, f, ensure_ascii=False, indent=2)

# 保存 Meta 数据 (可选，建议保存为 CSV 方便查看)
import pandas as pd
pd.DataFrame(char_meta).to_csv(os.path.join(OUTPUT_DIR, 'char_meta.csv'), index=False)

print(f"✅ All Done! Vocab Size: {len(char_to_idx)}")
print(f"   Top 3 Chars: {char_meta[0]['char']}, {char_meta[1]['char']}, {char_meta[2]['char']}")