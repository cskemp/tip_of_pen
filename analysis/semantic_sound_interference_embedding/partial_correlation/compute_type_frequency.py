"""
Compute type frequency for all characters in the CLD.

Type frequency of a character C = the total number of tokens (character occurrences 
across all words) that are C in the CLD.

e.g., word 天空 contains 2 tokens: 天 and 空. Each counts toward its character's 
type frequency.

Output:
1. A CSV with type frequency for ALL characters in CLD
2. Updated 200-item CSV with type_frequency and log_type_frequency columns
"""

import json
import numpy as np
import pandas as pd
from collections import Counter

# --- Load data ---
with open("preprocessing/CLD_dicts_embedding/word_centric_dict.json", "r", encoding="utf-8") as f:
    cld = json.load(f)

df = pd.read_csv("data/df_grid_200items_hidden24_ep14_trials.csv")

# --- Build character -> type frequency mapping ---
# Count every token (character occurrence) across all words
char_type_freq = Counter()
for word, info in cld.items():
    for ch in info['characters']:
        char_type_freq[ch['char']] += 1

total_tokens = sum(char_type_freq.values())
print(f"Total words in CLD: {len(cld)}")
print(f"Total tokens in CLD: {total_tokens}")
print(f"Total unique characters: {len(char_type_freq)}")

# --- Save ALL characters type frequency ---
df_all = pd.DataFrame(
    [(char, freq) for char, freq in char_type_freq.most_common()],
    columns=['Character', 'type_frequency']
)
df_all['log_type_frequency'] = np.log(df_all['type_frequency'])

all_out_path = "data/all_characters_type_frequency_CLD.csv"
df_all.to_csv(all_out_path, index=False)
print(f"\nSaved ALL characters type frequency to: {all_out_path}")
print(f"Total characters: {len(df_all)}")
print(f"\nAll characters type frequency statistics:")
print(df_all['type_frequency'].describe())

# --- Map to 200 target characters ---
df['type_frequency'] = df['Character'].map(char_type_freq)
df['log_type_frequency'] = np.log(df['type_frequency'])

# Check for missing
missing = df[df['type_frequency'].isna()]['Character'].tolist()
if missing:
    print(f"\nWARNING: Characters not found in CLD: {missing}")
else:
    print("\nAll 200 characters found in CLD.")

# --- Summary stats for 200 items ---
print(f"\nType frequency statistics for 200 items:")
print(df['type_frequency'].describe())

print(f"\nlog_type_frequency statistics for 200 items:")
print(df['log_type_frequency'].describe())

print(f"\nTop 10 highest type frequency:")
print(df.nlargest(10, 'type_frequency')[['Character', 'Word', 'type_frequency', 'log_type_frequency']].to_string(index=False))

print(f"\nTop 10 lowest type frequency:")
print(df.nsmallest(10, 'type_frequency')[['Character', 'Word', 'type_frequency', 'log_type_frequency']].to_string(index=False))

# --- Save 200 items ---
out_path = "data/df_grid_200items_hidden24_ep14_trials_with_type_freq.csv"
df.to_csv(out_path, index=False)
print(f"\nSaved 200 items to: {out_path}")
print(f"Columns: {list(df.columns)}")