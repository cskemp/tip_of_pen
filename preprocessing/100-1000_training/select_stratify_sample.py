import pandas as pd
import numpy as np
import os

# 1. Setup Paths
cld_path = 'rawdata/chineselexicaldatabase2.1.txt'
UNK_words_path = 'preprocessing/tokens_CLD_UNK.csv'
output_path = 'preprocessing/100-1000_training/stratified_sample_1000.csv'

print("--- Generating Stratified Sample ---")

# 2. Load the full CLD
# We only need Word and Frequency for sampling
df = pd.read_csv(cld_path, usecols=['Word', 'Frequency'], sep=',', encoding='utf-8', on_bad_lines='skip')
print(f"Loaded CLD: {len(df)} words")

# 3. Filter out the 'Weird Words' (Quality Control)
# We don't want to sample words that we know have [UNK] tokens
if os.path.exists(UNK_words_path):
    df_bad = pd.read_csv(UNK_words_path)
    bad_list = df_bad['word'].astype(str).tolist()
    
    # Keep words NOT in the bad list
    df_clean = df[~df['Word'].isin(bad_list)].copy()
    print(f"Removed {len(bad_list)} weird words. Clean count: {len(df_clean)}")
else:
    print("⚠️ Weird words file not found. Proceeding with full list.")
    df_clean = df.copy()

# 4. Stratified Sampling Logic
# Step A: Sort by Frequency (High -> Low)
df_sorted = df_clean.sort_values(by='Frequency', ascending=False).reset_index(drop=True)

# Step B: Divide into 10 'Bins' (Deciles)
# Bin 0 = Top 10% (Most Frequent) ... Bin 9 = Bottom 10% (Least Frequent)
df_sorted['freq_bin'] = pd.qcut(df_sorted.index, q=10, labels=False)

# Step C: Sample 100 words from EACH bin
# Total = 10 * 100 = 1000 words
sampled_df = df_sorted.groupby('freq_bin').sample(n=100, random_state=42)
sampled_df = sampled_df.reset_index(drop=True)


# 5. Save
sampled_df.to_csv(output_path, index=False, encoding='utf-8-sig')

print("-" * 30)
print(f"✅ Success! Saved {len(sampled_df)} words to '{output_path}'")
print("Sample Composition:")
print(sampled_df['freq_bin'].value_counts().sort_index())
print("(100 words from every frequency rank)")