"""
08_compute_type_frequency.py
============================
Compute type frequency for all characters in the CLD.

Type frequency of character C = number of distinct words in the CLD
that contain C. E.g., if 天 appears in 天气, 天空, 天然 → type_frequency(天) = 3.

Used as a control variable in crowdedness analyses (Charles, Mar 9 meeting):
high type frequency correlates with higher crowdedness mechanically, so we
partial it out when assessing whether crowdedness predicts entropy.

Input:  data/processed/word_centric_dict.json
Output: data/processed/type_frequency.csv
        Columns: character, type_frequency, log_type_frequency

Usage:
    python preprocessing/08_compute_type_frequency.py
"""

import json
import numpy as np
import pandas as pd
from collections import Counter
import os

# ==========================================
# CONFIGURATION
# ==========================================
WORD_DICT_PATH = "data/processed/word_centric_dict.json"
OUTPUT_PATH    = "data/processed/type_frequency.csv"

# ==========================================
# MAIN
# ==========================================
def main():
    print("Computing type frequency from CLD word dictionary...\n")

    with open(WORD_DICT_PATH, "r", encoding="utf-8") as f:
        cld = json.load(f)

    # Count: for each character, how many distinct words contain it
    char_type_freq = Counter()
    for word, info in cld.items():
        for ch in info["characters"]:
            char_type_freq[ch["char"]] += 1

    # Build output
    df = pd.DataFrame(
        [(char, freq) for char, freq in char_type_freq.most_common()],
        columns=["character", "type_frequency"],
    )
    df["log_type_frequency"] = np.log(df["type_frequency"])

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    # Summary
    print(f"  Total words in CLD: {len(cld)}")
    print(f"  Total unique characters: {len(df)}")
    print(f"  Type frequency range: {df['type_frequency'].min()} – {df['type_frequency'].max()}")
    print(f"  Mean: {df['type_frequency'].mean():.1f}, Median: {df['type_frequency'].median():.0f}")
    print(f"\n  Top 10:")
    print(df.head(10).to_string(index=False))
    print(f"\n  Saved → {OUTPUT_PATH}")
    print("✅ Done!")


if __name__ == "__main__":
    main()
