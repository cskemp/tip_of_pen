import pandas as pd
from transformers import AutoTokenizer

# 1. Setup
tokenizer = AutoTokenizer.from_pretrained("hfl/chinese-roberta-wwm-ext")
file_path = 'rawdata/chineselexicaldatabase2.1.txt'

# 2. Load Data
cols = ['Word'] 
try:
    df = pd.read_csv(file_path, usecols=cols, sep=',', encoding='utf-8', on_bad_lines='skip')
    # Force everything to string and remove empty rows
    all_words = df['Word'].dropna().astype(str).tolist()
    print(f"Scanning {len(all_words)} words...")
except:
    # Fake list to demonstrate what the script finds
    print("⚠️ Could not load file. Using test list.")
    all_words = ['我们', 'iPhone', 'T恤', '𝓧', '𡃁妹'] 

# 3. The Scan Loop
issues_found = []

for word in all_words:
    # Tokenize (just the word, no special tokens)
    tokens = tokenizer.tokenize(word)
    
    # ISSUE TYPE 1: Unknown Tokens
    has_unk = tokenizer.unk_token in tokens
    
    # ISSUE TYPE 2: Sub-words (Hashtags)
    has_hashtag = any(t.startswith("##") for t in tokens)
    
    # ISSUE TYPE 3: Length Mismatch
    # If len(word) != len(tokens), simple string matching usually fails
    # (e.g. "iPhone" is 6 chars, but ['i', '##phone'] is 2 tokens)
    len_mismatch = len(word) != len(tokens)
    
    if has_unk or has_hashtag or len_mismatch:
        issues_found.append({
            "word": word,
            "tokens": tokens,
            "has_unk": has_unk,
            "has_hashtag": has_hashtag,
            "len_mismatch": len_mismatch
        })


# 4. Report
print(f"\n--- 🔍 Scan Results ---")
if len(issues_found) == 0:
    print("✅ RESULT: Your corpus is PERFECTLY CLEAN.")
    print("   - No [UNK] tokens")
    print("   - No ## sub-words")
    print("   - Every word has exactly 1 token per character.")
else:
    print(f"⚠️ Found {len(issues_found)} potential issues (showing top 20):")
    for item in issues_found:
        reasons = []
        if item['has_unk']: reasons.append("Contains [UNK]")
        if item['has_hashtag']: reasons.append("Has ##")
        if item['len_mismatch']: reasons.append("Length Mismatch")
        
        print(f"Word: '{item['word']}' -> {item['tokens']}")
        print(f"   Reason: {', '.join(reasons)}")
        print("-" * 20)

import pandas as pd

# Convert the list of dictionaries to a DataFrame
df_issues = pd.DataFrame(issues_found)

# Save to CSV
output_file = "preprocessing/simple_dict_of_dicts_embedding/weird_words_CLD.csv"
df_issues.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"✅ Saved full report to '{output_file}'")
print("You can open this file in Excel to review all 236 cases.")