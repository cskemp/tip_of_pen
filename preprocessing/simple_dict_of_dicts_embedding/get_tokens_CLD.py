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
except Exception as e:
    print(f"⚠️ Error loading file: {e}")
    all_words = []

# 3. The Scan Loop
all_tokens = []

for word in all_words:
    # Tokenize (just the word, no special tokens)
    tokens = tokenizer.tokenize(word)
    # store all tokens
    all_tokens.append({
        "word": word,
        "tokens": tokens
    })


# 4. Convert the list of dictionaries to a DataFrame, output all tokens
df_tokens = pd.DataFrame(all_tokens)
output_file = "preprocessing/tokens_CLD_all.csv"
df_tokens.to_csv(output_file, index=False, encoding='utf-8-sig') # Save df_tokens to CSV


# 5. filter out 216 tokens contains [UNK]
df_UNK = df_tokens[df_tokens['tokens'].str.contains("[UNK]", regex=False)]
df_clean = df_tokens[~df_tokens['tokens'].str.contains("[UNK]", regex=False)].copy()

print(df_UNK)

output_file_clean = "preprocessing/tokens_CLD_clean.csv"
df_clean.to_csv(output_file_clean, index=False, encoding='utf-8-sig') # Save df_clean to CSV
df_UNK.to_csv("preprocessing/tokens_CLD_UNK.csv", index=False, encoding='utf-8-sig') # Save df_unk to CSV