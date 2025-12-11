import pandas as pd
import pickle
import os

# 1. Setup Paths
cld_path = 'rawdata/chineselexicaldatabase2.1.txt'
sample_path = 'preprocessing/100-1000_training/stratified_sample_1000.csv'


# 2. Load Data
print("--- Step 1: Building Dictionary for 1000 Samples ---")

# A. Get the list of 1000 words
try:
    df_sample_list = pd.read_csv(sample_path)
    target_words = df_sample_list['Word'].tolist()
    print(f"✅ Loaded target list: {len(target_words)} words")
except FileNotFoundError:
    print(f"❌ Error: Could not find {sample_path}")
    exit()

# B. Load full CLD (to get Pinyin/Char columns)
# We need C1..C4 and Pinyin columns
cols = ['Word', 'Frequency', 'C1', 'C2', 'C3', 'C4', 'C1Pinyin', 'C2Pinyin', 'C3Pinyin', 'C4Pinyin']
df_cld = pd.read_csv(cld_path, usecols=cols, sep=',', encoding='utf-8', on_bad_lines='skip')


# C. Filter CLD to match our 1000 words
df_1000 = df_cld[df_cld['Word'].isin(target_words)].copy()
print(f"✅ Filtered CLD data: {len(df_1000)} rows found.")

# 3. Build Dictionary Structure
dict_1000 = {}

for index, row in df_1000.iterrows():
    word = row['Word']
    dict_1000[word] = {}
    
    # Loop 1-4 for characters
    for i in range(1, 5): 
        char_col = f'C{i}'
        pinyin_col = f'C{i}Pinyin'
        
        if char_col in row and pd.notna(row[char_col]):
            char = row[char_col]
            pinyin = row[pinyin_col]
            
            # Store Structure
            dict_1000[word][char] = {
                'pinyin': pinyin
                # Vectors will be added later
            }


# 4. Save
output_file = os.path.join('preprocessing/100-1000_training', 'stratified_1000_dict.pkl')

with open(output_file, "wb") as f:
    pickle.dump(dict_1000, f)

print(f"✅ Success! Saved skeleton dictionary to '{output_file}'")


# 5. Quick Check Structure of dict
print("\n--- Structure Preview (First 3 Items) ---")
count = 0
for word in dict_1000:
    if count >= 3: break
    
    print(f"📂 Word: {word}")
    char_dict = dict_1000[word]
    
    if not isinstance(char_dict, dict):
        print(f"   ❌ Error: Value for '{word}' is not a dictionary!")
        continue
        
    for char in char_dict:
        data = char_dict[char]
        # Check for 'pinyin' key
        pinyin = data.get('pinyin', 'MISSING')
        print(f"   └── Char: '{char}' | Pinyin: {pinyin}")
        
    count += 1

print("-" * 30)