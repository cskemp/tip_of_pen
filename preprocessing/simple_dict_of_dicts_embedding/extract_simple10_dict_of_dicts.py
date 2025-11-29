# load the CLD data
import pandas as pd
file_path = 'rawdata/chineselexicaldatabase2.1.txt'
# specify the columns to load
cols = ['Word', 'Frequency' ,'C1', 'C2', 'C3', 'C4', 'Length', 'C1Pinyin','C2Pinyin','C3Pinyin','C4Pinyin']
df = pd.read_csv(file_path, usecols=cols, sep=',', encoding='utf-8')


# ---------------------------------------------------------------
# -------- create df_sample and check the embeddings -----------
# ---------------------------------------------------------------
# 1. take some words with same embedding characters as a sample 
# '巧' in '巧克力', '巧合', '小巧玲珑' : check meaning embeddings for same character
# '还hai2有', '归还huan2' : check pinyin embeddings for polyphones
sample_list = ['我们', '人们', '还有', '归还', '自然', '自由', '我', '巧克力','巧合', '小巧玲珑' ]
# filter the dataframe for these words
if not df.empty:
    df_sample = df[df['Word'].isin(sample_list)].copy()
    print("✅ df_sample created successfully!")
    print(df_sample[['Word', 'Frequency']])
else:
    print("Skipping df_sample creation due to missing data.")
    df_sample = pd.DataFrame()

# 2. create a dictionary of dictionaries for sample words of each characters
dict_of_dicts_sample = {} # empty main dictionary
# [word][character, pinyin]
if not df_sample.empty:
    for index, row in df_sample.iterrows():
        word = row['Word']
        
        # Create the "Drawer" for this word
        dict_of_dicts_sample[word] = {}
        
        # Loop 1-4 to find characters inside the word
        for i in range(1, 5): 
            char_col = f'C{i}'
            pinyin_col = f'C{i}Pinyin'
            
            # If the character exists (is not empty)
            if char_col in row and pd.notna(row[char_col]):
                char = row[char_col]
                pinyin = row[pinyin_col]
                
                # STORE KEYS ONLY
                dict_of_dicts_sample[word][char] = {
                    'pinyin': pinyin
                }
    print(f"✅ Successfully built structure for {len(dict_of_dicts_sample)} words.")

# 3. save the dictionary as pickle file
import pickle
import os

# Define folder and filename
folder_path = "preprocessing/simple_dict_of_dicts_embedding"
file_name = "simple10_dict.pkl"
full_path = os.path.join(folder_path, file_name)

# Ensure folder exists
os.makedirs(folder_path, exist_ok=True)

# SAVE
print(f"Saving dictionary to {full_path}...")
with open(full_path, "wb") as f:
    pickle.dump(dict_of_dicts_sample, f)
print("✅ Done!")


