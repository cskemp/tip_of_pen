import torch
import pickle
import os
from transformers import AutoTokenizer, AutoModel

# 1. Paths
input_file = "preprocessing/100-1000_training/stratified_1000_dict.pkl"
output_file = "preprocessing/100-1000_training/stratified_1000_dict_meaning.pkl"

# 2. Load Model (RoBERTa)
print("--- Step 2: Meaning Embeddings (RoBERTa) ---")
tokenizer = AutoTokenizer.from_pretrained("hfl/chinese-roberta-wwm-ext")
model = AutoModel.from_pretrained("hfl/chinese-roberta-wwm-ext")
model.eval()

# 3. Robust Function (Offset Mapping)
def get_meaning_vector_robust(word, target_char, tokenizer, model):
    if not isinstance(word, str) or not isinstance(target_char, str): return None
    
    try:
        start_char_idx = word.index(target_char)
        end_char_idx = start_char_idx + len(target_char)
    except ValueError:
        return None

    inputs = tokenizer(word, return_tensors="pt", add_special_tokens=True, return_offsets_mapping=True)
    offset_mapping = inputs["offset_mapping"][0]
    
    target_token_index = None
    for i, (start, end) in enumerate(offset_mapping):
        if start == start_char_idx and end == end_char_idx:
            target_token_index = i
            break
            
    if target_token_index is None: return None

    with torch.no_grad():
        outputs = model(inputs["input_ids"], attention_mask=inputs["attention_mask"])
        hidden_states = outputs.last_hidden_state
        
    return hidden_states[0, target_token_index, :].cpu().numpy()

# 4. Process Loop
with open(input_file, "rb") as f:
    dict_data = pickle.load(f)

count = 0
total_words = len(dict_data)
print(f"Processing {total_words} words...")

for i, word in enumerate(dict_data):
    for char in dict_data[word]:
        vec = get_meaning_vector_robust(word, char, tokenizer, model)
        if vec is not None:
            dict_data[word][char]['meaning_embedding'] = vec
            count += 1
            
    # Progress Bar (Every 100 words)
    if i % 100 == 0:
        print(f"  Progress: {i}/{total_words} words done...")

# 5. Save
with open(output_file, "wb") as f:
    pickle.dump(dict_data, f)
print(f"✅ Success! Saved {count} meaning vectors to '{output_file}'")

# 6. check the structure of the saved pkl file
file_path = "preprocessing/100-1000_training/stratified_1000_dict_meaning.pkl"
import numpy as np
if os.path.exists(file_path):
    # 2. Load Data
    with open(file_path, "rb") as f:
        data_dict = pickle.load(f)
    
    print(f"✅ Successfully loaded dictionary containing {len(data_dict)} words.")
    
    # 3. Check the First 3 Words
    print("\n--- Structure Preview ---")
    count = 0
    for word in data_dict:
        if count >= 3: break
        
        print(f"📂 Word: {word}")
        for char in data_dict[word]:
            info = data_dict[word][char]
            
            # Check Pinyin
            pinyin = info.get('pinyin', 'MISSING')
            
            # Check Meaning Embedding
            if 'meaning_embedding' in info:
                emb = info['meaning_embedding']
                # Check Type and Shape
                if isinstance(emb, np.ndarray):
                    status = f"✅ NumPy Array {emb.shape}"
                else:
                    status = f"⚠️ Unexpected Type: {type(emb)}"
            else:
                status = "❌ Vector Missing"
            
            print(f"   └── Char: '{char}' | Pinyin: {pinyin} | {status}")
        
        count += 1
        print("-" * 20)

else:
    print(f"❌ Error: File not found at {file_path}")
    print("Did you run 'meaning_embedding_1000.py' yet?")