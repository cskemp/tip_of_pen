import torch
import pickle
import os
from transformers import AutoTokenizer, AutoModel

# 1. Paths
input_file = "preprocessing/100-1000_training/stratified_1000_dict_meaning.pkl"
output_file = "preprocessing/100-1000_training/stratified_1000_dict_meaningandpinyin.pkl"

# 2. Load Model (ChineseBERT)
print("--- Step 3: Pinyin Embeddings (ChineseBERT) ---")
model_name = "iioSnail/ChineseBERT-base"
# use_fast=False is critical for accessing pinyin_dict
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, use_fast=False)
model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
model.eval()
pinyin_layer = model.bert.embeddings.pinyin_embeddings

# 3. Direct Function
def get_pinyin_vector_directly(pinyin_str, tokenizer, embedding_layer):
    ids = [0] * 8 
    for i, char in enumerate(pinyin_str[:8]):
        if char in tokenizer.pinyin_dict["char2idx"]:
            ids[i] = tokenizer.pinyin_dict["char2idx"][char]
            
    pinyin_ids_tensor = torch.tensor([ids], dtype=torch.long)
    input_tensor = pinyin_ids_tensor.unsqueeze(1) # [1, 1, 8]
    
    with torch.no_grad():
        embeddings = embedding_layer(input_tensor)
        final_vector = embeddings.squeeze()
        
    return final_vector.cpu().numpy()

# 4. Process Loop
with open(input_file, "rb") as f:
    dict_data = pickle.load(f)

count = 0
for i, word in enumerate(dict_data):
    for char in dict_data[word]:
        # Get the CORRECT pinyin from the dictionary
        target_pinyin = dict_data[word][char].get('pinyin')
        
        if target_pinyin:
            vec = get_pinyin_vector_directly(target_pinyin, tokenizer, pinyin_layer)
            if vec is not None:
                dict_data[word][char]['pinyin_embedding'] = vec
                count += 1
    
    if i % 100 == 0:
        print(f"  Progress: {i}/{len(dict_data)} words done...")


# 5. Save Final
with open(output_file, "wb") as f:
    pickle.dump(dict_data, f)
print(f"✅ DONE! Final dataset saved to '{output_file}'")
