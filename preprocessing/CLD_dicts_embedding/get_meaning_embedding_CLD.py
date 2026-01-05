import json
import torch
import os
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

# ============================
# 1. Configuration
# ============================
INPUT_FILE = 'word_centric_dict.json'  # the dictionary file uploaded
OUTPUT_FILE = 'word_meaning_embeddings.pt' # final output file
MODEL_NAME = "hfl/chinese-roberta-wwm-ext" # pre-trained model

# check for GPU availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ============================
# 2. Load Resources
# ============================
print("Loading Dictionary...")
with open(INPUT_FILE, 'r', encoding='utf-8') as f:
    word_dict = json.load(f)

print(f"Loaded {len(word_dict)} words. Loading Model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(device)
model.eval() # eval mode

# ============================
# 3. Processing Loop
# ============================
print("Starting Embedding Extraction...")

# creat a new  dictionary to store results, keep the stucture but adding meaning embeddings
final_data = {}

# pregress bar
loop = tqdm(word_dict.items(), total=len(word_dict))

for word, data in loop:
    # 1. Prepare Input
    # 'word' is the context for meaning embedding
    inputs = tokenizer(word, return_tensors="pt", add_special_tokens=True).to(device)
    
    # 2. Run Model
    with torch.no_grad():
        outputs = model(**inputs)
        # Shape: [1, Seq_Len, 768]
        last_hidden_state = outputs.last_hidden_state.squeeze(0) # 变成 [Seq_Len, 768]
    
    # 3. Extract Vectors for each character
    # copy the orignal data structure 
    new_char_list = []
    
    for char_info in data['characters']:
        char = char_info['char']
        pos = char_info['position'] # 0, 1, 2...
        
        # BERT adds [CLS], so the real index is pos + 1
        # for example: "自然" -> [CLS] 自 然 [SEP]
        # '自' pos=0 -> index=1
        token_idx = pos + 1
        
        # 安全检查：防止 index 越界 (虽然理论上不应该)
        if token_idx < len(last_hidden_state):
            # 获取向量，并转回 CPU (为了节省显存和保存)
            vector = last_hidden_state[token_idx].cpu()
            
            # --- 关键点：把向量加入字典 ---
            # 我们保留原有的 pinyin, frequency 信息，只增加一个 'meaning_embedding' 字段
            char_info_with_vec = char_info.copy()
            char_info_with_vec['meaning_embedding'] = vector # 这是一个 Tensor
            
            new_char_list.append(char_info_with_vec)
        else:
            print(f"⚠️ Warning: Index out of bounds for word '{word}'")
    
    # 保存进大字典
    final_data[word] = {
        "frequency": data['frequency'],
        "characters": new_char_list
    }

# ============================
# 4. Save Result
# ============================
print(f"Saving to {OUTPUT_FILE}...")
# 使用 torch.save 保存，因为它能完美处理嵌套字典里的 Tensor
torch.save(final_data, OUTPUT_FILE)

print("✅ Done! You can download the .pt file now.")
