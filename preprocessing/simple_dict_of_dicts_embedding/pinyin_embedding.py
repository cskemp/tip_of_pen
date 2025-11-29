# get the pinyin embeddings for characters in dict_of_dicts_sample
# ----------------------------------------------------------------
# 1. load pre-trained pinyin embeddings
import torch
from transformers import AutoTokenizer, AutoModel
model_name = "iioSnail/ChineseBERT-base"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
model.eval() # pinyinembeddings_module = model.bert.embeddings.pinyin_embeddings

# 2. function to get pinyin embedding of specific pinyin
def get_pinyin_vector_directly(pinyin_str, tokenizer, model):
    """
    Input: Single pinyin string (e.g., "hao2")
    Output: Numpy vector (shape 768)
    """
    # 1. Prepare ID container (Fixed length of 8)
    ids = [0] * 8 
    
    # 2. Convert string to IDs using the map you found
    # We slice [:8] just in case the string is too long
    for i, char in enumerate(pinyin_str[:8]):
        if char in tokenizer.pinyin_dict["char2idx"]:
            ids[i] = tokenizer.pinyin_dict["char2idx"][char]
            
    # 3. Create Tensor
    # Shape: [Batch=1, Pinyin_Len=8]
    pinyin_ids_tensor = torch.tensor([ids], dtype=torch.long)
    
    # 4. Get Embedding
    # The layer expects [Batch, Seq_Len, Pinyin_Len] -> [1, 1, 8]
    input_tensor = pinyin_ids_tensor.unsqueeze(1)
    
    with torch.no_grad():
        # Output: [1, 1, 768]
        embeddings = model.bert.embeddings.pinyin_embeddings(input_tensor)
        
        # Remove extra dimensions to get just the vector [768]
        final_vector = embeddings.squeeze()
        
    return final_vector.cpu().numpy()

# 3. load the dictionary, pkl file
import pickle
with open("preprocessing/simple_dict_of_dicts_embedding/simple10_dict.pkl", "rb") as f:
        # "rb" = Read Binary
        dict_of_dicts = pickle.load(f)

# 4. Iterate through dict_of_dicts to get pinyin embeddings
count = 0
for word in dict_of_dicts:
    for char in dict_of_dicts[word]:
        data = dict_of_dicts[word][char]
        
        # 1. Get the CORRECT pinyin from your dict (e.g., "hai2")
        correct_pinyin = data.get('pinyin')
        
        if correct_pinyin:
            # 2. Force the model to use THIS pinyin
            vec = get_pinyin_vector_directly(correct_pinyin, tokenizer, model)
            
            if vec is not None:
                dict_of_dicts[word][char]['pinyin_embedding'] = vec
                count += 1

print(f"✅ Finished! Generated {count} vectors using GROUND TRUTH pinyin.")

# 5. check the framework of Dictionary [word][char, pinyin, pinyin embedding]
for word in dict_of_dicts:
    print(f"📂 Word: {word}")
    
    # Loop through the Folders (Characters)
    for char in dict_of_dicts[word]:
        data = dict_of_dicts[word][char]
        pinyin = data.get('pinyin', 'N/A')

        # Check Pinyin Embedding (ChineseBERT)
        if 'pinyin_embedding' in data:
            p_shape = data['pinyin_embedding'].shape
            p_status = f"✅ pinyin_embedding (Shape: {p_shape})"
        else:
            p_status = "❌ pinyin_embedding MISSING"
            
        # Print the combined line
        print(f"   └── Char: '{char}' | Pinyin: {pinyin} | {p_status}")
# 📂 Word: 归还
#    └── Char: '归' | Pinyin: gui1 | ✅ pinyin_embedding (Shape: (768,))
#    └── Char: '还' | Pinyin: huan2 | ✅ pinyin_embedding (Shape: (768,))

# 6. check the similarity between pinyin embeddings of '还' in '归还' '还有' and 
import numpy as np
from numpy.linalg import norm
def cosine_sim(vec_a, vec_b):
    # Flatten ensures we have 1D arrays (768,)
    a = vec_a.flatten()
    b = vec_b.flatten()
    return np.dot(a, b) / (norm(a) * norm(b))
# same character with different sound
pinyin_hai2 = dict_of_dicts['还有']['还']['pinyin_embedding'].copy() # 还hai2有
pinyin_huan2 = dict_of_dicts['归还']['还']['pinyin_embedding'].copy() # 归还huan2
score_p1 = cosine_sim(pinyin_hai2, pinyin_huan2)
print(f"pinyin Cosine Similarity between '还' in '还有' and '归还': {score_p1:.4f}") # 0.1247

# same character with same sound
pinyin_chocolate = dict_of_dicts['巧克力']['巧']['pinyin_embedding'].copy() # 巧克力 qiao3
pinyin_coincidence = dict_of_dicts['巧合']['巧']['pinyin_embedding'].copy() # 巧合 qiao3
score_p2 = cosine_sim(pinyin_chocolate, pinyin_coincidence)
print(f"pinyin Cosine Similarity between '巧' in '巧克力' and '巧合': {score_p2:.4f}") # 1.0000


# 7. save the pinyin_embdding inside dictionary structure
with open("preprocessing/simple_dict_of_dicts_embedding/simple10_dict_pinyin.pkl", "wb") as f:
    pickle.dump(dict_of_dicts, f)

