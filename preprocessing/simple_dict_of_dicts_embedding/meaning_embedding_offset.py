# get the meaning embeddings for characters in dict_of_dicts_sample
# ----------------------------------------------------------------
# 1. load the pretrained model and tokenizer
import torch
from transformers import AutoTokenizer, AutoModel
tokenizer = AutoTokenizer.from_pretrained("hfl/chinese-roberta-wwm-ext")
model = AutoModel.from_pretrained("hfl/chinese-roberta-wwm-ext")
model.eval() # set to eval mode

# 2. Function to get character embedding within a word
def get_meaning_vector_robust(word, target_char, tokenizer, model):
    """
    Uses offset_mapping to find the EXACT token for a character,
    even if the tokenizer splits words or adds '##'.
    """
    # 1. Safety Check
    if not isinstance(word, str) or not isinstance(target_char, str):
        return None
    
    # 2. Find where the character is in the ORIGINAL string
    # Example: word="归还", char="还" -> start_char_idx = 1
    try:
        start_char_idx = word.index(target_char)
        end_char_idx = start_char_idx + len(target_char) # 1 + 1 = 2
    except ValueError:
        print(f"⚠️ Character '{target_char}' not found in '{word}'")
        return None

    # 3. Tokenize with Offsets
    # return_offsets_mapping=True gives us the (start, end) for every token
    inputs = tokenizer(word, return_tensors="pt", add_special_tokens=True, return_offsets_mapping=True)
    
    # 4. Find the Token Index
    # We look for the token whose (start, end) matches our (1, 2)
    offset_mapping = inputs["offset_mapping"][0] # Shape: [Seq_Len, 2]
    target_token_index = None
    
    for i, (start, end) in enumerate(offset_mapping):
        # Check if this token covers our character exactly
        if start == start_char_idx and end == end_char_idx:
            target_token_index = i
            break
            
    if target_token_index is None:
        print(f"⚠️ Could not align token for '{target_char}'")
        return None

    # 5. Extract the Vector
    with torch.no_grad():
        outputs = model(inputs["input_ids"], attention_mask=inputs["attention_mask"])
        # hidden_states shape: [Batch=1, Seq_Len, Vector_Dim=768]
        hidden_states = outputs.last_hidden_state
        
    # THIS is where we grab the vector!
    # We take the vector at 'target_token_index' (e.g., 2)
    vector = hidden_states[0, target_token_index, :]
    
    return vector.cpu().numpy()

# 3. load the dictionary, pkl file
import pickle
with open("preprocessing/simple_dict_of_dicts_embedding/simple10_dict.pkl", "rb") as f:
        # "rb" = Read Binary
        dict_of_dicts = pickle.load(f)

# 4. Iterate through dict_of_dicts to get meaning embeddings
count = 0
for word in dict_of_dicts:
    # Loop through each character folder inside the word
    for char in dict_of_dicts[word]:
        
        # Call the function: Context = word, Target = char
        meaning_embs = get_meaning_vector_robust(word, char, tokenizer, model)
        
        if meaning_embs is not None:
            # Save it into the dictionary!
            # We use .numpy() to make it easier to view/save later
            dict_of_dicts[word][char]['meaning_embedding'] = meaning_embs
            count += 1
    print(f"✅ Finished! Generated {count} vectors.")

# 5. check the framework of Dictionary [word][char, pinyin, meaning embedding]
for word in dict_of_dicts:
    print(f"📂 Word: {word}")
    
    # Loop through the Folders (Characters)
    for char in dict_of_dicts[word]:
        data = dict_of_dicts[word][char]
        
        # Check the content
        pinyin = data.get('pinyin', 'Missing')
        
        # Check if 'meaning_embedding' key exists
        if 'meaning_embedding' in data:
            # Check shape (should be (768,))
            shape = data['meaning_embedding'].shape 
            status = f"✅ meaning_embedding (Shape: {shape})"
        else:
            status = "❌ Vector Missing"
            
        print(f"   └── Char: '{char}' | Pinyin: {pinyin} | {status}")

# 6. check the similarity of meaning_embedding between '巧' in different words
import numpy as np
from numpy.linalg import norm
def cosine_sim(vec_a, vec_b):
    # Flatten ensures we have 1D arrays (768,)
    a = vec_a.flatten()
    b = vec_b.flatten()
    return np.dot(a, b) / (norm(a) * norm(b))

# same character without near meaning
vec_chocolate = dict_of_dicts['巧克力']['巧']['meaning_embedding'].copy() # 巧克力 means chocolate
vec_coincidence = dict_of_dicts['巧合']['巧']['meaning_embedding'].copy() # 巧合 means coincidence
vec_exquisite = dict_of_dicts['小巧玲珑']['巧']['meaning_embedding'].copy() # 小巧玲珑 means exquisite
score_1 = cosine_sim(vec_chocolate, vec_coincidence)
print(f"Cosine Similarity between '巧' in '巧克力' and '巧合': {score_1:.4f}") # 0.4578
score_2 = cosine_sim(vec_chocolate, vec_exquisite)
print(f"Cosine Similarity between '巧' in '巧克力' and '小巧玲珑': {score_2:.4f}") # 0.4788
score_3 = cosine_sim(vec_coincidence, vec_exquisite)
print(f"Cosine Similarity between '巧' in '巧合' and '小巧玲珑': {score_3:.4f}") # 0.4351

# same character with near meaning
vec_we = dict_of_dicts['我们']['们']['meaning_embedding'].copy() # 我们 means we
vec_people = dict_of_dicts['人们']['们']['meaning_embedding'].copy() # 人们 means people
score_4 = cosine_sim(vec_we, vec_people)
print(f"Cosine Similarity between '们' in '我们' and '人们': {score_4:.4f}") # 0.7035



