# get the meaning embeddings for characters in dict_of_dicts_sample
# ----------------------------------------------------------------
# 1. load the pretrained model and tokenizer
import torch
from transformers import AutoTokenizer, AutoModel
tokenizer = AutoTokenizer.from_pretrained("hfl/chinese-roberta-wwm-ext")
model = AutoModel.from_pretrained("hfl/chinese-roberta-wwm-ext")
model.eval() # set to eval mode

# 2. Function to get character embedding within a word
def get_char_embedding_in_word(word, char, tokenizer, model):
    """
    Input: word (context), char (target)
    Output: Tensor vector (size 768)
    """
    # Safety check
    if not isinstance(word, str) or not isinstance(char, str):
        return None
    
    # 1. Tokenize the WHOLE word (Context)
    # add_special_tokens=True adds [CLS] at start and [SEP] at end
    inputs = tokenizer(word, return_tensors="pt", add_special_tokens=True)
    
    # 2. Get the specific token IDs to find where the character is
    input_ids = inputs["input_ids"][0]
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    
    # 3. Find index of the character
    # We strip '##' because RoBERTa sometimes adds it to sub-words
    positions = [i for i, tok in enumerate(tokens) if tok.replace("##", "") == char]
    
    if not positions:
        print(f"⚠️ Warning: Character '{char}' not found in word '{word}' tokens: {tokens}")
        return None

    # 4. Run the Model
    with torch.no_grad():
        outputs = model(**inputs)
        # last_hidden_state shape: [1, seq_len, 768]
        seq_output = outputs.last_hidden_state
    
    # 5. Extract vector for that specific position
    # If char appears twice (rare), we average them. Usually just one position.
    vectors = [seq_output[0, p, :] for p in positions]
    final_emb = torch.mean(torch.stack(vectors), dim=0)
    
    return final_emb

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
        meaning_embs = get_char_embedding_in_word(word, char, tokenizer, model)
        
        if meaning_embs is not None:
            # Save it into the dictionary!
            # We use .numpy() to make it easier to view/save later
            dict_of_dicts[word][char]['meaning_embedding'] = meaning_embs.numpy()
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
# 📂 Word: 自然
#    └── Char: '自' | Pinyin: zi4 | ✅ meaning_embedding (Shape: (768,))
#    └── Char: '然' | Pinyin: ran2 | ✅ meaning_embedding (Shape: (768,))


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


# 7. save the meaning_embdding inside dictionary structure
with open("preprocessing/simple_dict_of_dicts_embedding/simple10_dict_meaning.pkl", "wb") as f:
    pickle.dump(dict_of_dicts, f)
