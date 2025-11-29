import torch

# Load pre-trained Chinese RoBERTa model and tokenizer
from transformers import AutoTokenizer, AutoModel
tokenizer = AutoTokenizer.from_pretrained("hfl/chinese-roberta-wwm-ext")
model = AutoModel.from_pretrained("hfl/chinese-roberta-wwm-ext")
model.eval() # set to eval mode

# Function to get character embedding within a word
def get_char_embedding_in_word(word, char, tokenizer, model):
        # handle missing values (NaN)
    if pd.isna(word) or pd.isna(char):
        return None
    
    encoding = tokenizer(str(word), return_tensors="pt", add_special_tokens=True)
    tokens = tokenizer.convert_ids_to_tokens(encoding["input_ids"][0])

    # find positions of the character
    positions = [i for i, tok in enumerate(tokens) if tok == str(char)]
    if not positions:
        return None  # char not found

    with torch.no_grad():
        outputs = model(**encoding)
        seq_output = outputs.last_hidden_state

    # if multiple positions: average (or pick the first)
    embs = [seq_output[0, p, :] for p in positions]
    char_emb = torch.mean(torch.stack(embs, dim=0), dim=0)
    return char_emb

# Load character and word in Excel file
import pandas as pd
file_path = "preprocessing/character_id.xlsx"
df = pd.read_excel(file_path)

# Iterate through DataFrame and get meaning_embeddings
embeddings = []
failed_rows = []

for idx, row in df.iterrows():
    word = row["Word"]      # change to your real column name
    char = row["Character"]      # change to your real column name
    
    emb = get_char_embedding_in_word(
        word,
        char,
        tokenizer,
        model
    )
    
    if emb is None:
        failed_rows.append(idx)
        embeddings.append(None)
    else:
        embeddings.append(emb.cpu())

# Convert list to tensor
meaning_emb_tensor = torch.stack(embeddings)  # [200, 768]

# save meaning_embeddings
torch.save(meaning_emb_tensor, "preprocessing/meaning_embedding.pt")

# check the meaning_embedding after loading a corpus, because no same character in this excel, it's hard to define the semantic similarity
