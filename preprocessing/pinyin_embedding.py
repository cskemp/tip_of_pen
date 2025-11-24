import torch
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModel

# ---------------------------------------------------------
# 1. SETUP MODEL (Your existing working code)
# ---------------------------------------------------------
model_name = "iioSnail/ChineseBERT-base"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
model.eval()

embeddings_module = model.bert.embeddings.pinyin_embeddings

# ---------------------------------------------------------
# 2. LOAD DATA
# ---------------------------------------------------------
# Replace 'data.xlsx' with your actual file name
file_path = "preprocessing/character_id.xlsx" 
df = pd.read_excel(file_path)

# Container to store all vectors
all_vectors = []

print(f"Found {len(df)} rows. Starting extraction loop...")

# ---------------------------------------------------------
# 3. THE LOOP
# ---------------------------------------------------------
for index, row in df.iterrows():
    # Get the character from the column
    char_text = str(row['Character']).strip()
    
    # Skip empty rows if any
    if not char_text:
        continue

    # A. Tokenize
    # Note: Tokenizer adds [CLS] at start and [SEP] at end
    # So "猫" becomes -> [CLS], 猫, [SEP]
    inputs_dict = tokenizer(char_text)
    
    # B. Prepare Tensor
    # We wrap in [] to create batch dimension: Shape [1, Seq_Len, 8]
    pinyin_ids = torch.tensor([inputs_dict["pinyin_ids"]])
    
    # C. Extract Embedding
    with torch.no_grad():
        # Output Shape: [1, Seq_Len, 768]
        raw_embeds = embeddings_module(pinyin_ids)
    
    # D. Get the Specific Character Vector
    # Index 0 is [CLS], Index 1 is your Character, Index 2 is [SEP]
    # We want the vector at [0, 1, :]
    char_vector = raw_embeds[0, 1, :]
    
    # Verify shape (Should be 768)
    if char_vector.shape[0] != 768:
        print(f"Warning: Unexpected shape for {char_text}")
    
    # Store it (move to CPU and convert to numpy for safe keeping)
    all_vectors.append(char_vector.cpu())

    # Optional: Print progress every 20 rows
    if index % 20 == 0:
        print(f"Processed row {index}: {char_text}")

# ---------------------------------------------------------
# 4. check and SAVE RESULTS
# ---------------------------------------------------------
# Stack all vectors into one big tensor: Shape [200, 768]
final_tensor = torch.stack(all_vectors)
print(final_tensor.shape) # torch.Size([200, 768])

# check the similarity
similarity67 = torch.nn.functional.cosine_similarity(final_tensor[6].unsqueeze(0), final_tensor[7].unsqueeze(0))
print(f"Cosine Similarity between vector 5 and 6: {similarity67.item()}") # 0.24258071184158325 瘪bie3 vs 驳bo2
similarity78 = torch.nn.functional.cosine_similarity(final_tensor[7].unsqueeze(0), final_tensor[8].unsqueeze(0))
print(f"Cosine Similarity between vector 7 and 8: {similarity78.item()}") # 0.9999998807907104 驳bo2 vs 博bo2

similarity06 = torch.nn.functional.cosine_similarity(final_tensor[0].unsqueeze(0), final_tensor[6].unsqueeze(0))
print(f"Cosine Similarity between vector 0 and 6: {similarity06.item()}") # -0.0615917444229126 熬ao2 vs 瘪bie3

# Save as a PyTorch file (Best for future use)
output_file = "preprocessing/pinyin_embedding.pt"
torch.save(final_tensor, output_file)

print("-" * 30)
print("Extraction Complete!")
print(f"Saved {final_tensor.shape[0]} vectors to '{output_file}'")
print(f"Final Tensor Shape: {final_tensor.shape}") # Should be [200, 768]