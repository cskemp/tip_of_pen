import torch
import torch.nn as nn
import torch.optim as optim
import pickle
import pandas as pd
import numpy as np
import os

# ==========================================
# 1. CONFIGURATION
# ==========================================
DICT_PATH = "preprocessing/100-1000_training/stratified_1000_dict_meaningandpinyin.pkl"
FREQ_PATH = "preprocessing/100-1000_training/stratified_sample_1000.csv" # To get word frequencies

BATCH_SIZE = 32      # How many WORDS to sample at once
EPOCHS = 50          # How many times to loop
STEPS_PER_EPOCH = 100 # How many batches per epoch (since we sample randomly)
HIDDEN_DIM = 512     # Increased from 128 (better for 768-dim inputs)
LEARNING_RATE = 0.001

# ==========================================
# 2. THE MODEL DEFINITION (Neural Network)
# ==========================================
class SimpleCharacterModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        # Input = Sound (768) + Meaning (768) = 1536
        # two hidden layers (mapping 1,536 inputs to ~2,000 outputs)
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, sound, meaning):
        # Concatenate: [Batch, 768] + [Batch, 768] -> [Batch, 1536]
        x = torch.cat([sound, meaning], dim=1)
        
        x = self.layer1(x)
        x = self.relu(x)
        
        x = self.layer2(x)
        x = self.relu(x)
        
        logits = self.output_layer(x)
        return logits

# ==========================================
# 3. PREPARATION FUNCTIONS
# ==========================================
def prepare_data():
    print("--- Loading Data ---")
    
    # A. Load Dictionary (Embeddings)
    with open(DICT_PATH, "rb") as f:
        data_dict = pickle.load(f)
    
    # B. Load Frequencies (For Weighted Sampling)
    df_freq = pd.read_csv(FREQ_PATH)
    # Create a map: Word -> Frequency
    # Handle cases where dictionary might have words not in CSV (safety)
    freq_map = dict(zip(df_freq['Word'], df_freq['Frequency']))
    
    # C. Build Vocabulary (Label Encoder)
    # We need to map every unique character to an ID (0, 1, 2...)
    unique_chars = set()
    for word in data_dict:
        for char in data_dict[word]:
            unique_chars.add(char)
            
    char_to_id = {c: i for i, c in enumerate(sorted(unique_chars))}
    id_to_char = {i: c for c, i in char_to_id.items()}
    
    print(f"✅ Vocabulary Size: {len(unique_chars)} unique characters")
    
    # D. Prepare Sampling Lists
    # We only train on words that exist in BOTH the dict and the freq list
    valid_words = [w for w in data_dict.keys() if w in freq_map]
    
    # Calculate Probabilities
    raw_freqs = np.array([freq_map[w] for w in valid_words])
    probs = raw_freqs / raw_freqs.sum() # Normalize to sum to 1
    
    print(f"✅ Training Words: {len(valid_words)}")
    print(f"   (Top freq word '{valid_words[np.argmax(probs)]}' has prob {max(probs):.4f})")
    
    return data_dict, valid_words, probs, char_to_id, freq_map

# ==========================================
# 4. TRAINING LOOP
# ==========================================
# 1. Setup
data_dict, word_list, probabilities, char_to_id, freq_map = prepare_data()


# 2. Initialize Model
model = SimpleCharacterModel(
    input_dim=768+768, 
    hidden_dim=HIDDEN_DIM, 
    num_classes=len(char_to_id)
)

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
loss_fn = nn.CrossEntropyLoss()

print("\n--- Starting Training ---")

for epoch in range(EPOCHS):
    total_loss = 0
    
    for step in range(STEPS_PER_EPOCH):
        # A. WEIGHTED SAMPLING
        # Pick 'BATCH_SIZE' words based on frequency probability
        sampled_words = np.random.choice(word_list, size=BATCH_SIZE, p=probabilities)
        
        # B. Prepare Batch Tensors
        list_sound = []
        list_meaning = []
        list_labels = []
        
        for word in sampled_words:
            # Get characters for this word
            chars_in_word = data_dict[word]
            
            for char_key in chars_in_word:
                info = chars_in_word[char_key]
                
                # Extract Data
                if 'meaning_embedding' in info and 'pinyin_embedding' in info:
                    m_vec = info['meaning_embedding'] # Numpy array
                    p_vec = info['pinyin_embedding']  # Numpy array
                    label_id = char_to_id[char_key]   # Integer ID
                    
                    list_meaning.append(m_vec)
                    list_sound.append(p_vec)
                    list_labels.append(label_id)
        
        # Convert to Tensors
        if not list_labels: continue # Skip if empty batch (rare)
        
        tensor_meaning = torch.tensor(np.array(list_meaning), dtype=torch.float32)
        tensor_sound = torch.tensor(np.array(list_sound), dtype=torch.float32)
        tensor_labels = torch.tensor(list_labels, dtype=torch.long)
        
        # C. Forward Pass
        optimizer.zero_grad()
        logits = model(tensor_sound, tensor_meaning)
        
        # D. Loss & Backprop
        loss = loss_fn(logits, tensor_labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    avg_loss = total_loss / STEPS_PER_EPOCH
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f}")

# Epoch 1/50 | Loss: 1.7719
# Epoch 2/50 | Loss: 0.6825
# Epoch 3/50 | Loss: 0.4906
# Epoch 4/50 | Loss: 0.3721
# Epoch 5/50 | Loss: 0.2953
# Epoch 6/50 | Loss: 0.2370
# Epoch 7/50 | Loss: 0.2214
# Epoch 8/50 | Loss: 0.1753
# Epoch 9/50 | Loss: 0.1961
# Epoch 10/50 | Loss: 0.1524
# Epoch 11/50 | Loss: 0.1223
# Epoch 12/50 | Loss: 0.1349
# Epoch 13/50 | Loss: 0.1248
# Epoch 14/50 | Loss: 0.1075
# Epoch 15/50 | Loss: 0.0833
# Epoch 16/50 | Loss: 0.0906
# Epoch 17/50 | Loss: 0.1050
# Epoch 18/50 | Loss: 0.0716
# Epoch 19/50 | Loss: 0.0497
# Epoch 20/50 | Loss: 0.0776
# Epoch 21/50 | Loss: 0.0792
# Epoch 22/50 | Loss: 0.0671
# Epoch 23/50 | Loss: 0.0936
# Epoch 24/50 | Loss: 0.0636
# Epoch 25/50 | Loss: 0.0457
# Epoch 26/50 | Loss: 0.0742
# Epoch 27/50 | Loss: 0.0405
# Epoch 28/50 | Loss: 0.0417
# Epoch 29/50 | Loss: 0.0444
# Epoch 30/50 | Loss: 0.0503
# Epoch 31/50 | Loss: 0.0483
# Epoch 32/50 | Loss: 0.0441
# Epoch 33/50 | Loss: 0.0371
# Epoch 34/50 | Loss: 0.0357
# Epoch 35/50 | Loss: 0.0551
# Epoch 36/50 | Loss: 0.0390
# Epoch 37/50 | Loss: 0.0280
# Epoch 38/50 | Loss: 0.0377
# Epoch 39/50 | Loss: 0.0425
# Epoch 40/50 | Loss: 0.0345
# Epoch 41/50 | Loss: 0.0422
# Epoch 42/50 | Loss: 0.0228
# Epoch 43/50 | Loss: 0.0410
# Epoch 44/50 | Loss: 0.0337
# Epoch 45/50 | Loss: 0.0319
# Epoch 46/50 | Loss: 0.0287
# Epoch 47/50 | Loss: 0.0437
# Epoch 48/50 | Loss: 0.0154
# Epoch 49/50 | Loss: 0.0189
# Epoch 50/50 | Loss: 0.0225
# i think the model is overfitting.


# 5. CALCULATE CHARACTER FREQUENCY
print("\n--- Calculating True Character Frequencies ---")
char_freq_map = {i: 0 for i in char_to_id.values()}

for word in word_list:
    w_freq = freq_map[word]
    # Add this word's frequency to ALL its characters
    for char in data_dict[word]:
        if char in char_to_id:
            c_id = char_to_id[char]
            char_freq_map[c_id] += w_freq

print(f"✅ Calculated frequencies for {len(char_freq_map)} characters.")


# 6. Save Model
checkpoint = {
    'model_state_dict': model.state_dict(),
    'char_to_id': char_to_id, 
    'hidden_dim': HIDDEN_DIM,
    'char_freq_map': char_freq_map  # weighted characters' frequencies
}
print(f"\n📦 Checkpoint Keys: {list(checkpoint.keys())}")
torch.save(checkpoint, "preprocessing/100-1000_training/weighted_sample_model.pth")
print("✅ Model saved!")
