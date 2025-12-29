import torch
import torch.nn as nn
import torch.optim as optim
import pickle
import pandas as pd
import numpy as np
import os
import random

# ==========================================
# 1. CONFIGURATION
# ==========================================
DICT_PATH = "preprocessing/100-1000_training/stratified_1000_dict_meaningandpinyin.pkl"
FREQ_PATH = "preprocessing/100-1000_training/stratified_sample_1000.csv" # To get word frequencies

BATCH_SIZE = 32      # How many WORDS to sample at once
EPOCHS = 150          # How many times to loop
STEPS_PER_EPOCH = 100 # How many batches per epoch (since we sample randomly)
HIDDEN_DIM = 512     # Increased from 128 (better for 768-dim inputs)
LEARNING_RATE = 0.001
ALPHA = 0.75 # smoothing factor for frequency weighting

# Seeds for the 3 independent runs
SEEDS = [42, 43, 44]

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
    smoothed_freqs = np.power(raw_freqs, ALPHA)
    probs = smoothed_freqs / smoothed_freqs.sum() # Normalize to sum to 1
    
    print(f"✅ Training Words: {len(valid_words)}")
    print(f"   (Top freq word '{valid_words[np.argmax(probs)]}' has prob {max(probs):.4f})")
    
    return data_dict, valid_words, probs, char_to_id, freq_map


# ==========================================
# 4. CALCULATE CHARACTER FREQUENCY
# ==========================================
print("\n--- Calculating True Character Frequencies ---")
# Load the data once
data_dict, word_list, probabilities, char_to_id, freq_map = prepare_data()

char_freq_map = {i: 0 for i in char_to_id.values()}

for word in word_list:
    w_freq = freq_map[word]
    # Add this word's frequency to ALL its characters
    for char in data_dict[word]:
        if char in char_to_id:
            c_id = char_to_id[char]
            char_freq_map[c_id] += w_freq

print(f"✅ Calculated frequencies for {len(char_freq_map)} characters.")


# ==========================================
# 5. TRAINING LOOP (loop 3 times)
# ==========================================
# Start the 3 Runs
for run_idx, seed in enumerate(SEEDS):
    run_name = f"run{run_idx+1}"
    print(f"\n\n==================================")
    print(f"🚀 STARTING RUN {run_idx+1}/3 (Seed {seed})")
    print(f"==================================")
    
    # Set Random Seed for Reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    # Initialize Fresh Model
    model = SimpleCharacterModel(
        input_dim=768+768, 
        hidden_dim=HIDDEN_DIM, 
        num_classes=len(char_to_id)
    )

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()

    # Training Loop
    print("\n--- Starting Training ---")
    model.train()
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
        
        # print loss every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0: 
            avg_loss = total_loss / STEPS_PER_EPOCH
            print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f}")
    
    # Save Checkpoint for this Run
    save_path = f"models/100-1000_training/weighted_sample_model_{run_name}.pth"
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'char_to_id': char_to_id, 
        'hidden_dim': HIDDEN_DIM,
        'char_freq_map': char_freq_map,
        'run_seed': seed
    }
    torch.save(checkpoint, save_path)
    print(f"✅ Saved model to: {save_path}")

print("\n🎉 All 3 runs completed!")
