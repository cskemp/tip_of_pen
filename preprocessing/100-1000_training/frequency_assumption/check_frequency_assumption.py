# ==========================================
# check the first assumption: Higher frequency characters have lower entropy
# ==========================================

import torch
import torch.nn as nn
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import os

# ==========================================
# 1. CONFIGURATION
# ==========================================
DICT_PATH = "preprocessing/100-1000_training/stratified_1000_dict_meaningandpinyin.pkl"
MODEL_PATH = "preprocessing/100-1000_training/weighted_sample_model.pth"

print("--- Testing Assumption 1: Frequency vs Entropy ---")

# ==========================================
# 2. DEFINE MODEL CLASS (Must match training)
# ==========================================
class SimpleCharacterModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, sound, meaning):
        x = torch.cat([sound, meaning], dim=1)
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        x = self.relu(x)
        logits = self.output_layer(x)
        return logits

def calculate_entropy(logits):
    # Turn scores into probabilities
    probs = torch.softmax(logits, dim=1)
    # Entropy = -Sum(p * log(p))
    entropy = -torch.sum(probs * torch.log(probs + 1e-9), dim=1)
    return entropy.item()

# ==========================================
# 3. LOAD CHECKPOINT (The Suitcase)
# ==========================================
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("❌ Model file missing! Did you fix the save code?")

print(f"Loading checkpoint from {MODEL_PATH}...")
checkpoint = torch.load(MODEL_PATH)

# A. Unpack the Vocabulary
char_to_id = checkpoint['char_to_id']
hidden_dim = checkpoint['hidden_dim']
char_freq_map = checkpoint['char_freq_map']  # <--- CRITICAL: Get True Char Freqs

print(f"✅ Vocabulary loaded: {len(char_to_id)} characters.")
print(f"✅ Frequency Data loaded for {len(char_freq_map)} characters.")

# B. Build the Model Structure
model = SimpleCharacterModel(1536, hidden_dim, len(char_to_id))
model.load_state_dict(checkpoint['model_state_dict'])
model.eval() # Important: Switch to Eval mode

# ==========================================
# 4. LOAD EMBEDDINGS
# ==========================================
with open(DICT_PATH, "rb") as f:
    data_dict = pickle.load(f)


# ==========================================
# 5. RUN ANALYSIS LOOP
# ==========================================
results = []
print("Running Predictions on all words...")

with torch.no_grad():
    for word in data_dict:
        # Loop through characters
        for char in data_dict[word]:
            
            # Skip if char not in our vocabulary (e.g. rare filtered ones)
            if char not in char_to_id: continue
            
            # Get ID and True Frequency
            c_id = char_to_id[char]
            true_freq = char_freq_map.get(c_id, 0)
            
            if true_freq == 0: continue # Skip if no data
            
            info = data_dict[word][char]
            
            if 'meaning_embedding' in info:
                # Prepare Inputs
                m = torch.from_numpy(info['meaning_embedding']).unsqueeze(0).float()
                p = torch.from_numpy(info['pinyin_embedding']).unsqueeze(0).float()
                # Run Model
                logits = model(p, m)
                entropy = calculate_entropy(logits)
                
                results.append({
                    "Character": char,
                    # USE TRUE CHARACTER FREQUENCY HERE
                    "LogFreq": np.log(true_freq + 1), 
                    "Entropy": entropy
                })

# ==========================================
# 6. correlation RESULTS & PLOT (weighted characters' frequency and entropy)
# ==========================================
df = pd.DataFrame(results)

df_grouped = df.groupby('Character').agg({
    'LogFreq': 'mean', 
    'Entropy': 'mean'
}).reset_index()

corr, p_val = pearsonr(df_grouped['LogFreq'], df_grouped['Entropy'])

print("\n" + "="*30)
print(f"📊 RESULTS ({len(df_grouped)} unique characters)")
print(f"Correlation: {corr:.4f}")
print(f"P-Value:     {p_val:.4e}")
print("="*30)

if corr < 0:
    print("✅ SUCCESS: Negative correlation found.")
else:
    print("❓ NOTE: Correlation is weak/positive.")

# Plot
plt.figure(figsize=(10, 6))
plt.scatter(df_grouped['LogFreq'], df_grouped['Entropy'], alpha=0.4, s=20, c='purple')
plt.xlabel("Log Character Frequency")
plt.ylabel("Mean Entropy (Uncertainty)")
plt.title(f"Assumption 1: Character Freq vs Entropy (r={corr:.3f})")
plt.grid(True, alpha=0.3)

output_img = "preprocessing/100-1000_training/frequency_assumption/result_entropy_char_level.png"
plt.savefig(output_img)
print(f"\n📈 Graph saved to: {output_img}")

