# ==========================================
# check the first assumption: Higher frequency characters have lower entropy
# just for the correct trials (3 runs)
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
MODEL_DIR = "models/100-1000_training"
OUTPUT_DIR = "models/100-1000_training/frequency_assumption/correct_trials"

RUNS = ['run1', 'run2', 'run3']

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
# 3. LOAD DATA DICTIONARY
# ==========================================
with open(DICT_PATH, "rb") as f:
    data_dict = pickle.load(f)


# ==========================================
# 4. LOAD model checkpoint, calculate ENTROPY for all characters, calculate correlation with char_frequency, and plot
# just for the correct trials, repeat for all 3 runs
# ==========================================
all_results = [] # save all runs' results

for run_name in RUNS:
    model_path = os.path.join(MODEL_DIR, f"weighted_sample_model_{run_name}.pth")
    print(f"\n--- Processing {run_name} ({model_path}) ---")
    
    if not os.path.exists(model_path):
        print(f"❌ Missing {model_path}, skipping.")
        continue
    
    # A. Load Model Checkpoint
    checkpoint = torch.load(model_path)
    char_to_id = checkpoint['char_to_id']
    hidden_dim = checkpoint['hidden_dim']
    char_freq_map = checkpoint['char_freq_map']  # <--- CRITICAL: Get True Char Freqs
    print(f"✅ Vocabulary loaded: {len(char_to_id)} characters.")
    print(f"✅ Frequency Data loaded for {len(char_freq_map)} characters.")

    # B. initialize the Model Structure
    model = SimpleCharacterModel(1536, hidden_dim, len(char_to_id))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval() # Important: Switch to Eval mode

    # C. run predictions on all characters and calculate ENTROPY
    results = [] # store results for this run
    
    # --- [NEW] Counters for Accuracy ---
    total_count = 0
    correct_count = 0
    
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
                # Get Embeddings
                info = data_dict[word][char]
                if 'meaning_embedding' in info:
                    m = torch.from_numpy(info['meaning_embedding']).unsqueeze(0).float()
                    p = torch.from_numpy(info['pinyin_embedding']).unsqueeze(0).float()
                    # calculate logits and entropy
                    logits = model(p, m)

                    # --- [NEW] Check Correctness ---
                    pred_id = torch.argmax(logits, dim=1).item()
                    total_count += 1
                    
                    # --- [NEW] Only proceed if Correct ---
                    if pred_id == c_id:
                        correct_count += 1
                        # calculate entropy only for correct trials
                        entropy = calculate_entropy(logits)
                        # store character, log frequency, entropy
                        results.append({
                            "Character": char,  # USE TRUE CHARACTER FREQUENCY HERE
                            "LogFreq": np.log(true_freq + 1), 
                            "Entropy": entropy
                        })
    # --- [NEW] Print Accuracy ---
    acc = correct_count / total_count if total_count > 0 else 0
    print(f"   Accuracy: {acc:.2%} ({correct_count}/{total_count}) - Keeping {correct_count} trials.")

    # D. Calculate Correlation
    df = pd.DataFrame(results)
    # average by character
    df_grouped = df.groupby('Character').agg({'LogFreq': 'mean', 'Entropy': 'mean'}).reset_index()
    # calculate correlation
    corr, p_val = pearsonr(df_grouped['LogFreq'], df_grouped['Entropy'])
    print(f"📊 {run_name} Correlation: {corr:.4f} (p={p_val:.2e})")
    if corr < 0:
        print("✅ SUCCESS: Negative correlation found.")
    else:
        print("❓ NOTE: Correlation is weak/positive.")

    # E. save results for each run in all_results
    all_results.append(df_grouped)

    # F. Plot for this run
    plt.figure(figsize=(8, 6))
    plt.scatter(df_grouped['LogFreq'], df_grouped['Entropy'], alpha=0.4, s=15, c='blue')
    plt.title(
            f"{run_name} (Correct Only): Freq vs Entropy (r={corr:.3f}, p={p_val:.2e})\n"
            f"Accuracy: {acc:.2%} ({correct_count}/{total_count})"
        )    
    plt.xlabel("Log Frequency")
    plt.ylabel("Entropy")
    plt.grid(True, alpha=0.3)
    save_path = os.path.join(OUTPUT_DIR, f"result_entropy_char_correct_{run_name}.png") # save plot
    plt.savefig(save_path)
    plt.close() # close plot to save memory
    print(f"   Saved plot to {save_path}")
