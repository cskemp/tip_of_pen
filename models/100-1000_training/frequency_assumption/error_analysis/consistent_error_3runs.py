import torch
import torch.nn as nn
import pickle
import pandas as pd
import numpy as np
import os

# ==========================================
# 1. CONFIGURATION
# ==========================================
DICT_PATH = "preprocessing/100-1000_training/stratified_1000_dict_meaningandpinyin.pkl"
MODEL_DIR = "models/100-1000_training"
OUTPUT_DIR = "models/100-1000_training/frequency_assumption/error_analysis" 

RUNS = ['run1', 'run2', 'run3']

# Create output directory if not exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("--- Starting Comprehensive Prediction Analysis ---")

# ==========================================
# 2. DEFINE MODEL CLASS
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

# ==========================================
# 3. LOAD DATA
# ==========================================
print(f"Loading dictionary from {DICT_PATH}...")
with open(DICT_PATH, "rb") as f:
    data_dict = pickle.load(f)

# all_trial_data list to store EVERY prediction from ALL runs
# Structure: [ {Run, Char, Top1, Top2, Gap, Correct?}, ... ]
all_trial_data = []

# ==========================================
# 4. DATA COLLECTION LOOP (Collect All First)
# ==========================================
for run_name in RUNS:
    model_path = os.path.join(MODEL_DIR, f"weighted_sample_model_{run_name}.pth")
    print(f"\n--- Collecting data from {run_name} ---")
    
    if not os.path.exists(model_path):
        print(f"❌ Missing {model_path}, skipping.")
        continue
    
    # Load Checkpoint
    checkpoint = torch.load(model_path)
    char_to_id = checkpoint['char_to_id']
    id_to_char = {v: k for k, v in char_to_id.items()} 
    char_freq_map = checkpoint['char_freq_map']
    
    # Initialize Model
    model = SimpleCharacterModel(1536, checkpoint['hidden_dim'], len(char_to_id))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    with torch.no_grad():
        for word in data_dict:
            for char in data_dict[word]:
                if char not in char_to_id: continue
                
                c_id = char_to_id[char]
                true_freq = char_freq_map.get(c_id, 0)
                
                info = data_dict[word][char]
                if 'meaning_embedding' in info:
                    m = torch.from_numpy(info['meaning_embedding']).unsqueeze(0).float()
                    p = torch.from_numpy(info['pinyin_embedding']).unsqueeze(0).float()
                    
                    logits = model(p, m)
                    
                    # --- Extract Top 2 Predictions ---
                    # values = scores (logits), indices = character IDs
                    top2 = torch.topk(logits, k=2, dim=1)
                    
                    # Top 1 details
                    top1_id = top2.indices[0][0].item()
                    top1_score = top2.values[0][0].item()
                    top1_char = id_to_char[top1_id]
                    
                    # Top 2 details
                    top2_id = top2.indices[0][1].item()
                    top2_score = top2.values[0][1].item()
                    top2_char = id_to_char[top2_id]
                    
                    # Calculate Logic Gap (Confidence)
                    gap = top1_score - top2_score
                    
                    # Determine Correctness
                    is_correct = (top1_id == c_id)
                    
                    # Append to Master List
                    all_trial_data.append({
                        "Run": run_name,
                        "Character": char,
                        "True_Freq": true_freq,
                        "LogFreq": np.log(true_freq + 1),
                        "Is_Correct": is_correct,
                        "Logit_Gap": gap,
                        "Top1_Char": top1_char,
                        "Top1_Score": top1_score,
                        "Top2_Char": top2_char,
                        "Top2_Score": top2_score
                    })

print(f"\n✅ Data collection complete. Total records: {len(all_trial_data)}")

# ==========================================
# 5. ANALYSIS: FILTERING & EXPORTING
# ==========================================
df_all_trial = pd.DataFrame(all_trial_data)
df_all_trial.to_csv(os.path.join(OUTPUT_DIR, "all_trials_detailed.csv"), index=False)


# --- CATEGORY A: CONSISTENT ERRORS (Wrong in ALL 3 runs) ---
print("\n--- extracting Consistent Errors (Category A) ---")

# Group by Character and check if ALL runs were Incorrect (Is_Correct sum should be 0)
consistent_errors = df_all_trial.groupby('Character').filter(lambda x: (x['Is_Correct'] == False).all())

if not consistent_errors.empty:
    # Aggregating for a summary view (Mean Gap, etc.)
    # We take the 'first' run's Top1/Top2 just for display, or we can list all.
    # Here, let's pivot to a wide format for clearer manual inspection
    
    # Logic: For each character, calculate Mean Gap across 3 runs
    summary_errors = consistent_errors.groupby('Character').agg({
        'Logit_Gap': 'mean',
        'True_Freq': 'mean',
        'Top1_Char': list, # Store predictions as a list [pred_run1, pred_run2, pred_run3]
        'Top2_Char': list
    }).reset_index()
    
    # Sort by Gap Descending (High Gap = Confidently Wrong)
    summary_errors = summary_errors.sort_values(by='Logit_Gap', ascending=False)
    
    # Save to CSV
    path_a = os.path.join(OUTPUT_DIR, "category_A_consistent_errors.csv")
    summary_errors.to_csv(path_a, index=False)
    print(f"✅ Found {len(summary_errors)} consistent errors. Saved to {path_a}")
    print("   Top 3 Confidently Wrong Cases:")
    print(summary_errors.head(3))
else:
    print("🎉 No consistent errors found.")


# --- CATEGORY B: VULNERABLE CORRECTS (Correct in ALL 3 runs but LOW Gap) ---
print("\n--- extracting Vulnerable Corrects (Category B) ---")

# Group by Character and check if ALL runs were Correct
correct_trials = df_all_trial[df_all_trial['Is_Correct'] == True]

if not correct_trials.empty:
    # Aggregate to find the Mean Gap across 3 runs
    summary_corrects = correct_trials.groupby('Character').agg({
        'True_Freq': 'mean',
        'LogFreq': 'mean',
        'Logit_Gap': 'mean',  # <--- CRITICAL: Smaller gap = More vulnerable
        'Top2_Char': list     # We want to see who the "runner-up" was (potential interference)
    }).reset_index()
    
    # Sort by Gap ASCENDING (Small Gap first = Most Hesitant/Vulnerable)
    summary_corrects = summary_corrects.sort_values(by='Logit_Gap', ascending=True)
    
    # Save vulnerable ones (or all)
    path_b = os.path.join(OUTPUT_DIR, "category_B_vulnerable_corrects.csv")
    summary_corrects.to_csv(path_b, index=False)
    
    print(f"✅ Found {len(summary_corrects)} consistent corrects.")
    print(f"   Saved sorted list to {path_b}")
    print("   Top 5 Most Vulnerable Correct Trials (Smallest Gap):")
    print(summary_corrects.head(5))
else:
    print("⚠️ No corrects found? (Unlikely)")

print("\n🎉 Analysis Scripts Finished!")