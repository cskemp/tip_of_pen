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
MODEL_PATH = "preprocessing/100-1000_training/weighted_sample_model.pth"
OUTPUT_CSV = "preprocessing/100-1000_training/interference_assumption/model_top2predictions_report.csv"

# ==========================================
# 2. DEFINE MODEL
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
# 3. MAIN EXPORT SCRIPT
# ==========================================
print("--- Generating Full Prediction Report ---")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("❌ Model missing.")

# 1. LOAD CHECKPOINT
print(f"Loading checkpoint from {MODEL_PATH}...")
checkpoint = torch.load(MODEL_PATH)
char_to_id = checkpoint['char_to_id']
hidden_dim = checkpoint['hidden_dim']
# Create Reverse Map (ID -> Character) so we can translate the model's output
id_to_char = {i: c for c, i in char_to_id.items()}

print(f"✅ Vocabulary loaded: {len(char_to_id)} characters.")

# 2. BUILD MODEL
model = SimpleCharacterModel(1536, hidden_dim, len(char_to_id))
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 3. LOAD DATA
with open(DICT_PATH, "rb") as f:
    data_dict = pickle.load(f)

with open(DICT_PATH, "rb") as f:
    data_dict = pickle.load(f)

# ---------------------------------------------------------
# NEW STEP: BUILD PINYIN LOOKUP MAP
# ---------------------------------------------------------
# We scan the dataset to find the most common pinyin for every character
print("Building Pinyin Lookup Map...")
pinyin_counts = {} # { char: {pinyin: count} }

for word in data_dict:
    for char in data_dict[word]:
        info = data_dict[word][char]
        if 'pinyin' in info:
            py = info['pinyin']
            if char not in pinyin_counts:
                pinyin_counts[char] = {}
            # Count how often this char uses this pinyin
            pinyin_counts[char][py] = pinyin_counts[char].get(py, 0) + 1

# Create the final map (Character -> Most Frequent Pinyin)
char_to_pinyin_map = {}
for char, counts in pinyin_counts.items():
    # Sort by count descending and pick the top one
    most_common_pinyin = sorted(counts.items(), key=lambda x: x[1], reverse=True)[0][0]
    char_to_pinyin_map[char] = most_common_pinyin

print(f"✅ Learned Pinyin for {len(char_to_pinyin_map)} characters.")


# 4. RUN PREDICTIONS
report_data = []
print("Scanning dataset...")

with torch.no_grad():
    for word in data_dict:
        for char in data_dict[word]:
            # Skip if char not in vocab
            if char not in char_to_id: continue
            
            info = data_dict[word][char]
            
            if 'meaning_embedding' in info:
                # Prepare Inputs
                m = torch.from_numpy(info['meaning_embedding']).unsqueeze(0).float()
                p = torch.from_numpy(info['pinyin_embedding']).unsqueeze(0).float()
                
                # Get Logits
                logits = model(p, m)[0] 
                
                # --- EXTRACT TOP 2 PREDICTIONS ---
                top_scores, top_indices = torch.topk(logits, k=2)
                
                first_id = top_indices[0].item()
                second_id = top_indices[1].item()
                
                first_guess = id_to_char[first_id]
                second_guess = id_to_char[second_id]
                
                # NEW: Get Pinyin for the guesses
                first_guess_py = char_to_pinyin_map.get(first_guess, "N/A")
                second_guess_py = char_to_pinyin_map.get(second_guess, "N/A")
                
                first_logit = top_scores[0].item()
                second_logit = top_scores[1].item()
                
                # Calculate "Confidence Gap"
                gap = first_logit - second_logit
                
                # Store Data
                report_data.append({
                    "Target Character": char,
                    "Source Word": word,
                    "Target Pinyin": info.get('pinyin', 'N/A'), # Renamed for clarity
                    
                    "First Guess": first_guess,
                    "First Guess Pinyin": first_guess_py, # <--- NEW
                    "First Logit": f"{first_logit:.2f}",
                    
                    "Second Guess": second_guess,
                    "Second Guess Pinyin": second_guess_py, # <--- NEW
                    "Second Logit": f"{second_logit:.2f}",
                    
                    "Score Gap": f"{gap:.2f}",
                    "Correct?": (char == first_guess)
                })

# ==========================================
# 5. SAVE TO CSV
# ==========================================
df = pd.DataFrame(report_data)

# Reorder columns nicely
cols = [
    "Target Character", "Source Word", "Target Pinyin", 
    "First Guess", "First Guess Pinyin", "First Logit", 
    "Second Guess", "Second Guess Pinyin", "Second Logit", 
    "Score Gap", "Correct?"
]
df = df[cols]

df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')

print("\n" + "="*30)
print(f"✅ Success! Report saved to: {OUTPUT_CSV}")
print(f"Total Rows: {len(df)}")
print("="*30)

# Preview
print("\n--- Preview (Top 5 Rows) ---")
print(df.head())

# Quick Analysis of Interference
print("\n--- Quick Stats ---")
correct_count = df['Correct?'].sum()
print(f"Accuracy: {correct_count}/{len(df)} ({correct_count/len(df)*100:.1f}%)")

# Check for "Close Calls" (where gap is small, < 2.0)
close_calls = df[df['Score Gap'].astype(float) < 2.0]
print(f"Close Calls (Gap < 2.0): {len(close_calls)} words")
if not close_calls.empty:
    print("Example of a Close Call:")
    print(close_calls.iloc[0][['Target Character', 'Second Guess', 'Score Gap']])