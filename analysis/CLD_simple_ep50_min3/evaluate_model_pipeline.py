import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import json
import pandas as pd
import numpy as np
import os
import sys
import math

# ==========================================
# 1. CONFIGURATION 
# ==========================================
# --- [A] File Paths  ---
# dictionary files store all words and characters (JSON)
JSON_DICT_FILE = "preprocessing/CLD_dicts_embedding/word_centric_dict.json" 
# pre-trained embedding files (PT)
MEANING_FILE = "preprocessing/CLD_dicts_embedding/word_meaning_embeddings.pt"
PINYIN_FILE = "preprocessing/CLD_dicts_embedding/word_pinyin_embeddings.pt"
# pre-trained model checkpoint (PTH)
MODEL_CHECKPOINT_PATH = "models/CLD_after_pipeline_20260118/mp2cnet_CLD.pth"
# output evaluation report path (CSV)
OUTPUT_PATH = "analysis/CLD_after_pipeline_20260118/evaluation_report_CLD.csv"

# --- [B] Model Hyperparameters (consistent with training) ---
INPUT_DIM = 1536   # 768 (Meaning) + 768 (Pinyin)
HIDDEN_DIM = 1024  # Hidden Size

# --- [C] Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ==========================================
# 2. MODEL and DATASET DEFINITIONS 
# ==========================================
# model definition, copy the same as training pipeline
class MP2CNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()

        # layer 1: concatenate meaning and pinyin embeddings
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)  # dropout for regularization

        # layer 2: hidden layer
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, meaning, pinyin):
        # Concatenate: meaning and pinyin embeddings
        x = torch.cat([meaning, pinyin], dim=1)
        
        # feedforward layers
        x = self.layer1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.layer2(x)
        x = self.relu(x)

        # Output layer        
        logits = self.output_layer(x)
        return logits

class CharacterEvalDataset(Dataset):
    def __init__(self, JSON_DICT_FILE, MEANING_FILE, PINYIN_FILE):
        print(f"   Loading dictionary from {JSON_DICT_FILE}...")
        with open(JSON_DICT_FILE, 'r', encoding='utf-8') as f:
            self.meta_data = json.load(f)
        
        print(f"   Loading embeddings...")
        self.meaning_data = torch.load(MEANING_FILE, map_location='cpu')
        self.pinyin_data = torch.load(PINYIN_FILE, map_location='cpu')
        
        self.sample_list = []       
        self.unique_chars = set()   
        
        # 1. Prepare samples list
        for word, info in self.meta_data.items():
            if word not in self.meaning_data or word not in self.pinyin_data:
                continue

            raw_freq = info.get('frequency', 0.0) 

            for char_info in info['characters']:
                target_char = char_info['char']
                pos = char_info['position']

                self.sample_list.append({
                    'parent_word': word,      
                    'char_text': target_char, 
                    'vec_index': pos,
                    'word_freq': raw_freq
                })
                self.unique_chars.add(target_char) 

        # 2. character to ID mapping
        self.char_to_id = {c: i for i, c in enumerate(sorted(self.unique_chars))}
        self.id_to_char = {i: c for c, i in self.char_to_id.items()}
        
        print(f"   - Total Evaluation Samples: {len(self.sample_list)}")
        print(f"   - Unique Characters (Classes): {len(self.char_to_id)}")

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        sample = self.sample_list[idx]
        word = sample['parent_word']
        pos = sample['vec_index']
        char = sample['char_text']

        # Meaning and Pinyin embeddings
        meaning_vec = self.meaning_data[word]['characters'][pos]['meaning_embedding']
        pinyin_vec = self.pinyin_data[word]['characters'][pos]['pinyin_embedding']

        label_id = self.char_to_id[char]

        return meaning_vec.float(), pinyin_vec.float(), torch.tensor(label_id, dtype=torch.long), idx

# ==========================================
# 3. EVALUATION PIPELINE
# ==========================================

def get_rank_of_target(logits, target_id):
    """
    Helper function: calculates the rank of the correct character 
    among all predictions (1 = Top 1, best possible rank).
    """
    # Sort logits in descending order (highest score first)
    sorted_indices = torch.argsort(logits, descending=True)
    # Find where the target_id is located in the sorted list
    # .item() converts tensor to integer, +1 makes it 1-based index
    rank = (sorted_indices == target_id).nonzero(as_tuple=True)[0].item() + 1
    return rank

def main():
    print("\n--- Starting Evaluation Pipeline ---")
    
    # 1. Load Dataset
    # This prepares the data list but does NOT apply expansion
    dataset = CharacterEvalDataset(JSON_DICT_FILE, MEANING_FILE, PINYIN_FILE)
    
    # 2. Initialize Model Structure
    output_dim = len(dataset.char_to_id)
    # We initialize the empty shell first
    model = MP2CNet(INPUT_DIM, HIDDEN_DIM, output_dim).to(device)
    
    # 3. Load Checkpoint (Inject Weights)
    print(f"Loading model weights from {MODEL_CHECKPOINT_PATH}...")
    if os.path.exists(MODEL_CHECKPOINT_PATH):
        checkpoint = torch.load(MODEL_CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print("✅ Model weights loaded successfully.")
    else:
        print(f"❌ Error: Checkpoint file not found at {MODEL_CHECKPOINT_PATH}")
        return

    # 4. Evaluation Loop
    model.eval() # 🔴 CRITICAL: Disables Dropout (deterministic mode)
    results = []
    
    print(f"🚀 Running inference on {len(dataset)} samples...")
    
    with torch.no_grad():   # No gradients needed for evaluation
        for i in range(len(dataset)):
            # Retrieve data directly using the dataset index
            m_vec, p_vec, label, idx = dataset[i]
            
            # Add batch dimension: [768] -> [1, 768]
            m_vec = m_vec.unsqueeze(0).to(device)
            p_vec = p_vec.unsqueeze(0).to(device)
            target_id = label.item()
            
            # Forward Pass
            logits = model(m_vec, p_vec) # Shape: [1, num_classes]
            
            # --- Analysis Logic ---
            
            # A. Calculate Probabilities (Softmax) and entropy
            # Logits are raw scores; Softmax converts them to 0-1 probabilities
            probs = torch.softmax(logits, dim=1)
            log_probs = torch.log(probs + 1e-9)
            entropy = -torch.sum(probs * log_probs, dim=1).item()
            
            # B. Get Top 2 Predictions
            # values=scores, indices=character_ids
            topk_probs, topk_indices = torch.topk(probs, k=2, dim=1)
            topk_logits, _ = torch.topk(logits, k=2, dim=1)
            
            top1_id = topk_indices[0][0].item()
            top2_id = topk_indices[0][1].item()
            
            top1_logit = topk_logits[0][0].item()
            top2_logit = topk_logits[0][1].item()

            top1_prob = topk_probs[0][0].item()
            top2_prob = topk_probs[0][1].item()
            
            # C. Calculate Metrics
            logit_gap = top1_logit - top2_logit
            prob_gap = top1_prob - top2_prob
            is_correct = (top1_id == target_id)
            
            # D. Get Target Rank (Only needed if wrong, but good to have always)
            # If is_correct is True, rank is automatically 1.
            target_rank = 1
            if not is_correct:
                target_rank = get_rank_of_target(logits[0], target_id)
            
            # E. Retrieve Meta-data (Words & Characters)
            sample_info = dataset.sample_list[idx]
            context_word = sample_info['parent_word']
            word_freq = sample_info['word_freq']
            
            target_char = dataset.id_to_char[target_id]
            top1_char = dataset.id_to_char[top1_id]
            top2_char = dataset.id_to_char[top2_id]
            
            # F. Pack into Result Dictionary
            results.append({
                "Context Word": context_word,
                "Target Char": target_char,
                "Frequency": word_freq,
                "Is Correct": is_correct,           
                "Target Rank": target_rank,         
                "Top1 Char": top1_char,
                "Top2 Char": top2_char,
                "Entropy": round(entropy, 4),
                "Top1 Logit": round(top1_logit, 4),
                "Top2 Logit": round(top2_logit, 4),
                "Logit Gap": round(logit_gap, 4),
                "Top1 Prob": round(top1_prob, 4), # Confidence
                "Top2 Prob": round(top2_prob, 4),
                "Prob Gap": round(prob_gap, 4),
            })
            
            # Progress bar simulation
            if (i + 1) % 500 == 0:
                print(f"   Processed {i + 1}/{len(dataset)} samples...")

    # 5. Save Report
    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_PATH, index=False, encoding='utf-8-sig') # sig handles Chinese chars
    
    # 6. Print Summary
    accuracy = df['Is Correct'].mean()
    avg_entropy = df['Entropy'].mean()
    print("\n" + "="*30)
    print("📊 EVALUATION SUMMARY")
    print("="*30)
    print(f"Total Samples: {len(df)}")
    print(f"Overall Accuracy: {accuracy:.2%}")
    print(f"Average Entropy: {avg_entropy:.4f}")
    print(f"Report saved to: {OUTPUT_PATH}")
    print("="*30)

if __name__ == "__main__":
    main()