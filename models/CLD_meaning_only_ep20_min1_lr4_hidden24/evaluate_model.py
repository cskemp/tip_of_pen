import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import json
import pandas as pd
import numpy as np
import os
from tqdm import tqdm
import sys
import math

# ==========================================
# 1. CONFIGURATION 
# ==========================================
# --- [A] File Paths  ---
JSON_DICT_FILE = "preprocessing/CLD_dicts_embedding/word_centric_dict.json" 
MEANING_FILE = "preprocessing/CLD_dicts_embedding/word_meaning_embeddings.pt"
PINYIN_FILE = "preprocessing/CLD_dicts_embedding/word_pinyin_embeddings.pt"

# ABLATION: meaning-only model checkpoint
CHECKPOINT_DIR = "models/CLD_meaning_only_ep20_min1_lr4_hidden24"
CHECKPOINT_TEMPLATE = "CLD_meaning_only_ep{epoch}_min1_hidden24.pth"

OUTPUT_CSV_FILE = "result/evaluation_CLD_meaning_only_ep20_min1_lr4_hidden24.csv"

# --- [B] Model Hyperparameters (consistent with training) ---
INPUT_DIM = 768    # ABLATION: meaning only (not 1536)
HIDDEN_DIM = 24
EPOCHS_TO_EVAL = range(1, 21)

# --- [C] Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ==========================================
# 2. MODEL and DATASET DEFINITIONS 
# ==========================================
# ABLATION: Meaning-only model (M2CNet)
class M2CNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()

        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, meaning):
        # ABLATION: only meaning embedding, no concatenation
        x = meaning
        
        x = self.layer1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.layer2(x)
        x = self.relu(x)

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

        meaning_vec = self.meaning_data[word]['characters'][pos]['meaning_embedding']
        pinyin_vec = self.pinyin_data[word]['characters'][pos]['pinyin_embedding']

        label_id = self.char_to_id[char]

        return meaning_vec.float(), pinyin_vec.float(), torch.tensor(label_id, dtype=torch.long), idx

def get_rank_of_target(logits, target_id):
    sorted_indices = torch.argsort(logits, descending=True)
    rank = (sorted_indices == target_id).nonzero(as_tuple=True)[0].item() + 1
    return rank

# ==========================================
# 3. EVALUATION PIPELINE
# ==========================================
def evaluate_single_epoch(model, dataset, epoch, checkpoint_path):
    print(f"\n--- [Epoch {epoch}] Evaluation Start ---")
    
    if os.path.exists(checkpoint_path):
        print(f"📥 Loading weights: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        print(f"❌ Error: Checkpoint not found at {checkpoint_path}")
        return []

    model.eval()
    results = []
    
    with torch.no_grad():
        for i in tqdm(range(len(dataset)), desc=f"Ep{epoch} Infer"):
            m_vec, p_vec, label, idx = dataset[i]
            
            m_vec = m_vec.unsqueeze(0).to(device)
            # ABLATION: p_vec loaded but not used
            target_id = label.item()
            
            # ABLATION: only meaning input
            logits = model(m_vec)
            probs = torch.softmax(logits, dim=1)
            
            log_probs = torch.log(probs + 1e-9)
            entropy = -torch.sum(probs * log_probs, dim=1).item()
            
            topk_probs, topk_indices = torch.topk(probs, k=2, dim=1)
            topk_logits, _ = torch.topk(logits, k=2, dim=1)
            
            top1_id = topk_indices[0][0].item()
            top2_id = topk_indices[0][1].item()
            
            is_correct = (top1_id == target_id)
            target_rank = 1 if is_correct else get_rank_of_target(logits[0], target_id)
            
            sample_info = dataset.sample_list[idx]
            
            results.append({
                "Epoch": epoch,
                "Context Word": sample_info['parent_word'],
                "Target Char": dataset.id_to_char[target_id],
                "Frequency": sample_info['word_freq'],
                "Is Correct": is_correct,           
                "Target Rank": target_rank,         
                "Top1 Char": dataset.id_to_char[top1_id],
                "Top2 Char": dataset.id_to_char[top2_id],
                "Entropy": round(entropy, 4),
                "Top1 Logit": round(topk_logits[0][0].item(), 4),
                "Top2 Logit": round(topk_logits[0][1].item(), 4),
                "Logit Gap": round(topk_logits[0][0].item() - topk_logits[0][1].item(), 4),
                "Top1 Prob": round(topk_probs[0][0].item(), 4),
                "Top2 Prob": round(topk_probs[0][1].item(), 4),
                "Prob Gap": round(topk_probs[0][0].item() - topk_probs[0][1].item(), 4),
            })
            
    return results

# ==========================================
# 4. MAIN LOOP
# ==========================================
def main():    
    print("📦 Initializing Dataset (Loading once)...")
    dataset = CharacterEvalDataset(JSON_DICT_FILE, MEANING_FILE, PINYIN_FILE)
    
    output_dim = len(dataset.char_to_id)
    model = M2CNet(INPUT_DIM, HIDDEN_DIM, output_dim).to(device)
    
    all_epochs_results = []
    
    print(f"\n🚀 Starting Evaluation for MEANING-ONLY Model, Epochs: {EPOCHS_TO_EVAL}")
    
    for epoch in EPOCHS_TO_EVAL:
        ckpt_filename = CHECKPOINT_TEMPLATE.format(epoch=epoch)
        ckpt_path = os.path.join(CHECKPOINT_DIR, ckpt_filename)
        
        epoch_results = evaluate_single_epoch(model, dataset, epoch, ckpt_path)
        all_epochs_results.extend(epoch_results)
        print(f"✅ Epoch {epoch} completed. Added {len(epoch_results)} rows.")

    print("\n💾 Saving consolidated report...")
    if not os.path.exists(os.path.dirname(OUTPUT_CSV_FILE)):
        os.makedirs(os.path.dirname(OUTPUT_CSV_FILE))

    df = pd.DataFrame(all_epochs_results)
    df.to_csv(OUTPUT_CSV_FILE, index=False, encoding='utf-8-sig')
    
    print("="*30)
    print("📊 FINAL SUMMARY (MEANING-ONLY)")
    print(f"Total Rows: {len(df)}")
    print(f"Saved to: {OUTPUT_CSV_FILE}")
    print("="*30)

if __name__ == "__main__":
    main()