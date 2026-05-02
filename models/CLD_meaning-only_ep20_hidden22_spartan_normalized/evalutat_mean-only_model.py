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
# --- [A] Model type: "full", "meaning", or "sound" ---
MODEL_TYPE = "meaning"  # <-- CHANGE THIS for each ablation run

# --- [B] Model Hyperparameters (consistent with training) ---
INPUT_DIM = 1536 if MODEL_TYPE == "full" else 768
HIDDEN_DIM = 22  # For ablation; use full list for grid search
EPOCHS_TO_EVAL = range(1, 21)  # Epochs to evaluate

# --- [C] File Paths  ---
JSON_DICT_FILE = "data/processed/word_centric_dict.json" 
MEANING_FILE = "data/embeddings/word_meaning_embeddings.pt"
PINYIN_FILE = "data/embeddings/word_pinyin_embeddings.pt"

# --- Paths: use MODEL_TYPE to find the right checkpoints ---
checkpoint_dir = f"models/CLD_{MODEL_TYPE}-only_ep20_hidden{HIDDEN_DIM}_spartan_normalized"
checkpoint_template = f"checkpoint_{MODEL_TYPE}_ep{{epoch}}.pth"
output_csv = f"models/checkpoint/evaluation_CLD_{MODEL_TYPE}-only_ep20_hidden{HIDDEN_DIM}.csv"

# --- [D] Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print(f"Model type: {MODEL_TYPE} | Input dim: {INPUT_DIM}")

# ==========================================
# 2. MODEL and DATASET DEFINITIONS 
# ==========================================
class MP2CNet(nn.Module):
    """Full model: meaning + pinyin -> character."""
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, meaning, pinyin):
        x = torch.cat([meaning, pinyin], dim=1)
        x = self.dropout(self.relu(self.layer1(x)))
        x = self.relu(self.layer2(x))
        return self.output_layer(x)


class M2CNet(nn.Module):
    """Ablation: meaning only -> character."""
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, num_classes)

    def forward(self, meaning):
        x = self.dropout(self.relu(self.layer1(meaning)))
        x = self.relu(self.layer2(x))
        return self.output_layer(x)


class P2CNet(nn.Module):
    """Ablation: pinyin/sound only -> character."""
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, num_classes)

    def forward(self, pinyin):
        x = self.dropout(self.relu(self.layer1(pinyin)))
        x = self.relu(self.layer2(x))
        return self.output_layer(x)


def create_model(model_type, input_dim, hidden_dim, num_classes):
    """Factory function to create the right model."""
    if model_type == "full":
        return MP2CNet(input_dim, hidden_dim, num_classes)
    elif model_type == "meaning":
        return M2CNet(input_dim, hidden_dim, num_classes)
    elif model_type == "sound":
        return P2CNet(input_dim, hidden_dim, num_classes)
    else:
        raise ValueError(f"Unknown MODEL_TYPE: {model_type}")


class CharacterEvalDataset(Dataset):
    def __init__(self, JSON_DICT_FILE, MEANING_FILE, PINYIN_FILE):
        print(f"   Loading dictionary from {JSON_DICT_FILE}...")
        with open(JSON_DICT_FILE, 'r', encoding='utf-8') as f:
            self.meta_data = json.load(f)
        
        print(f"   Loading embeddings...")
        self.meaning_data = torch.load(MEANING_FILE, map_location='cpu',weights_only=False)
        self.pinyin_data = torch.load(PINYIN_FILE, map_location='cpu',weights_only=False)
        
        # --- Normalize pinyin embeddings to match meaning scale ---
        meaning_norms = []
        pinyin_norms = []
        for word in self.meaning_data:
            if word not in self.pinyin_data:
                continue
            for char_info in self.meaning_data[word]["characters"]:
                meaning_norms.append(torch.norm(char_info["meaning_embedding"]).item())
            for char_info in self.pinyin_data[word]["characters"]:
                pinyin_norms.append(torch.norm(char_info["pinyin_embedding"]).item())

        avg_meaning_norm = np.mean(meaning_norms)
        avg_pinyin_norm = np.mean(pinyin_norms)
        self.scale_K = avg_meaning_norm / avg_pinyin_norm
        print(f"   - Scale factor K: {self.scale_K:.4f}")

        for word in self.pinyin_data:
            for char_info in self.pinyin_data[word]["characters"]:
                char_info["pinyin_embedding"] = char_info["pinyin_embedding"] * self.scale_K
        print(f"   ✓ Pinyin embeddings scaled by K={self.scale_K:.4f}")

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
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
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
            p_vec = p_vec.unsqueeze(0).to(device)
            target_id = label.item()
            
            # --- Forward pass: branch by model type ---
            if MODEL_TYPE == "full":
                logits = model(m_vec, p_vec)
            elif MODEL_TYPE == "meaning":
                logits = model(m_vec)
            elif MODEL_TYPE == "sound":
                logits = model(p_vec)

            probs = torch.softmax(logits, dim=1)
            
            # Metrics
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
# 4. MAIN LOOP (collect results and save CSV)
# ==========================================
def main():    
    print("📦 Initializing Dataset (Loading once)...")
    dataset = CharacterEvalDataset(JSON_DICT_FILE, MEANING_FILE, PINYIN_FILE)
    output_dim = len(dataset.char_to_id)

    print(f"\n🔄 Evaluating {MODEL_TYPE} model, hidden_dim = {HIDDEN_DIM}")

    # --- Create the right model architecture ---
    model = create_model(MODEL_TYPE, INPUT_DIM, HIDDEN_DIM, output_dim).to(device)

    all_epochs_results = []

    for epoch in EPOCHS_TO_EVAL:
        ckpt_filename = checkpoint_template.format(epoch=epoch)
        ckpt_path = os.path.join(checkpoint_dir, ckpt_filename)
        epoch_results = evaluate_single_epoch(model, dataset, epoch, ckpt_path)
        all_epochs_results.extend(epoch_results)
        print(f"✅ Epoch {epoch} completed. Added {len(epoch_results)} rows.")

    if not os.path.exists(os.path.dirname(output_csv)):
        os.makedirs(os.path.dirname(output_csv))
    df = pd.DataFrame(all_epochs_results)
    df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print(f"💾 Saved: {output_csv} ({len(df)} rows)")

if __name__ == "__main__":
    main()