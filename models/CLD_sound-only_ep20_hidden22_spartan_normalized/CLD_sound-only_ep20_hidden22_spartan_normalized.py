"""
train_model.py
==============
Train MP2CNet and ablation variants on the CLD corpus.

Three model types controlled by MODEL_TYPE config:
  - "full":    meaning + pinyin -> character (MP2CNet, input_dim=1536)
  - "meaning": meaning only -> character    (M2CNet,  input_dim=768)
  - "sound":   pinyin only -> character     (P2CNet,  input_dim=768)

All three use identical architecture (2 hidden layers, same hyperparameters),
dataset, and frequency-weighted sampling. Only the input differs.

Usage:
    # Change MODEL_TYPE in config section, then run:
    python models/train_model.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset
import numpy as np
import os
import random
import json
import math
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION
# ==========================================

# --- Model type: "full", "meaning", or "sound" ---
MODEL_TYPE = "sound"

# --- Platform ---
PLATFORM = "spartan"

if PLATFORM == "spartan":
    JSON_DICT_FILE = "/data/gpfs/projects/punim2845/word_centric_dict.json"
    MEANING_FILE   = "/data/gpfs/projects/punim2845/word_meaning_embeddings.pt"
    PINYIN_FILE    = "/data/gpfs/projects/punim2845/word_pinyin_embeddings.pt"
    OUTPUT_PATH    = f"/data/gpfs/projects/punim2845/CLD_sound-only_ep20_hidden22_spartan_normalized"
else:
    JSON_DICT_FILE = "data/processed/word_centric_dict.json"
    MEANING_FILE   = "data/embeddings/word_meaning_embeddings.pt"
    PINYIN_FILE    = "data/embeddings/word_pinyin_embeddings.pt"
    OUTPUT_PATH    = f"results/checkpoints/{MODEL_TYPE}"

# --- Training hyperparameters ---
EPOCHS         = 20
HIDDEN_DIM     = 22
LEARNING_RATE  = 0.0001
BATCH_SIZE     = 512
SEED           = 42

# --- Frequency-weighted sampling ---
ALPHA           = 0.75
MIN_OCCURRENCES = 1

# --- Derived from MODEL_TYPE ---
INPUT_DIM = 1536 if MODEL_TYPE == "full" else 768
CHECKPOINT_TEMPLATE = f"checkpoint_{MODEL_TYPE}_ep{{epoch}}.pth"

# --- Device ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 2. MODEL DEFINITIONS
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


# ==========================================
# 3. DATASET CLASS
# ==========================================
class CharacterTrainingDataset(Dataset):
    """Loads all samples. Returns both embeddings regardless of model type."""
    def __init__(self, dict_file, meaning_file, pinyin_file):
        with open(dict_file, "r", encoding="utf-8") as f:
            self.meta_data = json.load(f)
        self.meaning_data = torch.load(meaning_file, map_location="cpu")
        self.pinyin_data = torch.load(pinyin_file, map_location="cpu")

        # --- Normalize pinyin embeddings to match meaning embedding scale ---
        # Collect all embedding vectors to compute average norms
        meaning_norms = []
        pinyin_norms = []
        for word, info in self.meta_data.items():
            if word not in self.meaning_data or word not in self.pinyin_data:
                continue
            for char_info in info["characters"]:
                pos = char_info["position"]
                m_vec = self.meaning_data[word]["characters"][pos]["meaning_embedding"]
                p_vec = self.pinyin_data[word]["characters"][pos]["pinyin_embedding"]
                meaning_norms.append(torch.norm(m_vec.float()).item())
                pinyin_norms.append(torch.norm(p_vec.float()).item())
 
        avg_meaning_norm = np.mean(meaning_norms)
        avg_pinyin_norm = np.mean(pinyin_norms)
        K = avg_meaning_norm / avg_pinyin_norm  # scaling constant
 
        print(f"  Avg meaning norm: {avg_meaning_norm:.4f}")
        print(f"  Avg pinyin norm:  {avg_pinyin_norm:.4f}")
        print(f"  Scaling constant K: {K:.4f}")
 
        # Apply scaling to all pinyin embeddings
        for word in self.pinyin_data:
            for i in range(len(self.pinyin_data[word]["characters"])):
                self.pinyin_data[word]["characters"][i]["pinyin_embedding"] *= K
        # --- End normalization ---

        self.sample_list = []
        self.sample_weights = []
        self.unique_chars = set()

        for word, info in self.meta_data.items():
            if word not in self.meaning_data or word not in self.pinyin_data:
                continue
            smooth_freq = math.pow(info.get("frequency", 0.0001), ALPHA)
            for char_info in info["characters"]:
                self.sample_list.append({
                    "parent_word": word,
                    "char_text": char_info["char"],
                    "vec_index": char_info["position"],
                })
                self.sample_weights.append(smooth_freq)
                self.unique_chars.add(char_info["char"])

        self.char_to_id = {c: i for i, c in enumerate(sorted(self.unique_chars))}
        self.id_to_char = {i: c for c, i in self.char_to_id.items()}
        print(f"  Total samples: {len(self.sample_list)}")
        print(f"  Unique characters: {len(self.char_to_id)}")

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        s = self.sample_list[idx]
        word, pos, char = s["parent_word"], s["vec_index"], s["char_text"]
        meaning_vec = self.meaning_data[word]["characters"][pos]["meaning_embedding"]
        pinyin_vec = self.pinyin_data[word]["characters"][pos]["pinyin_embedding"]
        label_id = self.char_to_id[char]
        return meaning_vec.float(), pinyin_vec.float(), torch.tensor(label_id, dtype=torch.long)


# ==========================================
# 4. DETERMINISTIC EXPANSION
# ==========================================
def generate_deterministic_indices(dataset):
    weights = np.array(dataset.sample_weights)
    scaling_factor = MIN_OCCURRENCES / np.min(weights)
    counts = np.ceil(weights * scaling_factor).astype(int)
    expanded_indices = []
    for idx, count in enumerate(counts):
        expanded_indices.extend([idx] * count)
    print(f"  Expanded samples per epoch: {len(expanded_indices)}")
    random.shuffle(expanded_indices)
    return expanded_indices


# ==========================================
# 5. MAIN
# ==========================================
def main():
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    print(f"Model type: {MODEL_TYPE} | Input dim: {INPUT_DIM} | Device: {DEVICE}\n")

    dataset = CharacterTrainingDataset(JSON_DICT_FILE, MEANING_FILE, PINYIN_FILE)
    with open(os.path.join(OUTPUT_PATH, "char_to_id.json"), "w", encoding="utf-8") as f:
        json.dump(dataset.char_to_id, f, ensure_ascii=False, indent=2)

    expanded_indices = generate_deterministic_indices(dataset)
    model = create_model(MODEL_TYPE, INPUT_DIM, HIDDEN_DIM, len(dataset.char_to_id)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0.0
        random.shuffle(expanded_indices)
        num_batches = math.ceil(len(expanded_indices) / BATCH_SIZE)

        for i in tqdm(range(0, len(expanded_indices), BATCH_SIZE),
                      desc=f"Epoch {epoch+1}/{EPOCHS}", unit="batch", mininterval=30):
            batch_idx = expanded_indices[i:i + BATCH_SIZE]
            bm, bp, bl = [], [], []
            for idx in batch_idx:
                m, p, l = dataset[idx]
                bm.append(m); bp.append(p); bl.append(l)

            tm = torch.stack(bm).to(DEVICE)
            tp = torch.stack(bp).to(DEVICE)
            tl = torch.stack(bl).to(DEVICE)

            optimizer.zero_grad()
            if MODEL_TYPE == "full":    logits = model(tm, tp)
            elif MODEL_TYPE == "meaning": logits = model(tm)
            elif MODEL_TYPE == "sound":   logits = model(tp)

            loss = criterion(logits, tl)
            loss.backward(); optimizer.step()
            total_loss += loss.item()

        print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {total_loss / num_batches:.4f}")
        torch.save({
            "epoch": epoch + 1, "model_type": MODEL_TYPE,
            "model_state_dict": model.state_dict(),
            "char_to_id": dataset.char_to_id,
            "config": {"model_type": MODEL_TYPE, "input_dim": INPUT_DIM,
                       "hidden_dim": HIDDEN_DIM, "learning_rate": LEARNING_RATE,
                       "alpha": ALPHA, "min_occurrences": MIN_OCCURRENCES,
                       "batch_size": BATCH_SIZE, "seed": SEED},
        }, os.path.join(OUTPUT_PATH, CHECKPOINT_TEMPLATE.format(epoch=epoch + 1)))

if __name__ == "__main__":
    main()
