import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset 
import numpy as np
import os
import random
import json
import math
from tqdm import tqdm  # visualize the training progress

# ==========================================
# 1. CONFIGURATION
# ==========================================
# weighted sampling parameters
ALPHA = 0.75            # smoothing factor for frequency weighting
MIN_OCCURRENCES = 1   # least times of the rarest word appears per epoch

# training parameters
BATCH_SIZE = 512         # How many characters to sample at once
EPOCHS = 20              # How many times to loop 
HIDDEN_DIM = 24        # Same as full model
LEARNING_RATE = 0.0001

# files and paths
JSON_DICT_FILE = "/data/gpfs/projects/punim2845/word_centric_dict.json"   # contains word, word frequency, and characters with pinyin and positions
MEANING_FILE = "/data/gpfs/projects/punim2845/word_meaning_embeddings.pt" # contains meaning embeddings (loaded but NOT used in this ablation)
PINYIN_FILE = "/data/gpfs/projects/punim2845/word_pinyin_embeddings.pt"   # contains pinyin embeddings of characters within contextual word
OUTPUT_PATH = f"/data/gpfs/projects/punim2845/CLD_sound_only_ep{EPOCHS}_min{int(MIN_OCCURRENCES)}_lr4_hidden24"
CHECKPOINT_TEMPLATE = "CLD_sound_only_ep{epoch}_min{min_occ}_hidden24.pth"

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. THE MODEL DEFINITION (P2CNet: Pinyin-Only to Character Network)
# ==========================================
# ABLATION: Only pinyin (sound) embedding as input (input_dim = 768 instead of 1536)
class P2CNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()

        # layer 1: pinyin embedding only
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)  # dropout for regularization

        # layer 2: hidden layer
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, pinyin):
        # ABLATION: Only pinyin embedding, no concatenation with meaning
        x = pinyin
        
        # feedforward layers
        x = self.layer1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.layer2(x)
        x = self.relu(x)

        # Output layer        
        logits = self.output_layer(x)
        return logits

# ==========================================
# 3. TRAINING DATASET CLASS (word to character samples)
# ==========================================
# NOTE: Dataset still loads both embeddings to keep data pipeline identical,
#       but only pinyin_vec is used during training.
class CharacterTrainingDataset(Dataset):
    def __init__(self, JSON_DICT_FILE, MEANING_FILE, PINYIN_FILE):
        # 1. load word_meta_data from dictionary json
        with open(JSON_DICT_FILE, 'r', encoding='utf-8') as f:
            self.meta_data = json.load(f)
        
        # 2. load meaning embeddings and pinyin embeddings
        self.meaning_data = torch.load(MEANING_FILE, map_location='cpu')
        self.pinyin_data = torch.load(PINYIN_FILE, map_location='cpu')
        
        # 3. build character-level list
        self.sample_list = []       # List of (word_id, char_id) tuples
        self.sample_weights = []    # List of weights for each sample
        self.unique_chars = set()   # Set of all unique characters
        
        # 3.1 Flattening Word-centric data into Character-centric samples
        for word, info in self.meta_data.items():
            if word not in self.meaning_data or word not in self.pinyin_data: # check whether all words exist in both meaning and pinyin data file
                continue
            word_freq = info.get('frequency', 0.0001) # word frequency in CLD
            smooth_freq = math.pow(word_freq, ALPHA)  # smoothed frequency

            for char_info in info['characters']:
                target_char = char_info['char']
                pos = char_info['position']

                self.sample_list.append({
                    'parent_word': word,      # contextual word
                    'char_text': target_char, # character text
                    'vec_index': pos          # index to get embeddings from meaning/pinyin tensors
                })
                self.sample_weights.append(smooth_freq) # save smoothed frequency as weight
                self.unique_chars.add(target_char) # save all unique characters

        # 4. build character to id mapping
        self.char_to_id = {c: i for i, c in enumerate(sorted(self.unique_chars))}
        self.id_to_char = {i: c for c, i in self.char_to_id.items()}
        print(f"   - Total Character Samples: {len(self.sample_list)}")
        print(f"   - Unique Characters (Classes): {len(self.char_to_id)}")

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        sample = self.sample_list[idx]
        word = sample['parent_word']
        pos = sample['vec_index']
        char = sample['char_text']

        # extract meaning and pinyin embeddings from preprocessing pytorch files
        meaning_vec = self.meaning_data[word]['characters'][pos]['meaning_embedding']
        pinyin_vec = self.pinyin_data[word]['characters'][pos]['pinyin_embedding']

        # get label id for unique character
        label_id = self.char_to_id[char]

        return meaning_vec.float(), pinyin_vec.float(), torch.tensor(label_id, dtype=torch.long)

# ==========================================
# 4. DETERMINISTIC EXPANSION LOGIC
# (Create an artificially proportioned expansion_indices makeing sure rare words appear MIN_OCCURRENCES times per epoch)
# ==========================================
def generate_deterministic_indices(dataset):

    # 1. extract all weights from sample_weights list
    weights = np.array(dataset.sample_weights)

    # 2. find the minimum weight
    min_weight = np.min(weights)

    # 3. calculate expansion factor and counts for each sample, ensuring minimum occurrences >= MIN_OCCURRENCES
    scaling_factor = MIN_OCCURRENCES / min_weight
    counts = np.ceil(weights * scaling_factor).astype(int)

    # print summary
    print(f"   - Min Weight (Smoothed): {min_weight:.6f}")
    print(f"   - Scaling Factor: {scaling_factor:.2f}")
    print(f"   - Rarest Word Repeats: {np.min(counts)} (It should be : {MIN_OCCURRENCES})")
    print(f"   - Most Frequent Word Repeats: {np.max(counts)}")

    # 4. generate expanded indices list
    expanded_indices = []

    for idx, count in enumerate(counts):
        expanded_indices.extend([idx] * count)

    print(f"   - Total Expanded Samples for One Epoch: {len(expanded_indices)}")

    random.shuffle(expanded_indices)  # initial shuffle

    return expanded_indices

# ==========================================
# 5. MAIN TRAINING LOOP
# ==========================================
def main():

    # 1. setup random seed for reproducibility
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if not os.path.exists(OUTPUT_PATH):
        os.makedirs(OUTPUT_PATH)

    # 2. prepare dataset, save character and id mapping(char_to_id.json)
    dataset = CharacterTrainingDataset(JSON_DICT_FILE, MEANING_FILE, PINYIN_FILE)
    vocab_save_path = os.path.join(OUTPUT_PATH, "char_to_id.json")
    with open(vocab_save_path, "w", encoding='utf-8') as f:
        json.dump(dataset.char_to_id, f, ensure_ascii=False, indent=4) # id for each unique characters
    print(f"💾 Saved vocabulary mapping to: {vocab_save_path}")

    # 3. generate deterministic expansion indices
    expanded_indices = generate_deterministic_indices(dataset)

    # 4. prepare model, loss function, optimizer
    # ABLATION: input_dim = 768 (pinyin/sound only, not 1536)
    model = P2CNet(
        input_dim=768, 
        hidden_dim=HIDDEN_DIM, 
        num_classes=len(dataset.char_to_id)
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 5. training loop
    model.train()
    print("\n--- Starting Training Loop (SOUND ONLY ABLATION) ---")
    for epoch in range(EPOCHS):
        total_loss = 0.0
        random.shuffle(expanded_indices)  # shuffle at the start of each epoch

        num_samples = len(expanded_indices)
        num_batches = math.ceil(num_samples / BATCH_SIZE)

        # loop over batches
        batch_loop = tqdm(
            range(0, num_samples, BATCH_SIZE), 
            desc=f"Epoch {epoch+1}/{EPOCHS}", 
            unit="batch",
            mininterval=30
        )
        
        for i in batch_loop:
            batch_indices = expanded_indices[i:i + BATCH_SIZE]
            batch_pinyin = []
            batch_labels = []

            for idx in batch_indices:
                meaning_vec, pinyin_vec, label = dataset[idx]
                # ABLATION: meaning_vec is loaded but NOT used
                batch_pinyin.append(pinyin_vec)
                batch_labels.append(label)

            # Convert to tensors
            tensor_pinyin = torch.stack(batch_pinyin).to(device)
            tensor_labels = torch.stack(batch_labels).to(device)

            # Zero gradients and feedforward
            optimizer.zero_grad()
            logits = model(tensor_pinyin)  # ABLATION: only pinyin/sound input

            loss = criterion(logits, tensor_labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        
        avg_loss = total_loss / num_batches

        print(f"Epoch [{epoch + 1}/{EPOCHS}], Loss: {avg_loss:.4f}")
        
        # 6. save checkpoint
        checkpoint_name = CHECKPOINT_TEMPLATE.format(epoch=epoch + 1, min_occ=int(MIN_OCCURRENCES))
        checkpoint_path = os.path.join(OUTPUT_PATH, checkpoint_name)

        torch.save({
            'model_state_dict': model.state_dict(),
            'char_to_id': dataset.char_to_id,
        }, checkpoint_path)

        print(f"💾 Checkpoint saved: {checkpoint_name}")

if __name__ == "__main__":
    main()
