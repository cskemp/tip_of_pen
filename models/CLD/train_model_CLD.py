import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import numpy as np
import random
import json
import os

# ==========================================
# 1. CONFIGURATION
# ==========================================
# File Paths (Ensure these match your actual filenames)
MEANING_FILE = "word_meaning_embeddings.pt"
PINYIN_FILE = "word_pinyin_embeddings.pt"
JSON_DICT_FILE = "word_centric_dict.json" 

# Hyperparameters
BATCH_SIZE = 64        # Number of samples processed before updating the model
EPOCHS = 50            # Number of complete passes through the entire dataset
HIDDEN_DIM = 1024      # Number of neurons in the hidden layers
LEARNING_RATE = 0.001  # Step size for the optimizer
SEED = 42              # Random seed for reproducibility
ALPHA = 0.75            # Smoothing factor for frequency. 

# Device Configuration (Use GPU if available, else CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ==========================================
# 2. DATASET CLASS
# ==========================================
class ChineseEmbeddingDataset(Dataset):
    """
    Custom Dataset to load Meaning and Pinyin embeddings.
    It ensures strict alignment between sound and meaning at the character level.
    """
    def __init__(self, meaning_path, pinyin_path, json_path):
        print("--- Loading Data... ---")
        
        # 1. Load the embedding files (.pt)
        # using map_location='cpu' to save GPU memory during loading
        self.mean_data = torch.load(meaning_path, map_location='cpu')
        self.pin_data = torch.load(pinyin_path, map_location='cpu')
        
        # 2. Load the frequency dictionary (.json)
        print(f"Loading Frequency from {json_path} ...")
        with open(json_path, 'r', encoding='utf-8') as f:
            self.json_data = json.load(f)

        self.samples = []        # Stores tuples of (meaning_vec, pinyin_vec, char_label_id)
        self.sample_weights = [] # Stores the sampling weight for each sample based on word frequency
        
        unique_chars = set()
        
        # 3. Intersection: Only process words that exist in BOTH embedding files
        common_words = set(self.mean_data.keys()).intersection(self.pin_data.keys())
        print(f"Found {len(common_words)} common words. Starting alignment and extraction...")
        
        # 4. Alignment and Extraction Loop
        for word in common_words:
            m_info = self.mean_data[word]
            p_info = self.pin_data[word]
            
            # Safety Check: Ensure the number of characters matches in both files
            if len(m_info['characters']) != len(p_info['characters']):
                continue
            
            # --- Frequency Handling ---
            # Retrieve frequency from JSON. Default to 1 if missing.
            # Adjust key 'frequency' if your JSON uses a different name (e.g., 'Freq').
            try:
                word_freq = self.json_data[word].get('frequency', 1)
            except:
                word_freq = 1
                
            # Calculate Smoothed Weight: weight = freq ^ ALPHA
            # This flattens the Zipfian distribution.
            weight = word_freq ** ALPHA 

            # Iterate through each character in the word
            # Using index 'i' ensures we align the 1st char with the 1st char, etc.
            for i in range(len(m_info['characters'])):
                m_char_data = m_info['characters'][i]
                p_char_data = p_info['characters'][i]
                
                try:
                    # Extract Meaning Vector
                    m_vec = m_char_data['meaning_embedding']
                    
                    # Extract Pinyin Vector (Handle potential naming inconsistencies)
                    if 'pinyin_embedding' in p_char_data:
                        p_vec = p_char_data['pinyin_embedding']
                    elif 'pinyin embedding' in p_char_data:
                        p_vec = p_char_data['pinyin embedding']
                    else:
                        continue # Skip if pinyin vector is missing
                    
                    # Extract Label (The Chinese Character itself)
                    char_label = m_char_data['char']
                    
                    # Double Check: Ensure characters match (Optional but recommended)
                    # if char_label != p_char_data['char']: continue

                    # Store the aligned sample
                    self.samples.append((m_vec, p_vec, char_label))
                    
                    # Assign the word's weight to this character sample
                    self.sample_weights.append(weight)
                    
                    unique_chars.add(char_label)
                    
                except KeyError:
                    continue

        # 5. Build Vocabulary (Label Encoding)
        # Sort characters to ensure ID mapping is deterministic
        sorted_chars = sorted(list(unique_chars))
        self.char_to_id = {c: i for i, c in enumerate(sorted_chars)}
        
        print(f"✅ Data Preparation Complete! Total Samples: {len(self.samples)} | Vocab Size: {len(self.char_to_id)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        m_vec, p_vec, char_label = self.samples[idx]
        label_id = self.char_to_id[char_label]
        # Return tensors (Float for vectors, Long for class labels)
        return m_vec.float(), p_vec.float(), torch.tensor(label_id, dtype=torch.long)

# ==========================================
# 3. MODEL DEFINITION
# ==========================================
class SimpleCharacterModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        
        # Layer 1: Input -> Hidden
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim) # Normalize to stabilize training
        self.relu = nn.ReLU()                 # Activation function
        self.dropout = nn.Dropout(0.3)        # Regularization to prevent overfitting
        
        # Layer 2: Hidden -> Hidden (Deepening the network)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        
        # Output Layer: Hidden -> Number of Classes (Characters)
        self.output_layer = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, sound, meaning):
        # Concatenate Sound and Meaning vectors
        # Shape: [Batch_Size, 768+768] -> [Batch_Size, 1536]
        x = torch.cat([sound, meaning], dim=1)
        
        # Pass through layers
        x = self.layer1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout(x)
        
        x = self.layer2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout(x)
        
        # Generate logits (raw scores for each character)
        logits = self.output_layer(x)
        return logits

# ==========================================
# 4. MAIN TRAINING LOOP
# ==========================================
def main():
    # Set random seeds for reproducibility
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    
    # 1. Initialize Dataset
    dataset = ChineseEmbeddingDataset(MEANING_FILE, PINYIN_FILE, JSON_DICT_FILE)
    
    # --- Export Character Mapping ---
    print("💾 Saving char_to_id mapping to JSON...")
    with open("char_to_id_map.json", "w", encoding="utf-8") as f:
        json.dump(dataset.char_to_id, f, ensure_ascii=False, indent=4)

    # --- Weighted Sampler Setup ---
    # Convert weights list to a DoubleTensor
    samples_weights = torch.DoubleTensor(dataset.sample_weights)
    
    # Create the sampler
    # replacement=True allows low-frequency words to be sampled multiple times in one epoch
    sampler = WeightedRandomSampler(samples_weights, num_samples=len(dataset), replacement=True)
    
    # Initialize DataLoader
    # Note: shuffle=False because the sampler already handles randomness
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    
    # 2. Initialize Model
    # Input dimension is 1536 (768 Pinyin + 768 Meaning)
    num_classes = len(dataset.char_to_id)
    model = SimpleCharacterModel(input_dim=1536, hidden_dim=HIDDEN_DIM, num_classes=num_classes).to(device)
    
    # Loss function and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    print("\n🚀 Starting Weighted Training...")
    
    # 3. Training Loop
    model.train() # Set model to training mode (enables Dropout and BatchNorm)
    
    for epoch in range(EPOCHS):
        total_loss = 0
        correct = 0
        total = 0
        
        # Iterate through batches
        for batch_idx, (m_vec, p_vec, labels) in enumerate(dataloader):
            # Move data to the active device (GPU or CPU)
            m_vec, p_vec, labels = m_vec.to(device), p_vec.to(device), labels.to(device)
            
            # A. Forward Pass
            optimizer.zero_grad() # Clear previous gradients
            # Note: Order matches forward() definition: sound (p_vec), meaning (m_vec)
            outputs = model(p_vec, m_vec) 
            
            # B. Calculate Loss
            loss = criterion(outputs, labels)
            
            # C. Backward Pass (Backpropagation)
            loss.backward()
            optimizer.step() # Update weights
            
            # D. Track Metrics
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1) # Get the class with highest score
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            # --- Log reporting ---
            # print log every 100 batches
            # [Epoch 1/50] Batch 100/1562 | Loss: 2.3456
            # [Epoch 1/50] Batch 200/1562 | Loss: 2.1234
            if (batch_idx + 1) % 100 == 0:
                print(f"[Epoch {epoch+1}/{EPOCHS}] Batch {batch_idx+1}/{len(dataloader)} | Loss: {loss.item():.4f}")
            
        # Calculate average metrics for the epoch
        avg_loss = total_loss / len(dataloader)
        acc = 100 * correct / total
        print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {avg_loss:.4f} | Acc: {acc:.2f}%")
        
    # 4. Save the trained model
    torch.save(model.state_dict(), "CLD_weighted_model.pth")
    print("✅ Training Complete! Model saved.")

if __name__ == "__main__":
    main()