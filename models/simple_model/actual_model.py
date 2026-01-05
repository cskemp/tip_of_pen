import torch
import torch.nn as nn
import os #check file path

class SimpleCharacterModel(nn.Module):
    """
    A simple feedforward neural network that predicts Chinese characters
    from sound and me aning embeddings.
    
    Architecture:
    - Takes two inputs: sound embedding and meaning embedding
    - Concatenates them together
    - Passes through 2 hidden layers with ReLU activation
    - Outputs probability distribution over characters (softmax)
    """
    
    def __init__(self, sound_dim, meaning_dim, hidden_dim, num_characters):
        """
        Args:
            sound_dim: Size of sound embedding (e.g., 128)
            meaning_dim: Size of meaning embedding (e.g., 256)
            hidden_dim: Size of hidden layers (e.g., 512)
            num_characters: Number of possible output characters (e.g., 5000)
        """
        super().__init__()
        
        # Calculate input size (sound + meaning concatenated)
        input_dim = sound_dim + meaning_dim

        
        # Define the layers of the network
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        # self.layer3 = nn.Linear(hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, num_characters)
        
        # ReLU activation function (adds non-linearity)
        self.relu = nn.ReLU()
        
    def forward(self, sound_emb, meaning_emb):
        """
        Forward pass: compute output from inputs.
        
        Args:
            sound_emb: Sound embedding tensor (batch_size, sound_dim)
            meaning_emb: Meaning embedding tensor (batch_size, meaning_dim)
            
        Returns:
            logits: Scores for each character (batch_size, num_characters)
        """
        # Step 1: Concatenate sound and meaning
        x = torch.cat([sound_emb, meaning_emb], dim=1)
        
        # Step 2: First hidden layer
        x = self.layer1(x)
        x = self.relu(x)
        
        # Step 3: Second hidden layer
        x = self.layer2(x)
        x = self.relu(x)

        # # STEP 3.1: Third hidden layer
        # x = self.layer3(x)
        # x = self.relu(x)
        
        # Step 4: Output layer (no activation - raw scores)
        logits = self.output_layer(x)
        
        return logits


############## actual model training and evaluation ####################    
# 1. CREATE THE MODEL
# -------------------
model = SimpleCharacterModel(
    sound_dim=768,        # Sound embeddings(Hubert) are 768-dimensional
    meaning_dim=768,      # Meaning embeddings(chinese-roberta-wwm-ext) are 768-dimensional
    hidden_dim=128,       # Hidden layers have 512 units (i don't know why)
    num_characters=200   # Predicting among 200 characters
)
print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

# 2. load pre-saved pinyin and meaning embedding model
sound_emb_tensor = torch.load("preprocessing/pinyin_embedding.pt")  # [200, 768]
meaning_emb_tensor = torch.load("preprocessing/meaning_embedding.pt")  # [200, 768]
label_tensor = torch.arange(200, dtype=torch.long) # [200] labels from 0 to 199

# 3. Dataset and DataLoader
# ----------------------------------------
from torch.utils.data import TensorDataset, DataLoader
# 3.1. TRAIN DATASET
# -------------------------
train_200dataset = TensorDataset(sound_emb_tensor, meaning_emb_tensor, label_tensor)
tranin_200dataloader = DataLoader(train_200dataset, batch_size=32, shuffle=True)

# 4. Loss function + optimizer
# -----------------
# CrossEntropyLoss combines softmax + negative log likelihood
loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001) # lr=? i don't know why

# 5. TRAINING LOOP
# --------------------------------------
model.train() # Set model to training mode
for epoch in range(50):
    total_loss = 0 # accumulate loss for the epoch
    for batch_idx, (sound_batch, meaning_batch, label_batch) in enumerate(tranin_200dataloader):
        optimizer.zero_grad() # Zero out gradients from previous step
        logits = model(sound_batch, meaning_batch) # Forward pass: compute predictions
        loss = loss_function(logits, label_batch) # Compute loss
        loss.backward() # Backward pass: compute gradients
        optimizer.step() # Update weights

        total_loss += loss.item()

    avg_loss = total_loss / len(tranin_200dataloader)
    print(f"Epoch {epoch+1}/10 - Avg Loss: {avg_loss:.4f}")

# 6. produce probabilities and uncertainty for all 200 characters
# -------------------
model.eval()  # turn off dropout, batchnorm (if any)
with torch.no_grad():  # no gradients needed
        logits = model(sound_emb_tensor, meaning_emb_tensor)   # [200, 200] 
        probs  = torch.softmax(logits, dim=1)           # [200, 200] tunr logits into probabilities
        max_prob, pred_idx = probs.max(dim=1)           # [200] 
        uncertainty = 1 - max_prob                      # [200]

# entropy
# entropy = -torch.sum(probs * torch.log(probs + 1e-9), dim=1)   # [200]
# print(entropy)
# tensor([5.2837, 5.2837, 5.2805, 5.2847, 5.2866, 5.2809, 5.2790, 5.2838, 5.2824,
#         5.2808, 5.2843, 5.2841, 5.2833, 5.2822, 5.2850, 5.2837, 5.2825, 5.2880,
#         5.2808, 5.2838, 5.2852, 5.2835, 5.2804, 5.2831, 5.2863, 5.2826, 5.2875,
#         5.2860, 5.2850, 5.2855, 5.2863, 5.2844, 5.2854, 5.2787, 5.2884, 5.2863,
#         5.2874, 5.2891, 5.2823, 5.2841, 5.2850, 5.2853, 5.2879, 5.2880, 5.2855,
#         5.2799, 5.2904, 5.2854, 5.2870, 5.2873, 5.2851, 5.2871, 5.2856, 5.2774,
#         5.2783, 5.2852, 5.2796, 5.2876, 5.2844, 5.2832, 5.2840, 5.2855, 5.2838,
#         5.2815, 5.2864, 5.2874, 5.2878, 5.2811, 5.2813, 5.2824, 5.2746, 5.2845,
#         5.2879, 5.2819, 5.2849, 5.2824, 5.2865, 5.2861, 5.2856, 5.2863, 5.2824,
#         5.2818, 5.2851, 5.2848, 5.2848, 5.2847, 5.2859, 5.2853, 5.2841, 5.2867,
#         5.2829, 5.2826, 5.2836, 5.2847, 5.2843, 5.2810, 5.2854, 5.2856, 5.2844,
#         5.2834, 5.2846, 5.2813, 5.2811, 5.2849, 5.2848, 5.2826, 5.2896, 5.2874,
#         5.2867, 5.2796, 5.2834, 5.2851, 5.2859, 5.2831, 5.2821, 5.2847, 5.2851,
#         5.2853, 5.2805, 5.2854, 5.2861, 5.2830, 5.2897, 5.2833, 5.2845, 5.2822,
#         5.2864, 5.2840, 5.2795, 5.2869, 5.2813, 5.2874, 5.2869, 5.2806, 5.2848,
#         5.2875, 5.2774, 5.2882, 5.2790, 5.2860, 5.2828, 5.2756, 5.2836, 5.2869,
#         5.2834, 5.2835, 5.2849, 5.2848, 5.2830, 5.2830, 5.2822, 5.2859, 5.2873,
#         5.2876, 5.2810, 5.2844, 5.2834, 5.2839, 5.2864, 5.2829, 5.2863, 5.2785,
#         5.2857, 5.2813, 5.2800, 5.2829, 5.2807, 5.2847, 5.2868, 5.2849, 5.2797,
#         5.2881, 5.2833, 5.2860, 5.2817, 5.2855, 5.2859, 5.2852, 5.2753, 5.2761,
#         5.2832, 5.2859, 5.2850, 5.2866, 5.2883, 5.2883, 5.2850, 5.2873, 5.2848,
#         5.2784, 5.2800, 5.2879, 5.2882, 5.2841, 5.2852, 5.2748, 5.2795, 5.2799,
#         5.2905, 5.2879])

# 7. show top 5 most predictable characters
import json
with open("preprocessing/mapping.json", "r", encoding="utf-8") as f: # load mapping file
    mapping = json.load(f)
sorted_indices = torch.argsort(uncertainty, descending=False) # rank by uncertainty ascending
print("\n===== Top 5 lowest Uncertain Characters =====")
for rank in range(5):  # top 5
    idx = sorted_indices[rank].item()
    char = mapping[idx]["character"]
    item = mapping[idx]["item"]
    word = mapping[idx]["word"]
    maxp = float(max_prob[idx])
    uncer = float(uncertainty[idx])
    pred = int(pred_idx[idx])
    pred_char = mapping[pred]["character"]

    print(f"\nRank {rank+1}")
    print(f"Item ID: {item}")
    print(f"Character: {char}")
    print(f"Word: {word}")
    print(f"Uncertainty: {uncer:.4f}")
    print(f"Max prob: {maxp:.4f}")
    print(f"Predicted class: {pred} ('{pred_char}')")
# Rank 1
# Item ID: 180
# Character: 冤
# Word: 冤枉
# Uncertainty: 0.9870
# Max prob: 0.0130
# Predicted class: 179 ('冤')

# Rank 2
# Item ID: 196
# Character: 椎
# Word: 脊椎
# Uncertainty: 0.9885
# Max prob: 0.0115
# Predicted class: 195 ('椎')

# Rank 3
# Item ID: 142
# Character: 琐
# Word: 猥琐
# Uncertainty: 0.9888
# Max prob: 0.0112
# Predicted class: 141 ('琐')

# Rank 4
# Item ID: 139
# Character: 蒜
# Word: 蒜头
# Uncertainty: 0.9891
# Max prob: 0.0109
# Predicted class: 138 ('蒜')

# Rank 5
# Item ID: 197
# Character: 拙
# Word: 笨拙
# Uncertainty: 0.9892
# Max prob: 0.0108
# Predicted class: 196 ('拙')

# 8. print top 5 most uncertain characters probabilities distribution
import matplotlib.pyplot as plt 
# Settings
top_k = 5
num_classes = probs.shape[1]  # 200

# Create a figure with 5 rows
fig, axes = plt.subplots(top_k, 1, figsize=(12, 15))
fig.suptitle(f'Decision "Fingerprints" of the Top {top_k} Most Certain Items', fontsize=16)

for rank in range(top_k):
    # --- Step 1: Get the Data ---
    
    # Get the ID of the item (the row number in your dataset)
    item_idx = sorted_indices[rank].item()
    
    # Get the FULL probability distribution (The whole row of 200 numbers)
    # We use .detach().cpu().numpy() to make it safe for matplotlib
    full_prob_distribution = probs[item_idx].detach().cpu().numpy()
    
    # Find the winner info for this specific item
    winner_class_id = full_prob_distribution.argmax()
    winner_score = full_prob_distribution.max()
    
    # Get labels
    try:
        predicted_char = mapping[winner_class_id]["character"]
        true_char = mapping[item_idx]["character"] # Assuming dataset is ordered
    except:
        predicted_char = "?"
        true_char = "?"

    # --- Step 2: Visualize ---
    ax = axes[rank]
    
    # Plot all 200 classes as Blue bars
    # x-axis: 0 to 199, y-axis: probability
    ax.bar(range(num_classes), full_prob_distribution, color='skyblue', width=1.0, label='Other Classes')
    
    # Highlight the Winner in Red
    ax.bar(winner_class_id, winner_score, color='red', width=1.0, label='Top Prediction')
    
    # Add labels and formatting
    ax.set_ylabel('Probability')
    ax.set_title(f'Rank {rank+1} (Item {item_idx}) | Predicted: "{predicted_char}" ({winner_score:.4f}) | True: "{true_char}"')
    
    # TRICK: Since your model is untrained, scores are huge (0.005 vs 0.01). 
    # We zoom in the Y-axis so you can actually see the difference.
    # Once trained, remove this line!
    ax.set_ylim(0, max(0.02, winner_score * 1.2)) 
    
    # Only show legend on the first plot
    if rank == 0:
        ax.legend(loc='upper right')

plt.xlabel('Character Class ID (0-199)')
plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout for the main title
plt.show()


# top 5 most uncertain characters
# print("\n===== Top 5 most Uncertain Characters =====")
# for rank in range(195,200):  # top 5
#     idx = sorted_indices[rank].item()
#     char = mapping[idx]["character"]
#     item = mapping[idx]["item"]
#     word = mapping[idx]["word"]
#     maxp = float(max_prob[idx])
#     uncer = float(uncertainty[idx])
#     pred = int(pred_idx[idx])
#     pred_char = mapping[pred]["character"]

#     print(f"\nRank {rank+1}")
#     print(f"Item ID: {item}")
#     print(f"Character: {char}")
#     print(f"Word: {word}")
#     print(f"Uncertainty: {uncer:.4f}")
#     print(f"Max prob: {maxp:.4f}")
#     print(f"Predicted class: {pred} ('{pred_char}')")
# Rank 196
# Item ID: 45
# Character: 粪
# Word: 粪便
# Uncertainty: 0.9928
# Max prob: 0.0072
# Predicted class: 151 ('瑕')

# Rank 197
# Item ID: 35
# Character: 雕
# Word: 雕像
# Uncertainty: 0.9928
# Max prob: 0.0072
# Predicted class: 58 ('徽')

# Rank 198
# Item ID: 138
# Character: 溯
# Word: 追溯
# Uncertainty: 0.9928
# Max prob: 0.0072
# Predicted class: 196 ('拙')

# Rank 199
# Item ID: 38
# Character: 阀
# Word: 军阀
# Uncertainty: 0.9929
# Max prob: 0.0071
# Predicted class: 151 ('瑕')

# Rank 200
# Item ID: 5
# Character: 毙
# Word: 击毙
# Uncertainty: 0.9931
# Max prob: 0.0069
# Predicted class: 133 ('蚀')

