# analyze the contribution of Meaning vs. Pinyin in layer1 weights

import torch
import numpy as np

def analyze_input_contribution(model, meaning_dim, pinyin_dim):
    """
    Calculates the relative importance of Meaning vs. Pinyin 
    by analyzing the weights of the first layer.
    """
    # --- STEP 1: Smart Weight Extraction ---
    # Check if the input is a Dictionary (like you have now)
    if isinstance(model, dict):
        print(" >> Input detected: Dictionary (checkpoint file)")
        
        # Sometimes weights are nested inside 'model_state_dict' key
        if 'model_state_dict' in model:
            weights_dict = model['model_state_dict']
        else:
            weights_dict = model
            
        # Access via string key
        if 'layer1.weight' not in weights_dict:
            raise KeyError("Error: 'layer1.weight' not found. Check if your layer names match!")
        
        weights = weights_dict['layer1.weight']

    # Check if the input is a Model Object (if you loaded it properly)
    elif isinstance(model, nn.Module):
        print(" >> Input detected: PyTorch Model Object")
        weights = model.layer1.weight.detach()
        
    else:
        raise TypeError("Input must be either a loaded .pth dictionary OR a model object.")

    # Ensure weights are on CPU for calculation
    weights = weights.cpu()
    
    print(f" >> Analyzing Layer 1 Shape: {weights.shape}")

    # 2. Slice the matrix into two parts
    # The first 'meaning_dim' columns are for Meaning
    w_meaning = weights[:, :meaning_dim]
    
    # The remaining columns are for Pinyin
    w_pinyin = weights[:, meaning_dim:]
    
    # 3. Calculate the "Strength" (L2 Norm) of each part
    # This measures the total magnitude of connections for each input
    norm_meaning = torch.norm(w_meaning).item()
    norm_pinyin = torch.norm(w_pinyin).item()
    
    total = norm_meaning + norm_pinyin
    
    # 4. Calculate Percentage
    pct_meaning = (norm_meaning / total) * 100
    pct_pinyin = (norm_pinyin / total) * 100
    
    print(f"=== Model Reliance Analysis ===")
    print(f"Meaning 'Strength': {norm_meaning:.4f} ({pct_meaning:.2f}%)")
    print(f"Pinyin  'Strength': {norm_pinyin:.4f} ({pct_pinyin:.2f}%)")
    
    if pct_meaning > pct_pinyin:
        print("Conclusion: The model relies more on MEANING.")
    else:
        print("Conclusion: The model relies more on PINYIN.")

# ==========================================
# Example Usage
# ==========================================

# Assuming standard BERT dimensions (usually 768)
# You must change these numbers to match your actual embedding sizes!
MEANING_DIM = 768 
PINYIN_DIM = 768  # Check your ChineseBERT output dimension
model = torch.load("models/CLD_simple_ep20_min1_lr4_hidden32/CLD_simple_ep20_min1_hidden32.pth", map_location=torch.device('cpu'))

# Run the analysis
analyze_input_contribution(model, MEANING_DIM, PINYIN_DIM)

# Example Output:
# >> Analyzing Layer 1 Shape: torch.Size([1024, 1536])
# === Model Reliance Analysis ===
# Meaning 'Strength': 1056.0426 (35.20%)
# Pinyin  'Strength': 1944.1741 (64.80%)
# Conclusion: The model relies more on PINYIN.