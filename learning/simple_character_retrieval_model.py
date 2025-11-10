import torch
import torch.nn as nn

class SimpleCharacterModel(nn.Module):
    """
    A simple feedforward neural network that predicts Chinese characters
    from sound and meaning embeddings.
    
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
        
        # Step 4: Output layer (no activation - raw scores)
        logits = self.output_layer(x)
        
        return logits


# ============================================================================
# EXAMPLE: How to use this model
# ============================================================================

if __name__ == "__main__":
    
    # 1. CREATE THE MODEL
    # -------------------
    model = SimpleCharacterModel(
        sound_dim=128,        # Sound embeddings are 128-dimensional
        meaning_dim=256,      # Meaning embeddings are 256-dimensional
        hidden_dim=512,       # Hidden layers have 512 units
        num_characters=5000   # Predicting among 5000 possible characters
    )
    
    print("Model created!")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    
    # 2. CREATE SOME DUMMY DATA (for testing)
    # ----------------------------------------
    batch_size = 32
    sound_emb = torch.randn(batch_size, 128)      # Random sound embeddings
    meaning_emb = torch.randn(batch_size, 256)    # Random meaning embeddings
    target_chars = torch.randint(0, 5000, (batch_size,))  # Random target characters
    
    
    # 3. FORWARD PASS (make predictions)
    # -----------------------------------
    logits = model(sound_emb, meaning_emb)
    print(f"\nOutput shape: {logits.shape}")  # Should be (32, 5000)
    
    
    # 4. CALCULATE LOSS
    # -----------------
    # CrossEntropyLoss combines softmax + negative log likelihood
    loss_function = nn.CrossEntropyLoss()
    loss = loss_function(logits, target_chars)
    print(f"Loss: {loss.item():.4f}")
    
    
    # 5. TRAINING LOOP (3 epochs as example)
    # --------------------------------------
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    model.train()  # Set model to training mode
    print("\nTraining...")
    
    for epoch in range(3):
        # Zero out gradients from previous step
        optimizer.zero_grad()
        
        # Forward pass: compute predictions
        logits = model(sound_emb, meaning_emb)
        
        # Compute loss
        loss = loss_function(logits, target_chars)
        
        # Backward pass: compute gradients
        loss.backward()
        
        # Update weights
        optimizer.step()
        
        print(f"Epoch {epoch+1}/3 - Loss: {loss.item():.4f}")
    
    
    # 6. MAKE PREDICTIONS
    # -------------------
    model.eval()  # Set model to evaluation mode
    
    with torch.no_grad():  # Don't compute gradients for inference
        logits = model(sound_emb[:5], meaning_emb[:5])  # Just first 5 examples
        probs = torch.softmax(logits, dim=1)  # Convert to probabilities
        
        # Get the most likely character for each example
        predicted_chars = torch.argmax(probs, dim=1)
        
        print(f"\nPredictions for first 5 examples:")
        print(f"Predicted characters: {predicted_chars}")
        print(f"Confidence scores: {probs[range(5), predicted_chars]}")
