# Getting Started with Python & PyTorch for Your Neural Network Project

## Day 1: Setup & First Steps (2-3 hours)

### ✅ Install Python & VSCode
- [x] Download and install **Python 3.10 or 3.11** from python.org
  - ⚠️ On Windows: Check "Add Python to PATH" during installation!
- [x] Download and install **VSCode** from code.visualstudio.com
- [x] Open VSCode and install the **Python extension** (by Microsoft)
  - Click Extensions icon (left sidebar) → search "Python" → Install

### ✅ Verify Everything Works
- [x] Open VSCode
- [x] Create a new folder for your project (File → Open Folder)
- [x] Create a new file called `test.py`
- [x] Type this code:
```python
print("Hello, Python!")
x = 5 + 3
print(f"5 + 3 = {x}")
```
- [x] Run it: Right-click in the editor → "Run Python File in Terminal"
- [x] You should see output in the terminal at the bottom

### ✅ Learn Basic VSCode Features (30 min)
Follow Microsoft's tutorial: https://code.visualstudio.com/docs/python/python-tutorial
- [x] How to create and run Python files
- [x] How to use the integrated terminal
- [x] How to select a Python interpreter (bottom right of VSCode)

### ✅ Install PyTorch (10 min)
- [x] Open terminal in VSCode (Terminal → New Terminal)
- [x] Go to https://pytorch.org/get-started/locally/
- [x] Copy the installation command for your system (probably: `pip install torch`)
- [x] Paste and run it in your VSCode terminal
- [x] Test it works:
```python
import torch
print(torch.__version__)
print("PyTorch is installed!")
```

---

## Day 2: Essential Python Concepts (2-3 hours)

**Goal:** Learn ONLY what you need for PyTorch. Don't try to learn everything!

### ✅ Variables & Basic Data Types (30 min)
Create a file called `python_basics.py` and try these:
```python
# Numbers
x = 10
y = 3.14
z = x + y

# Strings
name = "PyTorch"
message = f"I'm learning {name}"

# Booleans
is_working = True

# Print to see results
print(x, y, z)
print(message)
```

### ✅ Lists (30 min)
```python
# Creating lists
numbers = [1, 2, 3, 4, 5]
names = ["Alice", "Bob", "Charlie"]

# Accessing items (indexing starts at 0!)
first = numbers[0]  # Gets 1
last = numbers[-1]  # Gets 5

# Useful operations
numbers.append(6)  # Add to end
length = len(numbers)  # Get length

print(first, last, length)
```

### ✅ Loops (30 min)
```python
# For loops - repeating actions
for i in range(5):
    print(f"Epoch {i}")

# Looping through lists
scores = [0.8, 0.6, 0.9, 0.7]
for score in scores:
    print(f"Accuracy: {score}")
```

### ✅ Functions (45 min)
```python
# Defining functions
def calculate_loss(prediction, target):
    difference = prediction - target
    loss = difference ** 2
    return loss

# Using functions
result = calculate_loss(0.7, 0.9)
print(f"Loss: {result}")

# Functions with default values
def train_model(epochs=10, learning_rate=0.001):
    print(f"Training for {epochs} epochs")
    print(f"Learning rate: {learning_rate}")

train_model()  # Uses defaults
train_model(epochs=20)  # Override one parameter
```

### ✅ Importing Libraries (15 min)
```python
# This is how you use PyTorch and other libraries
import torch
import torch.nn as nn

# You can also import specific parts
from torch import optim

# Now you can use them
x = torch.tensor([1, 2, 3])
print(x)
```

**✨ That's it for Python basics! You know enough now.**

---

## Day 3: Your First PyTorch Model (3-4 hours)

### ✅ Understand Tensors (30 min)
Create `tensor_practice.py`:
```python
import torch

# Tensors are like NumPy arrays - they hold numbers
x = torch.tensor([1, 2, 3])
print(x)

# 2D tensor (like a matrix)
matrix = torch.tensor([[1, 2], [3, 4]])
print(matrix)

# Random tensors (common in ML)
random_data = torch.randn(3, 5)  # 3 rows, 5 columns
print(random_data)
print(f"Shape: {random_data.shape}")
```

### ✅ Copy the Simple Model (15 min)
- [x] Create a new file called `character_model.py`
- [x] Copy the simplified model code I provided earlier
- [x] Run it to make sure it works
- [x] Read through the comments to understand each part

### ✅ Experiment with the Model (2 hours)
**Make these modifications one at a time and run after each change:**

1. **Change the dimensions:**
   - [x] Try `hidden_dim=256` instead of 512
   - [x] Try `hidden_dim=1024`
   - [x] What happens to the number of parameters?

2. **Add a third hidden layer:**
   - [x] Add `self.layer3 = nn.Linear(hidden_dim, hidden_dim)` in `__init__`
   - [x] Add the layer in `forward()` with ReLU activation
   - [x] Does the model still work?

3. **Train for more epochs:**
   - [x] Change the training loop to 10 epochs instead of 3
   - [x] Watch the loss decrease

4. **Change the learning rate:**
   - [x] Try `lr=0.01` (higher)
   - [x] Try `lr=0.0001` (lower)
   - [x] Which works better?

5. **Print shapes to understand data flow:**
   - [x] Add `print(f"After concat: {x.shape}")` after concatenation
   - [x] Add prints after each layer to see how shapes change
<!-- 
After concat: torch.Size([32, 384])
After layer 1: torch.Size([32, 256])
After layer 2: torch.Size([32, 256])
After layer 3: torch.Size([32, 256])
After output layer: torch.Size([32, 5000])  -->


### ✅ Common Errors to Expect (and how to fix them)
- [x] **"RuntimeError: mat1 and mat2 shapes cannot be multiplied"**
  - Fix: Check your dimensions - input/output sizes must match between layers
- [x] **"NameError: name 'torch' is not defined"**
  - Fix: Add `import torch` at the top
- [x] **Indentation errors**
  - Fix: Python uses spaces/tabs for structure - make sure everything lines up

---

## Day 4+: Work on Your Actual Project

### ✅ Prepare Your Real Data
- [x] Figure out how to load your sound embeddings (from what file format?)
- [x] Figure out how to load your meaning embeddings
- [x] Figure out how to load your character labels
- [x] Make sure they're in PyTorch tensor format

### ✅ Adapt the Model
- [x] Change `sound_dim` and `meaning_dim` to match your actual data
- [x] Change `num_characters` to match your dataset
- [x] Adjust `hidden_dim` based on your problem size

### ✅ Create a Training Script
You'll need to:
- [x] Load your data
- [x] Split into training and validation sets
- [x] Create a training loop that goes through your whole dataset
- [x] Save the model after training
- [x] Evaluate on validation data

### ✅ Key PyTorch Concepts to Learn as You Go
- **DataLoader** - for batching your data efficiently
- **train() vs eval()** - switching between training and evaluation modes
- **torch.save() / torch.load()** - saving and loading your trained model
- **device** - using GPU if available (`model.to('cuda')`)

---

## Resources to Keep Handy

### When You Get Stuck:
- **PyTorch Documentation**: https://pytorch.org/docs/stable/index.html
- **PyTorch Tutorials**: https://pytorch.org/tutorials/
- **Stack Overflow**: Search "[pytorch] your error message"

### Quick References:
- **Python Cheat Sheet**: https://www.pythoncheatsheet.org/
- **PyTorch Cheat Sheet**: https://pytorch.org/tutorials/beginner/ptcheat.html

### Video Tutorials:
- **Sentdex's PyTorch Tutorial**: Short, practical videos on YouTube
- **3Blue1Brown's Neural Networks**: For understanding what's happening conceptually

---

## Tips for Success

✅ **Run code frequently** - Don't write 50 lines before testing

✅ **Print everything** - Use `print()` liberally to see what's happening

✅ **Start small** - Test with tiny amounts of data first (10-20 examples)

✅ **Use Claude/ChatGPT** - When you get error messages, paste them in and ask for help

✅ **Don't try to understand everything** - You can use PyTorch effectively without knowing every detail

✅ **Save your work** - Use Git or just make backup copies frequently

---

## You're Ready When...

- [x] You can run the simple model without errors
- [x] You understand what each layer does (roughly)
- [x] You can modify dimensions and add layers
- [x] You can load your own data into tensors
- [x] You can train a model and see the loss decreasing

**You DON'T need to be a Python expert!** Many researchers use PyTorch with basic Python knowledge. You'll learn more as you go.

Good luck! 🚀