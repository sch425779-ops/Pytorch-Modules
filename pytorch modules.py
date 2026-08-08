import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# 1. Define the Custom Non-Linear Module
class NonLinearModule(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(NonLinearModule, self).__init__()
        # Linear layer: computes (x * W) + b
        self.linear = nn.Linear(input_dim, output_dim)
        # Non-linear activation: introduces the curve/thresholding
        self.activation = nn.ReLU() 

    def forward(self, x):
        # Pass input through the linear layer, then the non-linear activation
        out = self.linear(x)
        out = self.activation(out)
        return out

# 2. Initialize the Module
# We take 1 input feature and map it to 1 output feature for easy visualization
torch.manual_seed(42) # For reproducible random weights
non_linear_layer = NonLinearModule(input_dim=1, output_dim=1)

# 3. Generate Mock Input Data
# 100 points evenly spaced between -10 and 10
x_data = torch.linspace(-10, 10, 100).view(100, 1)

# 4. Pass Data Through the Module (Forward Pass)
# We disable gradient calculation since we are only doing inference, not training
with torch.no_grad():
    y_predicted = non_linear_layer(x_data)

# 5. Plot the Non-Linear Transformation
plt.figure(figsize=(8, 5))
plt.plot(x_data.numpy(), y_predicted.numpy(), label="Output (Non-Linear)", color="crimson", linewidth=2.5)
plt.title("Output of a PyTorch Non-Linear Module (Linear + ReLU)")
plt.xlabel("Input (x)")
plt.ylabel("Output (y)")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.show()

import torch 
import torch.nn as nn

class LinearModule(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LinearModule, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.activation = nn.Tanh()

    def forward(self, x):
        out = self.linear(x)
        out = self.activation(out)
        return out

# Set seed for reproducibility
torch.manual_seed(45)

# Define layer: 4 inputs → 1 output
linear_layer = LinearModule(input_dim=4, output_dim=1)  

# Create input data with 4 features per sample
x_data = torch.linspace(-5, 5, 400).view(100, 4)  # shape (100,4)

# Forward pass without tracking gradients
with torch.no_grad():
    y_predicted = linear_layer(x_data)

print("Predicted shape:", y_predicted.shape)
print("First 5 predictions:\n", y_predicted[:5])
    
plt.figure(figsize=(6,4))
plt.plot(x_data.numpy(), y_predicted.numpy(), label="Output(Linear)", color="violet", linewidth=2.0) 
plt.title("Output of PyTorch LinearModule(Linear + Tanh)")
plt.xlabel("Input(x)")
plt.ylabel("output(y)")
plt.grid(True, linestyle="--", alpha=0.5) 
plt.legend()
plt.show()       
        
