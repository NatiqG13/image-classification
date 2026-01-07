"""
setup.py
By: Natiq Ghafoor

Purpose:
Centralizes device configuration for the project.

Notes:
- Automatically selects GPU if CUDA is available, otherwise falls back to CPU.
- This file exists so device logic is defined once and reused everywhere.
"""

import torch

# Select GPU if available, otherwise default to CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Print once at startup so it's obvious how the experiment is running
print("Using device:", device)
