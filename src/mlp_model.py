"""
mlp_model.py
By: Natiq Ghafoor

Purpose:
Defines a flexible multilayer perceptron (MLP) used for image classification
after flattening input images.

Notes:
- This MLP is intentionally generic so different depths can be evaluated
  without rewriting model code.
- Images are flattened upstream before being passed into the network.
- ReLU activations are used after each hidden layer.
"""

import torch.nn as nn


class MLP(nn.Module):
    """
    Fully connected neural network with configurable depth.

    The network structure is defined by a list of hidden layer sizes,
    allowing shallow, medium, and deep variants to be tested consistently.
    """

    def __init__(self, input_dim, hidden_layers, output_dim):
        super().__init__()

        layers = []
        in_dim = input_dim

        # Build the hidden layers dynamically based on the provided architecture
        for h in hidden_layers:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            in_dim = h

        # Final output layer (one logit per class)
        layers.append(nn.Linear(in_dim, output_dim))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass through the MLP.

        Input:
        - x: flattened image tensor of shape (N, input_dim)

        Output:
        - logits for each class
        """
        return self.model(x)
