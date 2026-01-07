"""
cnn_model.py
By: Natiq Ghafoor

Purpose:
Defines multiple convolutional neural network (CNN) architectures used to
classify MNIST and CIFAR-10 images.

Architecture:
- baseline: simple 2-layer CNN with pooling
- enhanced: baseline CNN with batch normalization and dropout
- deep: deeper CNN with additional convolutional layers

Notes:
- All CNNs operate on single-channel (grayscale) images.
- CIFAR-10 is explicitly converted to grayscale upstream to keep architectures consistent.
- The fully connected layer size is computed dynamically based on the input shape,
  so the same model code works for both MNIST and CIFAR-10.
"""

import torch
import torch.nn as nn


class CNN(nn.Module):
    """
    Convolutional Neural Network wrapper supporting multiple architecture variants.

    The architecture is selected using the `model_type` argument, while the
    final classification layer is automatically sized based on the input shape.
    """

    def __init__(self, model_type, num_classes, input_shape):
        super().__init__()

        # Store input shape so we can compute the flattened feature size dynamically
        self.input_shape = input_shape

        # Baseline CNN:
        # Two convolutional layers with ReLU and max pooling.
        # This serves as a simple reference model.
        if model_type == 'baseline':
            self.conv = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2)
            )

        # Enhanced CNN:
        # Adds batch normalization and dropout to reduce overfitting and
        # stabilize training compared to the baseline.
        elif model_type == 'enhanced':
            self.conv = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout(0.25),
                nn.Conv2d(32, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout(0.25)
            )

        # Deep CNN:
        # Introduces an additional convolutional block to capture more
        # complex spatial features, which is especially useful for CIFAR-10.
        elif model_type == 'deep':
            self.conv = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(32, 64, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout(0.25),
                nn.Conv2d(64, 128, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout(0.25)
            )

        else:
            raise ValueError(f"Unknown CNN model type: {model_type}")

        # Flatten layer shared across all architectures
        self.flatten = nn.Flatten()

        # Fully connected layer.
        # The input dimension is computed dynamically so this model
        # adapts cleanly to different image sizes.
        self.fc = nn.Linear(self._get_flatten_dim(), num_classes)

    def _get_flatten_dim(self):
        """
        Computes the number of features after the convolutional stack.

        This avoids hardcoding dimensions and ensures the model works
        for both MNIST (28x28) and CIFAR-10 (32x32) inputs.
        """
        with torch.no_grad():
            dummy = torch.zeros(1, *self.input_shape)
            x = self.conv(dummy)
            x = self.flatten(x)
        return x.shape[1]

    def forward(self, x):
        """
        Forward pass through the CNN.

        Input:
        - x: batch of grayscale images with shape (N, 1, H, W)

        Output:
        - logits for each class
        """
        x = self.conv(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x
