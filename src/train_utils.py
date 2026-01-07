"""
train_utils.py
By: Natiq Ghafoor

Purpose:
Provides shared training and evaluation utilities for both MLP and CNN models.

Notes:
- MLPs expect flattened input, while CNNs operate on image tensors.
- The `is_cnn` flag keeps this logic explicit without duplicating code.
- These functions are intentionally minimal to keep the training loop readable.
"""

import torch


def train(model, dataloader, optimizer, loss_fn, device, is_cnn=False):
    """
    Runs one training epoch for a given model.

    Parameters:
    - model: PyTorch model (MLP or CNN)
    - dataloader: DataLoader providing training batches
    - optimizer: optimizer used for weight updates
    - loss_fn: loss function (e.g., cross-entropy)
    - device: CPU or GPU device
    - is_cnn: whether the model expects image tensors (True) or flattened inputs (False)
    """

    model.train()

    for x, y in dataloader:
        # Move data to the appropriate device
        x, y = x.to(device), y.to(device)

        # MLPs require flattened input; CNNs do not
        if not is_cnn:
            x = x.view(x.size(0), -1)

        optimizer.zero_grad()

        out = model(x)
        loss = loss_fn(out, y)

        loss.backward()
        optimizer.step()


def evaluate(model, dataloader, device, is_cnn=False):
    """
    Evaluates a model on a validation or test set.

    Parameters:
    - model: PyTorch model (MLP or CNN)
    - dataloader: DataLoader providing evaluation batches
    - device: CPU or GPU device
    - is_cnn: whether the model expects image tensors (True) or flattened inputs (False)

    Returns:
    - accuracy over the provided dataset
    """

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)

            # Match input shape to the model type
            if not is_cnn:
                x = x.view(x.size(0), -1)

            out = model(x)
            preds = out.argmax(dim=1)

            correct += (preds == y).sum().item()
            total += y.size(0)

    return correct / total
