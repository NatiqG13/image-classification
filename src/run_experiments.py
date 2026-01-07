"""
run_experiments.py
By: Natiq Ghafoor

Purpose:
Runs a side-by-side comparison of MLP and CNN architectures on MNIST and CIFAR-10.

Flow:
1) Load MNIST and CIFAR-10 datasets using torchvision
2) Train several MLP architectures on flattened images
3) Train several CNN architectures on grayscale images
4) Use 3-fold cross-validation to estimate performance stability
5) Retrain each model on the full training set
6) Report final test accuracy for each configuration

Notes:
- This script is intentionally simple and linear so results are easy to follow.
- All models use the same optimizer, learning rate, and number of epochs to
  isolate architectural differences rather than tuning effects.
- Cross-validation is used for comparison only; the final model is trained
  once on the full dataset before testing.
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold

from data_loader import load_data
from train_utils import train, evaluate
from setup import device
from models.mlp_model import MLP
from models.cnn_model import CNN


def run_mlp_and_cnn():
    """
    Main experiment driver.

    Iterates over datasets (MNIST, CIFAR-10), trains multiple MLP and CNN
    architectures using 3-fold cross-validation, then reports final test
    accuracy for each model.
    """

    # Datasets to evaluate. CIFAR is converted to grayscale upstream
    # to keep CNN input channels consistent.
    datasets_list = ['MNIST', 'CIFAR']

    # MLP architectures defined by hidden layer sizes.
    # Images are flattened before being passed into these models.
    mlp_archs = {
        'shallow': [128],
        'medium': [512, 256, 128],
        'deep': [1024, 512, 256, 128, 64]
    }

    # CNN variants implemented in cnn_model.py.
    # These differ mainly in depth, normalization, and regularization.
    cnn_archs = ['baseline', 'enhanced', 'deep']

    for dataset_name in datasets_list:
        # Load dataset-specific information.
        # input_dim is used for MLPs, input_shape is used for CNNs.
        dataset, test_loader, input_dim, input_shape = load_data(
            dataset_name, batch_size=128
        )

        num_classes = 10

        # 3-fold cross-validation for consistent comparison
        kf = KFold(n_splits=3, shuffle=True, random_state=0)

        # MLP training and evaluation
        for name, layers in mlp_archs.items():
            scores = []

            # Cross-validation loop
            for train_idx, val_idx in kf.split(dataset):
                train_loader = DataLoader(
                    Subset(dataset, train_idx),
                    batch_size=128,
                    shuffle=True
                )
                val_loader = DataLoader(
                    Subset(dataset, val_idx),
                    batch_size=128,
                    shuffle=False
                )

                model = MLP(input_dim, layers, num_classes).to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
                loss_fn = nn.CrossEntropyLoss()

                # Train for a small, fixed number of epochs
                for _ in range(5):
                    train(model, train_loader, optimizer, loss_fn, device)

                # Evaluate on validation split
                acc = evaluate(model, val_loader, device)
                scores.append(acc)

            # Report cross-validation performance
            print(
                f"{dataset_name} - MLP {name} | "
                f"CV Acc: {np.mean(scores):.4f} ± {np.std(scores):.4f}"
            )

            # Retrain on the full training set before testing
            model = MLP(input_dim, layers, num_classes).to(device)
            train_loader = DataLoader(dataset, batch_size=128, shuffle=True)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

            for _ in range(5):
                train(model, train_loader, optimizer, loss_fn, device)

            test_acc = evaluate(model, test_loader, device)
            print(f"Test Acc: {test_acc:.4f}")

        # CNN training and evaluation
        for model_type in cnn_archs:
            scores = []

            # Cross-validation loop
            for train_idx, val_idx in kf.split(dataset):
                train_loader = DataLoader(
                    Subset(dataset, train_idx),
                    batch_size=128,
                    shuffle=True
                )
                val_loader = DataLoader(
                    Subset(dataset, val_idx),
                    batch_size=128,
                    shuffle=False
                )

                model = CNN(
                    model_type,
                    num_classes,
                    input_shape=input_shape
                ).to(device)

                optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
                loss_fn = nn.CrossEntropyLoss()

                # CNNs do not require flattening, so is_cnn=True
                for _ in range(5):
                    train(
                        model,
                        train_loader,
                        optimizer,
                        loss_fn,
                        device,
                        is_cnn=True
                    )

                acc = evaluate(model, val_loader, device, is_cnn=True)
                scores.append(acc)

            # Report cross-validation performance
            print(
                f"{dataset_name} - CNN {model_type} | "
                f"CV Acc: {np.mean(scores):.4f} ± {np.std(scores):.4f}"
            )

            # Retrain on the full training set before testing
            model = CNN(
                model_type,
                num_classes,
                input_shape=input_shape
            ).to(device)

            train_loader = DataLoader(dataset, batch_size=128, shuffle=True)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

            for _ in range(5):
                train(
                    model,
                    train_loader,
                    optimizer,
                    loss_fn,
                    device,
                    is_cnn=True
                )

            test_acc = evaluate(model, test_loader, device, is_cnn=True)
            print(f"Test Acc: {test_acc:.4f}")


# Entry point for running all experiments end-to-end
run_mlp_and_cnn()
