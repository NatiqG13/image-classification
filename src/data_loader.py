"""
data_loader.py
By: Natiq Ghafoor

Purpose:
Handles dataset loading and preprocessing for MNIST and CIFAR-10.

Notes:
- MNIST is loaded as-is since it is already grayscale.
- CIFAR-10 is explicitly converted to grayscale so CNN architectures
  remain consistent across datasets.
- This function returns both flattened dimensions (for MLPs) and
  image shapes (for CNNs) to keep model code simple.
"""

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def load_data(name, batch_size=128):
    """
    Loads a dataset and returns training data along with test loaders
    and shape metadata.

    Parameters:
    - name: dataset identifier ('MNIST' or 'CIFAR')
    - batch_size: batch size used for test evaluation

    Returns:
    - train_data: full training dataset (used for CV splits)
    - test_loader: DataLoader for the held-out test set
    - input_dim: flattened input size (for MLP models)
    - input_shape: image shape (for CNN models)
    """

    if name == 'MNIST':
        # MNIST images are already grayscale and 28x28
        transform = transforms.Compose([
            transforms.ToTensor()
        ])

        train_data = datasets.MNIST(
            root='./data',
            train=True,
            download=True,
            transform=transform
        )

        test_data = datasets.MNIST(
            root='./data',
            train=False,
            download=True,
            transform=transform
        )

        input_dim = 28 * 28
        input_shape = (1, 28, 28)

    elif name == 'CIFAR':
        # CIFAR-10 images are converted to grayscale to match CNN design
        transform = transforms.Compose([
            transforms.Grayscale(),
            transforms.ToTensor()
        ])

        train_data = datasets.CIFAR10(
            root='./data',
            train=True,
            download=True,
            transform=transform
        )

        test_data = datasets.CIFAR10(
            root='./data',
            train=False,
            download=True,
            transform=transform
        )

        input_dim = 32 * 32
        input_shape = (1, 32, 32)

    else:
        raise ValueError(f"Unsupported dataset: {name}")

    # Test loader is created here since it is never split
    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False
    )

    return train_data, test_loader, input_dim, input_shape
