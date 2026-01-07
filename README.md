# Image Classification with MLPs and CNNs

This project explores the impact of model architecture on image classification performance by comparing **fully connected neural networks (MLPs)** and **convolutional neural networks (CNNs)** on two standard datasets: **MNIST** and **CIFAR-10**.

The goal is not aggressive hyperparameter tuning, but a controlled, apples-to-apples comparison that highlights *why* CNNs are better suited for image data than MLPs.

---

## Models Implemented

### Multi-Layer Perceptrons (MLPs)
Images are flattened into vectors before being passed into the network.

- **Shallow**: 1 hidden layer
- **Medium**: 3 hidden layers
- **Deep**: 5 hidden layers

Each MLP uses ReLU activations and a final linear classification layer.

---

### Convolutional Neural Networks (CNNs)
CNNs operate directly on image tensors and preserve spatial structure.

- **Baseline**: Two convolutional blocks with max pooling
- **Enhanced**: Batch normalization and dropout for regularization
- **Deep**: Increased depth to capture higher-level features

---

## Datasets

### MNIST
- Handwritten digits (28×28, grayscale)
- Simple dataset that saturates quickly
- Useful for observing convergence behavior

### CIFAR-10
- Natural images across 10 classes (32×32)
- Converted to grayscale for architectural consistency
- Significantly more challenging than MNIST

---

## Training Setup

- **Optimizer**: Adam  
- **Loss**: Cross-entropy  
- **Epochs**: 5  
- **Cross-validation**: 3-fold (training set only)  
- **Hardware**: GPU-accelerated when CUDA is available  

All models use the same optimizer, learning rate, and number of epochs to isolate architectural differences rather than tuning effects.

---

## Results

### MNIST — MLP (Medium)
![MNIST MLP Medium](outputs/mnist_mlp_medium_curves.png)

- Accuracy rapidly approaches ~99%
- Loss decays smoothly
- Demonstrates that even simple architectures perform well on MNIST

---

### CIFAR-10 — CNN (Deep)
![CIFAR CNN Deep](outputs/cifar_cnn_deep_curves.png)

- Slower convergence due to dataset complexity
- CNN significantly outperforms MLPs on CIFAR-10
- Highlights the importance of spatial feature learning

---

## Key Takeaways

- MLPs can perform well on simple, low-resolution datasets like MNIST
- CNNs consistently outperform MLPs on real-world image data
- Increased depth and convolutional structure improve generalization on CIFAR-10
- Architectural choice matters more than hyperparameter tuning for image tasks

---

## How to Run

### Run all experiments (training + evaluation)
```bash
venv\Scripts\activate
python src/run_experiments.py
