# TinyViT vs CNN on CIFAR-10

A deep learning project that compares a Convolutional Neural Network (CNN) with a Tiny Vision Transformer (TinyViT) for image classification on the CIFAR-10 dataset.

This project also includes multiple analysis tools such as attention visualization, confusion matrix, t-SNE feature analysis, and model complexity comparison.

---

# Project Overview

The goal of this project is to analyze the differences between CNN-based and Transformer-based architectures for image classification.

The following models are implemented and compared:

- Baseline CNN
- Tiny Vision Transformer (TinyViT)

We analyze the models from multiple perspectives:

- classification performance
- feature representation
- attention behavior
- computational complexity

---

# Dataset

Dataset used:

CIFAR-10

Classes:

```
airplane
automobile
bird
cat
deer
dog
frog
horse
ship
truck
```

---

# Results

| Model | Test Accuracy |
|------|------|
| CNN Baseline | 85.7% |
| TinyViT | 77.7% |

TinyViT achieves competitive performance with the CNN while using transformer-based attention mechanisms.

---

# Model Complexity

| Model | Parameters | FLOPs |
|------|------|------|
| CNN Baseline | ~1.15M | ~154M |
| TinyViT | ~2.69M | ~194M |
| ViT Base | ~86M | 12.02G |

TinyViT provides a good balance between accuracy and computational cost.

---

# Analysis Tools Implemented

This project includes several analysis modules.

## 1 Attention Visualization

Visualizes the attention maps from the Vision Transformer to understand which image regions influence predictions.

---

## 2 Attention Rollout

Implements attention rollout to propagate attention through transformer layers.

This allows us to see global attention across the entire network.

---

## 3 Confusion Matrix

Shows class-wise prediction performance for both models.

---

## 4 t-SNE Feature Visualization

Projects high-dimensional feature embeddings into 2D to analyze feature separability.

---

## 5 Misclassification Visualization

Displays incorrectly classified images to better understand model failure cases.

---

# Installation

Clone the repository:

```bash
git clone https://github.com/MahdisHassani/tinyvit-vs-cnn-cifar10.git
cd tinyvit-vs-cnn-cifar10
```

Install dependencies:

```
pip install -r requirements.txt
```

---

# Training

Train the CNN model:

```
python training/train_cnn.py
```

Train the Vision Transformer:

```
python training/train_vit.py
```

---

# Running Analysis

Confusion Matrix:

```
python analysis/confusion_matrix.py
```

t-SNE Visualization:

```
python analysis/tsne_visualization.py
```

Attention Visualization:

```
python analysis/visualize_attention.py
```

Attention Rollout:

```
python analysis/attention_rollout.py
```

Misclassification Visualization:

```
python analysis/visualize_misclassifications.py
```

---


# Example Results

## Confusion Matrix

<p align="center">
  <img src="results/confusion_matrix.png" width="800"/>
</p>

## t-SNE Visualization

<p align="center">
  <img src="results/tsne.png" width="800"/>
</p>

## Attention Rollout

<p align="center">
  <img src="results/attention_rollout.png" width="600"/>
</p>

---

# Key Takeaways

CNNs are efficient and strong baselines for small datasets.

Vision Transformers provide powerful attention mechanisms and competitive performance even on small images when properly designed.

TinyViT offers a lightweight transformer alternative suitable for limited hardware environments.
