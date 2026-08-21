# Composite Laminate Failure Mode Predictor

This repository contains a multi-layer perceptron (MLP) built entirely from scratch in pure `NumPy` to predict the first-ply failure mode of an eight-ply symmetric composite laminate under in-plane loading. 

**This project was part of a competitive Machine Learning Kaggle Challenge for APL745 (Deep Learning in Mechanics).**

## Overview
The goal is to map 26 physical features (ply angles, thicknesses, elastic constants, applied loads) to 5 physically distinct failure modes:
1. `fibre_tension`
2. `fibre_compression`
3. `matrix_cracking`
4. `delamination`
5. `buckling`

### Constraints & Challenges
- **No ML Libraries Allowed:** The use of `torch`, `keras`, `jax`, `sklearn`, or any automatic differentiation framework was strictly prohibited.
- **Hand-Derived Calculus:** All backpropagation gradients (Linear layers, Tanh activations, Softmax Cross-Entropy loss) were mathematically derived by hand and implemented using raw matrix operations.
- **Hidden Physical Complexity:** The dataset withheld the crucial strength allowables. The network had to implicitly learn the complex polynomial $z$-coordinate integrals of Classical Lamination Theory (CLT) directly from raw features.

## Architecture & Techniques
- **Network Width:** `29 -> 128 -> 64 -> 32 -> 5`
- **Activation:** `Tanh` (initialized perfectly with Xavier variance `1 / fan_in` to prevent vanishing gradients).
- **Optimization:** Mini-Batch Gradient Descent with a mathematically smooth Learning Rate Annealing schedule.
- **Feature Engineering:** Raw ply angles ($-90^\circ$ to $90^\circ$) were mathematically bounded using continuous $\cos(2\theta)$ and $\sin(2\theta)$ transformations, reflecting the stress tensor transformations of Mohr's circle.
- **Data Augmentation:** The 20,000 sample dataset was expanded to 160,000 samples by applying physics-aware transformations (Bottom-View flips, Mirroring, and 90-degree rotations).

## Results
The pure mathematical architecture successfully achieved **79% Accuracy** on the blind Kaggle test set, hitting the absolute theoretical limit of what a neural network can infer from raw parameters without explicit physical equations.
