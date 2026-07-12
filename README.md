<div align="center">
  <img src="assets/swift_logo.png" alt="SWIFT Logo" width="300" style="border-radius: 15px; margin-bottom: 20px; box-shadow: 0 4px 14px 0 rgba(0,0,0,0.39);"/>

  # SWIFT
  **Seismic Waveform-based Inference for Fast warnings in Taiwan & Indonesia**

  [![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
  [![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
  [![Deep Learning](https://img.shields.io/badge/Deep_Learning-Physics_Informed-000000?style=for-the-badge&logo=keras&logoColor=white)](#)
  [![Status](https://img.shields.io/badge/Status-Active_Research-brightgreen?style=for-the-badge)](#)
</div>

<br>

**SWIFT** is a state-of-the-art **Earthquake Early Warning (EEW)** deep learning model engineered to accurately predict the **Peak Ground Acceleration (PGA)** and shaking intensity of incoming earthquakes in real-time. 

**Repository Description**: This repository contains the PyTorch implementation of the SWIFT model. It bridges the gap between dense sensor networks (e.g., Taiwan) and sparse sensor architectures (e.g., Indonesia) using a hybrid Multi-Scale CNN and Transformer architecture combined with Mixture Density Networks (MDN) and physics-informed domain adaptation (MSE constraints) to overcome extreme domain shifts.

---

## 🚀 Key Innovations

| Feature | Description |
| :--- | :--- |
| 🌍 **Physics-Informed Deep Learning (PIDL)** | Replaces rigid empirical Ground Motion Prediction Equations (GMPEs) with **Soft-PINN Monotonicity Constraints**. The model uses PyTorch Autograd to intrinsically respect geometric spreading ($\frac{\partial \text{PGA}}{\partial \text{Distance}} < 0$) and magnitude scaling ($\frac{\partial \text{PGA}}{\partial M_w} > 0$). |
| 📊 **Mixture Density Network (MDN)** | Employs Laplace Mixture Distributions to output probabilistic PGA predictions ($\mu$, $b$, $\pi$), delivering crucial *aleatoric uncertainty* metrics essential for risk-based EEW decision-making. |
| 🧠 **Enhanced Set Transformer (ISAB)** | Utilizes an **Induced Set Attention Block (ISAB)** locked at $M=16$ points. This information bottleneck prevents overfitting to dense geometries, allowing seamless generalization to sparse networks. Powered by `SwiGLU` activations for superior representation. |
| 🌊 **Multi-Scale CNN Encoder** | Parallel 1D Convolution branches (Kernels `7`, `15`, `31`) capture both high-frequency localized shaking and low-frequency long-period energies simultaneously. |
| ⚡ **Dynamic EEW Features** | Calculates traditional EEW parameters like $P_d$ (Peak Displacement), $CVAV$ (Cumulative Absolute Velocity), and $\tau_p$ (Predominant Period) dynamically from the time-windowed waveform matrix. |

---

## 📂 Directory Structure

```text
SWIFT/
├── assets/          # Images and branding assets
├── configs/         # YAML configuration files (Hyperparameters & Thresholds)
├── data_analysis/   # Jupyter Notebooks and scripts for EDA on HDF5 datasets
├── models/          # Neural Network architecture components
│   ├── cnn_extractor.py
│   ├── transformer.py
│   └── swift_model.py
├── output/          # Generated model checkpoints and evaluation logs
├── utils/           # Core utilities
│   ├── data_loader.py    # HDF5 Loader with Synthetic Sparsification
│   └── physics_loss.py   # MDN and PIDL autograd logic
├── train.py         # Main Training Engine
└── evaluate.py      # Validation and Metrics Pipeline
```

---

## 💻 Quick Start

### 1. Requirements
Ensure you have a configured virtual environment (e.g., Conda) with PyTorch and standard scientific libraries installed.
```bash
pip install torch pandas numpy h5py pyyaml scikit-learn
```

### 2. Training the Model
Configure the hyperparameters in `configs/swift.yaml`. To initiate the training engine:
```bash
python train.py
```
*The training engine features an elegant console display tracking Loss, NLL, PINN constraints, and Classification scores.*

### 3. Evaluation
To calculate regression metrics ($R^2$) and classification metrics (Precision, Recall, F1 for $MMI > 5$) on the validation dataset:
```bash
python evaluate.py
```

---

## 📜 Disclaimer
*This project is currently developed as part of an advanced research thesis for real-time earthquake prediction across diverse tectonic regimes. It is not intended for operational life-safety deployment without extensive real-world validation.*
