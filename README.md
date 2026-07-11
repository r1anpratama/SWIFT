
# SWIFT: Seismic Waveform-based Inference for Fast warnings in Taiwan & Indonesia

**SWIFT (E4-v2)** is a state-of-the-art Earthquake Early Warning (EEW) deep learning model engineered to accurately predict the Peak Ground Acceleration (PGA) and intensity of incoming earthquakes in real-time. Designed specifically to overcome extreme domain shifts and spatial network sparsity, SWIFT successfully bridges the gap between dense sensor networks (e.g., Taiwan) and sparse sensor architectures (e.g., Indonesia).

## Key Innovations

1. **Physics-Informed Deep Learning (PIDL)**: 
   Replaces rigid empirical Ground Motion Prediction Equations (GMPEs) with Soft-PINN Monotonicity Constraints. The model uses PyTorch Autograd to intrinsically respect geometric spreading ($\frac{\partial \text{PGA}}{\partial \text{Distance}} < 0$) and magnitude scaling ($\frac{\partial \text{PGA}}{\partial M_w} > 0$).
2. **Mixture Density Network (MDN)**:
   Employs Laplace Mixture Distributions to output probabilistic PGA predictions ($\mu$, $b$, $\pi$), delivering crucial *aleatoric uncertainty* metrics essential for risk-based EEW decision-making.
3. **Enhanced Set Transformer (ISAB)**:
   Utilizes an Induced Set Attention Block (ISAB) with fixed $M=16$ inducing points. This creates an information bottleneck that prevents the network from overfitting to the dense geometries of Taiwan's seismic network, allowing seamless generalization to Indonesia's sparse networks.
4. **Multi-Scale CNN Encoder**:
   Parallel 1D Convolution branches (Kernels 7, 15, 31) capture both high-frequency localized shaking and low-frequency long-period energies simultaneously.
5. **Dynamic EEW Features**:
   Calculates traditional EEW parameters like $P_d$ (Peak Displacement), $CVAV$ (Cumulative Absolute Velocity), and $\tau_p$ (Predominant Period) dynamically from the time-windowed waveform matrix.

## Directory Structure
- `models/`: Neural network architecture components (CNN Extractor, Enhanced Set Transformer, SWIFT Model).
- `utils/`: Core utilities including the HDF5 DataLoader and Physics Loss algorithms.
- `configs/`: YAML configuration files defining hyperparameters and thresholds.
- `data_analysis/`: Scripts and notebooks for Exploratory Data Analysis (EDA) on the HDF5 datasets.
- `output/`: Generated model checkpoints and evaluation logs.

## Quick Start

### 1. Requirements
Ensure you have PyTorch and standard scientific libraries installed.
```bash
pip install torch pandas numpy h5py pyyaml scikit-learn
```

### 2. Training the Model
Configure the hyperparameters in `configs/swift.yaml`. To initiate the training pipeline:
```bash
python train.py
```

### 3. Evaluation
To calculate regression metrics ($R^2$) and classification metrics (Precision, Recall, F1 for $MMI > 5$) on the validation dataset:
```bash
python evaluate.py
```

## Disclaimer
This project is currently developed as part of an advanced research thesis for real-time earthquake prediction across diverse tectonic regimes.
