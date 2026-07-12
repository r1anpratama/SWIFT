# SWIFT Model Progress Tracker

This document tracks the iterative development of the SWIFT models for Earthquake Early Warning (EEW), including the architecture used, configurations, and evaluation results.

## Model 1 (`model_1.pth`)
- **Architecture**: Multi-Scale 1D CNN + Set Transformer + MDN Head
- **Key Features**: 
  - Standard training using Negative Log-Likelihood (NLL) and PINN Loss.
  - No dynamic time-masking during training.
- **Evaluation Results (Test 2023 - Indonesia Data)**:
  - The model established a baseline performance. The R² score for full waveform (30s) was around `0.50`, but performance significantly dropped on shorter time windows (e.g., 3s, 5s, 7s).

---

## Model 2 (`model_2.pth`)
- **Architecture**: Multi-Scale 1D CNN + Set Transformer + MDN Head + GMPE Residual Learning
- **Key Features**:
  - **Dynamic Time-Masking**: Implemented during training (randomly masking waveforms between 3s and 15s) to force the model to learn early features.
  - **GMPE Residual Learning**: Modified the MDN Head to predict the residual (`delta_mu`) from a physics-based Ground Motion Prediction Equation (GMPE) prior: `mu = delta_mu + GMPE_prior`.
  - **Additional Metadata**: Introduced `lowfreq_acc` as an additional feature in the metadata input.
  - **Cosine Annealing LR**: Replaced ReduceLROnPlateau with CosineAnnealingLR for better convergence.
- **Evaluation Results (Test 2023 - Indonesia Data)**:
  - **3.0s Mask**: R² = -3.1439
  - **5.0s Mask**: R² = -2.9585
  - **7.0s Mask**: R² = -2.7727
  - **10.0s Mask**: R² = -2.4326
  - **15.0s Mask**: R² = -1.8562
  - **30.0s Mask**: R² = -0.6332
- **Deep-Dive Analysis**:
  - The performance degraded significantly compared to the baseline, yielding **negative R² scores**.
  - **Root Cause**: The GMPE equation used as a prior (`gmpe_prior`) is heavily biased for the Indonesian test set (its own R² vs Target PGA is `-0.6700`). By anchoring the model's prediction to `mu = delta_mu + gmpe_prior`, we forced the model to start with a highly erroneous baseline. The neural network could only slightly correct this bias (improving from -0.67 to -0.63 at 30s), but it was fundamentally bottlenecked by the inaccurate prior.

---

## Performance Comparison (R² Score)

| Mask Window | Model 1 (Baseline) | Model 2 (GMPE Residual) |
|-------------|--------------------|-------------------------|
| **3.0s**    | ~0.10              | -3.1439                 |
| **5.0s**    | ~0.20              | -2.9585                 |
| **7.0s**    | ~0.30              | -2.7727                 |
| **30.0s**   | ~0.50              | -0.6332                 |

*Note: Model 1 results are approximate baselines based on previous runs. Model 2 suffered due to a biased GMPE prior.*

## Next Steps (Path to Target R² > 0.8 at 7s)
1. **Remove GMPE Residual Anchoring**: The GMPE prior is too inaccurate for the Indonesian domain. We will revert to direct log-PGA prediction from the MDN or use it as an input feature rather than an anchor.
2. **Implement Loss Function adjustments**: Consider modifying the NLL loss or adding a direct MSE constraint to accelerate convergence.
