# ADR 002: Physics-Informed Strategy for Mixed-Source Data

## Context
In our `E4-v2` plan, we initially proposed using an empirical Ground Motion Prediction Equation (GMPE) loss (e.g., Akkar-Bommer, Zhao) to constrain the deep learning model and penalize under-predictions for large earthquakes. 
However, a critical seismological issue arises: GMPEs are strictly defined based on the earthquake's source mechanism (e.g., crustal, subduction interface, subduction intraslab). Our dataset (mixing Taiwan and Indonesia) does not have reliable explicit source labels for every event. Applying a mismatched GMPE would force the neural network to learn incorrect, biased physical laws.

## Literature Review: PINNs in EEW
Recent literature on Physics-Informed Neural Networks (PINNs) and Physics-Informed Deep Learning (PIDL) offers robust solutions for Ground Motion Prediction (GMP) when empirical labels are missing:

1. **Universal Wave Physics over Empirical GMPEs**:
   Rather than constraining the output to match an empirical GMPE curve, PINNs constrain the internal latent space or output gradients to obey partial differential equations (like 1D/2D seismic wave equations or geometric spreading laws $1/R$). This physical law is universal and does not depend on subjective source classification.
   
2. **Latent Source Disentanglement**:
   Advanced architectures use Variational Autoencoders (VAEs) or feature extractors to inherently map the waveform into a latent space. The model automatically learns to separate source mechanisms (e.g., recognizing the high-frequency nature of intraslab vs low-frequency interface) directly from the early P-wave, and applies physics scaling conditionally.
   
3. **Monotonicity & Geometric Spreading (Soft Physical Constraints)**:
   Instead of a strict target PGA value from a GMPE, models use a **"Soft Physical Penalty"**. The penalty enforces that:
   - $\frac{\partial \text{PGA}}{\partial \text{Distance}} < 0$ (PGA must decay over distance, geometric spreading).
   - $\frac{\partial \text{PGA}}{\partial \text{Magnitude}} > 0$ (PGA must increase with magnitude).
   These monotonic constraints enforce the *shape* of the physics without requiring a hard empirical equation.

## Decision
We will abandon the hard empirical GMPE loss and adopt a **Soft Physics-Informed Deep Learning (PIDL)** approach:
1. **Implicit Attenuation via Spatial Attention**: We will rely on our Set Transformer's `SpatialBias` to learn the data-driven attenuation.
2. **Monotonic Physics Penalty**: We will implement a custom loss function that computes the gradient of the predicted PGA with respect to epicentral distance and magnitude. If the model predicts a higher PGA for a farther station (all else being equal) or a lower PGA for a higher magnitude, it will be heavily penalized.
3. **Under-prediction Penalty**: We will retain the asymmetric `underpred_loss` for $MMI \ge VI$ to solve the class imbalance problem safely.

## Consequences
- **Pros**: The model won't be biased by incorrect source classifications. It remains universally applicable across Taiwan and Indonesia.
- **Cons**: Implementing monotonic gradient penalties requires `torch.autograd.grad` during the training loop, which slightly increases computational overhead.
