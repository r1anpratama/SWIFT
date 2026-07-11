# ADR 001: Analysis of Previous Experiments (hermes_swift & new_swift)

## Context
Previous experiments in `hermes_swift` and `new_swift` failed to achieve the target of $R^2 \ge 0.8$ at 7 seconds for the Indonesian dataset. The main gaps identified were:
- **Data Sparsity**: Indonesian data has significantly fewer stations (mean ~10, median 8) compared to Taiwan (mean ~39). 
- **Model Architecture**: The prior E4 model used an Induced Set Attention Block (ISAB) with $M=32$, which overfitted or generated "global attention over-noise" for the sparse Indonesian data.
- **Signal Processing**: A single-kernel CNN failed to capture multi-scale frequencies (P-wave ~8Hz vs S-wave 0.5-2Hz).
- **Physics Constraint**: The model lacked physics constraints, sometimes predicting negative PGA for large events.

## Key Learnings from `new_swift`
To hit the $R^2 \ge 0.8$ at 7s target, the following techniques have proven promising and must be incorporated:
1. **MultiScaleCNNEncoder**: Use 3 streams (kernels 7, 15, 31) + SE Channel Attention to capture diverse frequencies.
2. **Transformer Modifications**: 
   - Use **SwiGLU** for the Feed-Forward Network (FFN).
   - Incorporate **SpatialAttention** (spatial bias from lat, lon, Vs30).
   - Reduce **ISAB $M=16$** (or dynamic based on station count) to match Indonesian data sparsity.
   - Use Optuna best params: `d_model=500`, `n_heads=4`, `layers=4`, `lr=1e-4`.
3. **Loss Functions**: Combine Laplace NLL with a physics constraint (GMPE loss) and an `underpred_loss` to penalize under-predictions.
4. **Synthetic Sparsification**: During training (especially on dense datasets like Taiwan), randomly drop stations to simulate the sparsity of the Indonesian network (e.g., sample 8, 15, or 25 stations).
5. **Multi-tasking**: Add a Binary Classification Head for $MMI \ge VI$ to explicitly compute Precision, Recall, and F1 metrics alongside the regression head.

## Decision
For `swift_v2`, we will adopt the **E4-v2 Enhanced Set Transformer** architecture. We will strictly implement:
- MultiScaleCNNEncoder for waveform feature extraction.
- A sparse-friendly Set Transformer (ISAB $M=16$, SwiGLU, Spatial Bias).
- A 3-stage training strategy (Pretrain with sparsification -> Finetune -> Joint balanced).
- Multi-task loss (Laplace NLL + GMPE Physics + Classification BCE).
