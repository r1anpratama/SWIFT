# Project Specific Rules for SWIFT EEW

- **Domain Adaptation Strategy**: When deploying models across different domains (e.g., from dense networks in Taiwan to sparse networks in Indonesia), do NOT use rigid physical equations (like local GMPEs) as direct anchors (`mu = delta_mu + GMPE_prior`) because it introduces heavy bias. Instead, use them as input features and apply direct optimization constraints (like `MSELoss`) alongside the primary loss (e.g., `NLLLoss`).
- **Dynamic Masking and Padding**: When creating time-window dynamic masking on waveform data, always ensure that values beyond the cutoff index are explicitly zero-padded.
- **Model Training Tracking**: 
  - Save progress and model iterations incrementally in `progress.md`.
  - Plot the validation loss curve during evaluation to track `NLL` + `MSE` performance metrics.
  - Automatically update `README.md` to reflect any core architecture modifications.
