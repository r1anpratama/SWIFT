<div align="center">

<img src="assets/swift_logo.png" alt="SWIFT logo" width="280">

# SWIFT

**Seismic Warning Inference via Fast Transformers**

Multi-station ground-motion prediction for earthquake early warning in Indonesia

![Python 3.8](https://img.shields.io/badge/Python-3.8-3776AB?logo=python&logoColor=white)
![PyTorch 2.4](https://img.shields.io/badge/PyTorch-2.4-EE4C2C?logo=pytorch&logoColor=white)
![License MIT](https://img.shields.io/badge/License-MIT-2563EB)

</div>

SWIFT reads the first 3 to 15 seconds of an earthquake at all triggered stations together and predicts the peak ground
acceleration (PGA) at each of them, with its uncertainty. This repository contains the code of the paper

> Pratama, R., Chan, C.-H., Chen, Y.-H., Wu, Y.-M., & Rudyanto, A. *SWIFT: A Multi-Station Deep Learning Framework for
> Ground-Motion Prediction in Earthquake Early Warning Systems for Indonesia* (in preparation).

```mermaid
flowchart LR
    W["Accelerograms<br>3 components, 100 Hz"] --> C["CNN<br>one station at a time"]
    C --> T["Transformer<br>all stations together"]
    F["Station features<br>location, Vs30,<br>early P-wave parameters"] --> T
    T --> M["Mixture density network<br>5 Gaussians"]
    M --> P["log10 PGA per station<br>with uncertainty"]
```

## Results

Test set: 202 Indonesian earthquakes of 2022, used neither for training nor for validation. Means ± standard deviations over five runs.

| Model | Training data | RMSE, 3 s | RMSE, 13 s | Recall of MMI V+, 13 s |
|---|---|---|---|---|
| **SWIFT Transfer** | Taiwan (TSMIP), then Indonesia (BMKG) | **0.328&nbsp;±&nbsp;0.007** | **0.226&nbsp;±&nbsp;0.004** | **0.74&nbsp;±&nbsp;0.04** |
| SWIFT Indonesia-Only | Indonesia (BMKG) | 0.348&nbsp;±&nbsp;0.012 | 0.230&nbsp;±&nbsp;0.004 | 0.53&nbsp;±&nbsp;0.04 |
| Adapted TT-SAM (one run) | Indonesia (BMKG) | 0.550 | 0.444 | 0.00 |

RMSE in log10 units of PGA; 3 s and 13 s are the times after the first P-wave arrival. The gain in recall concerns mainly
records whose shaking has already exceeded the MMI V threshold; for shaking still to come, the two SWIFT configurations
perform similarly.

## Repository structure

```text
SWIFT/
├── data/            datasets go here                 → data/README.md
├── src/swift_eew/   the SWIFT model and its library
├── training/        scripts that train the models
├── models/          trained models go here           → models/README.md
├── evaluation/      scripts that test the models
├── results/         predictions, tables, and figures → results/README.md
├── baselines/       Adapted TT-SAM, the model used for comparison
└── tests/           unit tests
```

The work flows from top to bottom: `data/` → `training/` → `models/` → `evaluation/` → `results/`.

| File in `src/swift_eew/` | Content |
|---|---|
| `model.py` | the network: CNN, Transformer, and mixture density network |
| `data.py` | event catalog, data splits, and model input |
| `loss.py`, `training.py` | loss function and training loop |
| `inference.py` | predictions of a trained model |
| `constants.py`, `paths.py` | fixed settings and folder locations |

## Installation

```bash
git clone https://github.com/r1anpratama/SWIFT.git
cd SWIFT
conda env create -f environment.yml
conda activate swift
pytest tests
```

The environment file pins the versions used for the paper (CUDA 11.8, NVIDIA RTX 3090). To use only the model, run
`pip install -e .` instead. The tests use synthetic data and need no download.

## Predict your own events

Put a trained model in `models/` ([list](models/README.md)) and your events in `data/`
([file layout](data/README.md#file-layout)), then:

```python
from swift_eew.data import load_catalog
from swift_eew.inference import predict
from swift_eew.training import load_model

path = 'data/my_events.hdf5'
model = load_model('models/transfer_s3.pt', device='cuda')
table = predict({'transfer_s3': model}, path, load_catalog(path).index, horizons=(3.0, 7.0, 13.0), device='cuda')
table['pga_cm_s2'] = 100 * 10 ** table['mean']
print(table[['event', 'station', 'horizon', 'mean', 'var', 'pga_cm_s2']])
```

The table has one row per event, horizon, and triggered station. `mean` and `var` are the mean and variance of
log10 PGA (m/s²). Use `device='cpu'` without a GPU.

## Reproduce the paper

1. **Data.** Put the datasets in `data/`. [`data/README.md`](data/README.md) lists the files and where to get them.
2. **Models.** The trained models are not part of this repository. Train them (about 5 h for the main pretraining and
   30 min per fine-tuning run on an RTX 3090); the checkpoints go to `models/`:
   ```bash
   bash training/train_all.sh
   ```
3. **Evaluation.** Compute the predictions, then every table and figure:
   ```bash
   bash evaluation/run_all.sh
   ```
4. **Results.** [`results/README.md`](results/README.md) shows which file is which table or figure of the paper.

Retraining does not repeat a run exactly, because GPU operations are not deterministic, so expect small differences from
the numbers of the paper. To keep the large folders elsewhere, set `SWIFT_DATA_DIR`, `SWIFT_MODELS_DIR`, and
`SWIFT_RESULTS_DIR`.

## Citation

Please cite the paper; until it is published, cite this repository
([`CITATION.cff`](CITATION.cff), or "Cite this repository" on GitHub).

## License

MIT ([`LICENSE`](LICENSE)), except `baselines/ttsam/`, which contains code of
[TT-SAM](https://github.com/JasonChang0320/TT-SAM) and is licensed under GPL-3.0.

This is research code. It has not been tested in an operational warning system.
