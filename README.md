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

## Trained models

The checkpoints (43 files, 9.5 GB) will be available at Zenodo (DOI to be added). Place them in `runs/`.

| File | Model |
|---|---|
| `transfer_s{0..4}.pt` | SWIFT Transfer, five runs |
| `indonesia_only_s{0..4}.pt` | SWIFT Indonesia-Only, five runs |
| `pretrain_100sta.pt`, `pretrain_20sta.pt` | pretrained on TSMIP with at most 100 or 20 stations per event |
| `transfer20_*`, `*_uniform_*` | ablations of Section 3.4 |
| `adapted_ttsam.pt` | Adapted TT-SAM |

The figures of the paper show the runs `transfer_s3` and `indonesia_only_s0`.

## Prediction

```python
from swift_eew.data import load_catalog
from swift_eew.inference import predict
from swift_eew.training import load_model

path = 'data/my_events.hdf5'  # layout: see Data
model = load_model('runs/transfer_s3.pt', device='cuda')
table = predict({'transfer_s3': model}, path, load_catalog(path).index, horizons=(3.0, 7.0, 13.0), device='cuda')
table['pga_cm_s2'] = 100 * 10 ** table['mean']
print(table[['event', 'station', 'horizon', 'mean', 'var', 'pga_cm_s2']])
```

The table has one row per event, horizon, and triggered station. `mean` and `var` are the mean and variance of
log10 PGA (m/s²). Use `device='cpu'` without a GPU.

## Data

| Network | Events (training / validation / test) | Access |
|---|---|---|
| TSMIP, Taiwan, 1999–2019 | 904 / 226 / 129 (2016) | 2016: [Zenodo](https://doi.org/10.5281/zenodo.18885307) (Chen, 2026); other years: [GDMS](https://gdms.cwa.gov.tw) of the Central Weather Administration |
| BMKG, Indonesia, 2017–2025 | 1,064 / 267 / 202 (2022) | from BMKG upon reasonable request |

The preprocessing is described in Section 2.1 of the paper and is not part of this repository. The public file of the
2016 events is sampled at 200 Hz and prepared for TT-SAM, so it must first be converted to the layout below.

<details>
<summary><b>File layout</b></summary>

<br>

Each HDF5 file holds one group per event, `data/<source>_<EQ_ID>/` (`tsmip_...` for Taiwan), with one row per station:

| Dataset | Content |
|---|---|
| `acc_traces`, `vel_traces`, `dis_traces` | 30 s at 100 Hz, starting 5 s before the first P arrival (m/s², m/s, m) |
| `pga` | log10 of the peak three-component acceleration (m/s²) |
| `pga_time`, `p_picks` | time of the PGA and P arrival (samples) |
| `Vs30` | m/s, 0 if unknown |
| `station_location` | latitude, longitude, elevation |
| `station_name` | station code |

The pandas table `metadata/event_metadata` holds the event catalog.

| File | Content |
|---|---|
| `combined_dataset_100hz.hdf5` | all TSMIP and BMKG events |
| `cianjur_event.hdf5`, `flores_event.hdf5` | Cianjur earthquake of 2022 and Flores earthquake of 2026 |
| `EEW_2017_2025_Vs30_integral.hdf5` | BMKG records in the TT-SAM layout, only to train Adapted TT-SAM |

</details>

## Reproducing the paper

```bash
bash scripts/train_all.sh      # optional: about 5 h for the main pretraining, 30 min per fine-tuning run (RTX 3090)
bash scripts/run_analysis.sh   # predictions, then every table and figure
```

Both need the datasets above; `run_analysis.sh` also needs the checkpoints. The folders are `data/`, `runs/`, and
`results/`, or those set in `SWIFT_DATA_DIR`, `SWIFT_RUNS_DIR`, and `SWIFT_RESULTS_DIR`. With the published checkpoints,
the analysis returns the numbers of the paper; retraining does not repeat a run exactly, because GPU operations are
not deterministic.

<details>
<summary><b>Which script makes which figure or table</b></summary>

<br>

| Script in `analysis/` | Paper |
|---|---|
| `data_figures.py` | Figures 1, 2, and 3 |
| `accuracy.py` | Figures 5 and 6, Tables 1 and S1 |
| `detection.py` | Figures 7 and 8 |
| `bootstrap.py` | Table 2 |
| `ablations.py` | Figures 9 and S1 |
| `shakemaps.py` | Figures 10 and 11 |
| `probabilistic.py` | Figures S2 and S3, Tables S2 and S3 |
| `pretraining_test.py` | Figures S4 and S5 (pretrained model on the TSMIP events of 2016) |
| `baselines.py` | Table S4 |
| `station_terms.py` | Table S5 |
| `feature_perturbation.py` | use of the station features (Section 2.4.2) |

Figure 4, the model architecture, was drawn by hand.

</details>

## Repository layout

| Folder | Content |
|---|---|
| `swift_eew/` | the model, data loading, loss, training, and inference |
| `scripts/` | pretraining, fine-tuning, and prediction from the command line |
| `analysis/` | figures and tables of the paper |
| `baselines/ttsam/` | Adapted TT-SAM |
| `tests/` | unit tests |

## Citation

Please cite the paper; until it is published, cite this repository
([`CITATION.cff`](CITATION.cff), or "Cite this repository" on GitHub).

## License

MIT ([`LICENSE`](LICENSE)), except `baselines/ttsam/`, which contains code of
[TT-SAM](https://github.com/JasonChang0320/TT-SAM) and is licensed under GPL-3.0.

This is research code. It has not been tested in an operational warning system.
