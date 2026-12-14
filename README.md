<p align="center"><img src="assets/swift_logo.png" alt="SWIFT logo" width="260"></p>

# SWIFT: Seismic Warning Inference via Fast Transformers

Code for the paper *SWIFT: A Multi-Station Deep Learning Framework for Ground-Motion Prediction in Earthquake Early Warning Systems for Indonesia*
(Pratama et al., in preparation; DOI to be added).

SWIFT predicts the peak ground acceleration (PGA) at every triggered station of a seismic network from the first
seconds of three-component accelerograms. A 1-D CNN encodes each waveform, a Transformer exchanges information
between the stations of an event, and a mixture density network returns a five-component Gaussian mixture of
log10 PGA per station. The paper compares two configurations trained under one recipe on the sparse Indonesian BMKG
network:

- **SWIFT Indonesia-Only**: trained from random weights;
- **SWIFT Transfer**: pretrained on the dense Taiwanese TSMIP network, then fine-tuned.

Adapted TT-SAM (Chen et al., 2026) serves as an external baseline.

## Repository layout

```
swift_eew/            Python package
  constants.py        sampling, horizons, test years, MMI thresholds, input feature columns
  paths.py            data and output folders (environment variables)
  data.py             event catalog, splits, oversampling, model input (EventDataset), batching
  model.py            SWIFT: CNN, station Transformer, mixture density head
  loss.py             class-weighted mixture likelihood (AutoBalance) and under-prediction hinge
  training.py         pretraining and fine-tuning loop (StageConfig, Trainer)
  inference.py        per-record prediction table
scripts/              command-line entry points
  pretrain.py         pretraining on TSMIP
  finetune.py         training on BMKG (from scratch or from a pretrained checkpoint)
  predict.py          prediction tables of trained runs
  train_all.sh        every training run of the paper
  run_analysis.sh     predictions, tables and figures of the paper
analysis/             one script per part of the paper (see below)
baselines/ttsam/      Adapted TT-SAM (GPL-3.0, code of TT-SAM)
tests/                unit tests on synthetic data
```

## Installation

```bash
git clone https://github.com/r1anpratama/SWIFT.git
cd SWIFT
conda env create -f environment.yml
conda activate swift
```

The environment file pins the versions used for the paper (Python 3.8, PyTorch 2.4.1, CUDA 11.8); the models were
trained on one NVIDIA RTX 3090 (24 GB). `pip install -e .` installs only the package (`swift_eew`) and its core
dependencies.

## Data

The models read HDF5 files with one group per event, `data/<source>_<EQ_ID>/`, holding per-station arrays
`acc_traces`, `vel_traces`, `dis_traces` (30 s at 100 Hz, starting 5 s before the first P arrival; m/s², m/s, m),
`pga` (log10 m/s², peak of the three-component vector), `pga_time` and `p_picks` (samples), `Vs30` (m/s, 0 if unknown),
`station_location` (lat, lon, elevation) and `station_name`, plus a pandas table `metadata/event_metadata`. The
preprocessing follows Section 2.1 of the paper.

| File | Content | Availability |
|---|---|---|
| `combined_dataset_100hz.hdf5` | TSMIP 1999-2019 and BMKG 2017-2025 | TSMIP: see below; BMKG: from BMKG upon reasonable request |
| `cianjur_event.hdf5` | 2022-11-21 Cianjur earthquake | from BMKG upon reasonable request |
| `flores_event.hdf5` | 2026-08-14 Flores earthquake | from BMKG upon reasonable request |
| `EEW_2017_2025_Vs30_integral.hdf5` | BMKG records in the TT-SAM layout (Adapted TT-SAM training only) | from BMKG upon reasonable request |

The TSMIP records are those used by Chen et al. (2026, https://doi.org/10.1029/2025JH001005). The raw records are available from the
Geophysical Database Management System of the CWA (https://gdms.cwa.gov.tw). A processed subset, the 2016 events, is public as the
demo dataset of TT-SAM (https://doi.org/10.5281/zenodo.18885307), prepared for the TT-SAM code.

Locations are set with environment variables (defaults in brackets):

| Variable | Content |
|---|---|
| `SWIFT_DATA_DIR` [`data/`] | the HDF5 files above |
| `SWIFT_RUNS_DIR` [`runs/`] | checkpoints and training histories |
| `SWIFT_RESULTS_DIR` [`results/`] | prediction tables, tables and figures |

## Trained models

The checkpoints of all runs of the paper are available at Zenodo ([DOI to be added]). Place them in
`SWIFT_RUNS_DIR`:

| File | Model |
|---|---|
| `pretrain_100sta.pt`, `pretrain_20sta.pt` | TSMIP pretraining with at most 100 or 20 stations per event |
| `indonesia_only_s{0..4}.pt` | SWIFT Indonesia-Only, five runs |
| `transfer_s{0..4}.pt` | SWIFT Transfer, five runs |
| `transfer20_*`, `*_uniform_*`, `*_no_l2sp_*`, `*_no_hinge_*` | ablations of Section 3.4 |
| `adapted_ttsam.pt` | Adapted TT-SAM |
| `*_history.csv` | validation curves of the fine-tuning runs |

Load a model and predict:

```python
from swift_eew.training import load_model
from swift_eew.inference import predict

model = load_model('runs/transfer_s3.pt', device='cuda')
table = predict({'transfer_s3': model}, 'data/flores_event.hdf5', ['20260814'], horizons=(7.0, 13.0))
```

## Reproducing the paper

```bash
bash scripts/train_all.sh      # several hours per pretraining, about 30 min per fine-tuning run (RTX 3090)
bash scripts/run_analysis.sh   # prediction tables, then every table and figure
```

| Script | Output (`SWIFT_RESULTS_DIR`) | Paper |
|---|---|---|
| `analysis/data_figures.py` | `network_sparsity`, `dataset_maps`, `features_PGJM` | Section 2.1 statistics, Figures 1, 2, 3 |
| `analysis/feature_perturbation.py` | console | use of the station features (Section 2.4.2) |
| `analysis/accuracy.py` | `observed_vs_predicted`, `residuals` | Figures 5 and 6, Tables 1 and S1 |
| `analysis/detection.py` | `detection_curves`, `lead_time` | Figures 7 and 8 |
| `analysis/probabilistic.py` | `probabilistic`, `mixture_alerts` | Figures S2 and S3, Tables S2 and S3 |
| `analysis/pretraining_test.py` | `tsmip_observed_vs_predicted`, `tsmip_detection_curves` | pretrained model on the held-out TSMIP events of 2016 (Text S1) |
| `analysis/baselines.py` | `table_s4_baselines.csv` | Table S4 |
| `analysis/bootstrap.py` | `table2_detection.csv` | Table 2 |
| `analysis/ablations.py` | `ablations`, `run_variability` | Figures 9 and S1 (Section 3.4) |
| `analysis/station_terms.py` | `table_s5_station_terms.csv` | Table S5 |
| `analysis/shakemaps.py` | `shakemap_cianjur_2022`, `shakemap_flores_2026` | Figures 10 and 11 (PyGMT) |

The figure of the model architecture (Figure 4) was drawn by hand.

Retraining reproduces the results statistically, not bit for bit: GPU kernels differ in the order of floating-point
operations, and early in training such differences grow into different but equally good runs. With the published
checkpoints, the prediction tables and all analyses are deterministic.

## Tests

```bash
pytest tests
```

## License

The code is released under the MIT License (`LICENSE`). The folder `baselines/ttsam` contains code of TT-SAM
(https://github.com/JasonChang0320/TT-SAM) and is licensed under GPL-3.0 (`baselines/ttsam/LICENSE`).

## Citation

See `CITATION.cff`.
