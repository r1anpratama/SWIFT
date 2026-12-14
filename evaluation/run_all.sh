#!/usr/bin/env bash
# Evaluate the trained models: predictions first, then every table and figure of the paper.
# Reads data/ and models/, writes results/ (or the folders in SWIFT_DATA_DIR, SWIFT_MODELS_DIR, SWIFT_RESULTS_DIR).
set -euo pipefail
cd "$(dirname "$0")/.."
D=${SWIFT_DATA_DIR:-data}
M=${SWIFT_MODELS_DIR:-models}
P=${SWIFT_RESULTS_DIR:-results}/predictions

# 1. Predictions
python evaluation/predict.py --checkpoints "$M"/indonesia_only_s?.pt "$M"/transfer_s?.pt --out "$P/swift.parquet"
python evaluation/predict.py --checkpoints "$M"/transfer20*_s?.pt "$M"/*_uniform_s?.pt --out "$P/swift_ablations.parquet"
python evaluation/predict.py --checkpoints "$M/pretrain_100sta.pt" --domain taiwan --out "$P/pretrained_tsmip.parquet"
python baselines/ttsam/predict_ttsam.py --checkpoint "$M/adapted_ttsam.pt" --out "$P/ttsam.parquet"
# the Cianjur and Flores earthquakes, with the runs shown in the figures
SHOWN=$(python -c "import sys; sys.path.insert(0, 'evaluation'); from common import representative_runs as r; print(*r().values())")
for event in cianjur flores; do
  python evaluation/predict.py --checkpoints $(for run in $SHOWN; do echo "$M/$run.pt"; done) \
    --data "$D/${event}_event.hdf5" --out "$P/swift_$event.parquet"
  python baselines/ttsam/predict_ttsam.py --checkpoint "$M/adapted_ttsam.pt" \
    --data "$D/${event}_event.hdf5" --out "$P/ttsam_$event.parquet"
done

# 2. Tables and figures (probabilistic.py and single_station_baselines.py before bootstrap.py, which reads their tables)
python evaluation/dataset.py                   # Figures 1-3
python evaluation/accuracy.py                  # Tables 1 and S1, Figures 5 and 6
python evaluation/detection.py                 # Figures 7 and 8
python evaluation/probabilistic.py             # Tables S2 and S3, Figures S2 and S3
python evaluation/single_station_baselines.py  # Table S4
python evaluation/bootstrap.py                 # Table 2
python evaluation/ablations.py                 # Figures 9 and S1
python evaluation/station_terms.py             # Table S5
python evaluation/pretraining_test.py          # Figures S4 and S5
python evaluation/feature_perturbation.py      # Section 2.4.2
python evaluation/shakemaps.py                 # Figures 10 and 11
