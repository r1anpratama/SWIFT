#!/usr/bin/env bash
# Predictions of the trained runs and all tables and figures of the paper (outputs in $SWIFT_RESULTS_DIR, default
# results/). Needs the checkpoints in $SWIFT_RUNS_DIR and the datasets in $SWIFT_DATA_DIR.
set -euo pipefail
cd "$(dirname "$0")/.."
R=${SWIFT_RUNS_DIR:-runs}
O=${SWIFT_RESULTS_DIR:-results}
D=${SWIFT_DATA_DIR:-data}

python scripts/predict.py --runs "$R"/indonesia_only_s?.pt "$R"/transfer_s?.pt --out "$O/predictions.parquet"
python scripts/predict.py --runs "$R"/transfer20*_s?.pt "$R"/*_uniform_s?.pt --out "$O/predictions_ablation.parquet"
python baselines/ttsam/predict_ttsam.py --checkpoint "$R/adapted_ttsam.pt" --out "$O/predictions_ttsam.parquet"
python scripts/predict.py --domain taiwan --runs "$R/pretrain_100sta.pt" --out "$O/predictions_tsmip.parquet"
SHOWN=$(python -c "import sys; sys.path.insert(0, 'analysis'); from common import representative_runs as r; print(' '.join(r().values()))")
for event in cianjur flores; do
  python scripts/predict.py --runs $(for run in $SHOWN; do echo "$R/$run.pt"; done) --data "$D/${event}_event.hdf5" \
    --out "$O/predictions_$event.parquet"
  python baselines/ttsam/predict_ttsam.py --checkpoint "$R/adapted_ttsam.pt" --data "$D/${event}_event.hdf5" \
    --out "$O/predictions_ttsam_$event.parquet"
done

python analysis/data_figures.py          # Section 2.1, Figures 1-3
python analysis/accuracy.py              # Tables 1 and S1, Figures 5 and 6
python analysis/detection.py             # Section 3.2, Figures 7 and 8
python analysis/probabilistic.py         # Section 3.3, Tables S2 and S3, Figures S2 and S3
python analysis/pretraining_test.py      # Text S1, pretrained model on the TSMIP events of 2016
python analysis/baselines.py             # Table S4
python analysis/bootstrap.py             # bootstrap confidence intervals, Table 2
python analysis/ablations.py             # Section 3.4, Figures 9 and S1
python analysis/station_terms.py         # Table S5
python analysis/feature_perturbation.py  # Section 2.4.2
python analysis/shakemaps.py             # Figures 10 and 11
