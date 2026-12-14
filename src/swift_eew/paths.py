"""Folders of the repository. Each of the three main folders can be moved with an environment variable."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.environ.get('SWIFT_DATA_DIR', ROOT / 'data'))  # datasets
MODELS_DIR = Path(os.environ.get('SWIFT_MODELS_DIR', ROOT / 'models'))  # checkpoints and training histories
RESULTS_DIR = Path(os.environ.get('SWIFT_RESULTS_DIR', ROOT / 'results'))
PREDICTIONS_DIR = RESULTS_DIR / 'predictions'
TABLES_DIR = RESULTS_DIR / 'tables'
FIGURES_DIR = RESULTS_DIR / 'figures'

COMBINED_DATASET = DATA_DIR / 'combined_dataset_100hz.hdf5'  # TSMIP 1999-2019 and BMKG 2017-2025
CIANJUR_DATASET = DATA_DIR / 'cianjur_event.hdf5'  # 2022-11-21 Cianjur mainshock
FLORES_DATASET = DATA_DIR / 'flores_event.hdf5'  # 2026-08-14 Flores earthquake
