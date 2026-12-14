"""Data and output locations, configurable with environment variables."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path(os.environ.get('SWIFT_DATA_DIR', ROOT / 'data'))
RUNS_DIR = Path(os.environ.get('SWIFT_RUNS_DIR', ROOT / 'runs'))  # checkpoints and training histories
RESULTS_DIR = Path(os.environ.get('SWIFT_RESULTS_DIR', ROOT / 'results'))  # predictions, tables and figures

COMBINED_DATASET = DATA_DIR / 'combined_dataset_100hz.hdf5'  # TSMIP 1999-2019 and BMKG 2017-2025
CIANJUR_DATASET = DATA_DIR / 'cianjur_event.hdf5'  # 2022-11-21 Cianjur mainshock
FLORES_DATASET = DATA_DIR / 'flores_event.hdf5'  # 2026-08-14 Flores earthquake


def results(name):
    """Path of an output file in RESULTS_DIR (the folder is created on first use)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / name
