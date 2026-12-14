"""Predictions of Adapted TT-SAM on the SWIFT input records (triggered stations only), in the table format of
scripts/predict.py (mean only). TT-SAM takes at most 25 stations, so further stations of an event are not predicted.

    python baselines/ttsam/predict_ttsam.py --checkpoint runs/adapted_ttsam.pt --out results/predictions_ttsam.parquet
    python baselines/ttsam/predict_ttsam.py --checkpoint runs/adapted_ttsam.pt --data data/flores_event.hdf5 \
        --out results/predictions_ttsam_flores.parquet

Licensed under GPL-3.0 (LICENSE in this folder).
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swift_eew import paths  # noqa: E402
from swift_eew.constants import HORIZONS, INDONESIA  # noqa: E402
from swift_eew.data import EventDataset, collate, load_catalog, split_events  # noqa: E402
from train_ttsam import MAX_STATIONS, build_model  # noqa: E402


def pad_stations(x, n):
    """Cut or zero-pad dimension 1 to n stations."""
    if x.shape[1] >= n:
        return x[:, :n]
    return torch.cat([x, x.new_zeros((x.shape[0], n - x.shape[1]) + x.shape[2:])], dim=1)


@torch.no_grad()
def predict(model, path, events, split):
    tables = []
    for h in HORIZONS:
        for batch in DataLoader(EventDataset(path, events, horizon=h), batch_size=16, collate_fn=collate):
            acc, meta, target = (pad_stations(x, MAX_STATIONS) for x in (batch.acc, batch.meta, batch.target))
            sta = meta[:, :, :4]  # lat, lon, elevation, Vs30
            weight, _, mu = model({'waveform': acc.permute(0, 1, 3, 2), 'sta': sta, 'target': sta})
            pred = (weight * mu).sum(-1).cpu().numpy()
            valid = (meta[:, :, 3] != 0).numpy()
            n = valid.sum(1)
            tables.append(
                pd.DataFrame(
                    {
                        'run': 'adapted_ttsam',
                        'horizon': h,
                        'event': np.repeat(batch.events, n),
                        'station': np.concatenate([s[:k] for s, k in zip(batch.stations, n)]),
                        'target': target.numpy()[valid],
                        'mean': pred[valid],
                    }
                )
            )
    df = pd.concat(tables, ignore_index=True)
    df.insert(2, 'split', df.event.map(split))
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--data', default=str(paths.COMBINED_DATASET))
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    catalog = load_catalog(args.data)
    if len(catalog) == 1:
        events, split = list(catalog.index), {e: 'event' for e in catalog.index}
    else:
        events = split_events(catalog, INDONESIA)[2]
        split = dict.fromkeys(events, 'test')
    model, _ = build_model()
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True))
    df = predict(model.eval(), args.data, events, split)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f'{len(df)} rows -> {args.out}')


if __name__ == '__main__':
    main()
