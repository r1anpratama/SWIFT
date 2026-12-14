"""Use of the station features by the trained models (Section 2.4.2), on the 2022 test events at 3, 7 and 13 s.

Permutation: one feature (or the waveforms) is shuffled across the stations of a batch and the RMSE change is recorded.
Sensitivity: log10 Pd, log10 CVAV, tau_p or log10 A is raised by 1 (Pd, CVAV, A tenfold; tau_p by 1 s) and the mean
change of the prediction is recorded.

    python evaluation/feature_perturbation.py
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from common import LABELS, MAIN, config_of, save_table
from swift_eew import paths
from swift_eew.constants import INDONESIA, META_COLUMNS
from swift_eew.data import EventDataset, collate, load_catalog, split_events
from swift_eew.model import mixture_mean_var
from swift_eew.training import load_model

HORIZONS = (3.0, 7.0, 13.0)
col = META_COLUMNS.index
PERMUTED = {
    'lat+lon': [col('lat'), col('lon')],
    'elev': [col('elev')],
    'Vs30': [col('vs30')],
    'logPd': [col('log_pd')],
    'logCVAV': [col('log_cvav')],
    'Tp': [col('tp')],
    'logA': [col('log_peak')],
    'Pd+CVAV+Tp+A': [col('log_pd'), col('log_cvav'), col('tp'), col('log_peak')],
}
SHIFTED = {'logPd': col('log_pd'), 'logCVAV': col('log_cvav'), 'Tp': col('tp'), 'logA': col('log_peak')}


def variants(batch, generator):
    valid = batch.valid.nonzero(as_tuple=True)
    perm = torch.randperm(len(valid[0]), generator=generator).to(batch.meta.device)
    out = {'none': (batch.acc, batch.meta)}
    for name, cols in PERMUTED.items():
        meta = batch.meta.clone()
        for c in cols:
            meta[:, :, c][valid] = batch.meta[:, :, c][valid][perm]
        out[f'perm {name}'] = (batch.acc, meta)
    acc = batch.acc.clone()
    acc[valid] = batch.acc[valid][perm]
    out['perm waveform'] = (acc, batch.meta)
    for name, c in SHIFTED.items():
        meta = batch.meta.clone()
        meta[:, :, c][valid] += 1.0
        out[f'+1 {name}'] = (batch.acc, meta)
    return out, valid


@torch.no_grad()
def main(device='cuda'):
    test = split_events(load_catalog(paths.COMBINED_DATASET), INDONESIA)[2]
    runs = sorted(p for c in MAIN for p in paths.MODELS_DIR.glob(f'{c}_s?.pt'))
    models = {p.stem: load_model(p, device) for p in runs}
    generator = torch.Generator().manual_seed(0)
    sums = {}  # (run, horizon, variant) -> [sum squared error, sum change, sum |change|, n]
    for h in HORIZONS:
        for batch in DataLoader(
            EventDataset(paths.COMBINED_DATASET, test, horizon=h), batch_size=16, collate_fn=collate
        ):
            batch = batch.to(device)
            inputs, valid = variants(batch, generator)
            for run, model in models.items():
                base = None
                for name, (acc, meta) in inputs.items():
                    pred = mixture_mean_var(*model(acc, meta, batch.domain))[0][valid]
                    base = pred if base is None else base
                    s = sums.setdefault((run, h, name), [0.0, 0.0, 0.0, 0])
                    s[0] += float(((pred - batch.target[valid]) ** 2).sum())
                    s[1] += float((pred - base).sum())
                    s[2] += float((pred - base).abs().sum())
                    s[3] += len(pred)
        print(f'{h:g} s done', flush=True)
    df = pd.DataFrame(
        [(run, h, v, np.sqrt(s[0] / s[3]), s[1] / s[3], s[2] / s[3]) for (run, h, v), s in sums.items()],
        columns=['run', 'horizon', 'variant', 'rmse', 'mean_change', 'mean_abs_change'],
    )
    df['model'] = df.run.map(lambda r: LABELS[config_of(r)])
    df['d_rmse'] = df.rmse - df.set_index(['run', 'horizon']).index.map(
        df[df.variant == 'none'].set_index(['run', 'horizon']).rmse
    )
    save_table(df, 'feature_perturbation.csv')
    summary = (
        df[df.variant != 'none']
        .groupby(['variant', 'horizon', 'model'])
        .agg(
            d_rmse=('d_rmse', 'mean'),
            d_rmse_sd=('d_rmse', 'std'),
            change=('mean_change', 'mean'),
            abs_change=('mean_abs_change', 'mean'),
        )
    )
    print(summary.round(4).to_string())


if __name__ == '__main__':
    main()
