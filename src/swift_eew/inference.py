"""Per-record predictions of trained models: the table every analysis starts from."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .constants import HORIZONS, META_COLUMNS
from .data import EventDataset, collate, load_catalog
from .model import mixture_mean_var


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


@torch.no_grad()
def predict(models, path, events, horizons=HORIZONS, split=None, batch_size=16, device='cuda'):
    """Predictions of every model for every station triggered at each horizon.

    ``models`` maps a run name to a model in evaluation mode, ``split`` an event to its split label. One row per
    (run, horizon, event, station) with the target, the station features of the input (``META_COLUMNS``; log_peak is
    the peak acceleration seen so far), the hypocentral distance, the lead time (time from the alert at the horizon
    to the recorded PGA, Section 3.2.2), the mixture mean and variance and the mixture parameters pi_k, mu_k,
    sigma_k.
    """
    catalog = load_catalog(path)
    tables = []
    for h in horizons:
        loader = DataLoader(EventDataset(path, events, horizon=h), batch_size=batch_size, collate_fn=collate)
        for batch in loader:
            valid = batch.valid.numpy()  # the stations of event i fill the first rows of meta[i]
            meta = batch.meta.numpy()[valid]
            event = np.repeat(batch.events, valid.sum(1))
            ev = catalog.loc[event]
            hypo = np.hypot(haversine_km(meta[:, 0], meta[:, 1], ev.lat.values, ev.lon.values), ev.depth.values)
            base = pd.DataFrame(
                {
                    'horizon': h,
                    'split': None if split is None else [split[e] for e in event],
                    'event': event,
                    'station': np.concatenate(batch.stations),
                    'target': batch.target.numpy()[valid],
                    **{c: meta[:, i] for i, c in enumerate(META_COLUMNS) if c != 'domain'},
                    'hypo_km': hypo,
                    'lead_s': np.concatenate(batch.peak_times) - h,
                }
            )
            b = batch.to(device)
            for name, model in models.items():
                pi, mu, sigma = model(b.acc, b.meta, b.domain)
                mean, var = mixture_mean_var(pi, mu, sigma)
                out = {
                    k: x.cpu().numpy()[valid]
                    for k, x in (('mean', mean), ('var', var), ('pi', pi), ('mu', mu), ('sigma', sigma))
                }
                tables.append(
                    base.assign(
                        run=name,
                        mean=out['mean'],
                        var=out['var'],
                        **{f'{p}{k}': out[p][:, k] for p in ('pi', 'mu', 'sigma') for k in range(pi.shape[-1])},
                    )
                )
        print(f'horizon {h:g} s: {sum(len(t) for t in tables)} rows', flush=True)
    df = pd.concat(tables, ignore_index=True)
    return df[['run'] + [c for c in df.columns if c != 'run']]


def mixture(df):
    """(N, K) arrays pi, mu, sigma from a prediction table."""
    k = sum(c.startswith('pi') and c[2:].isdigit() for c in df.columns)
    return tuple(df[[f'{p}{i}' for i in range(k)]].to_numpy(float) for p in ('pi', 'mu', 'sigma'))
