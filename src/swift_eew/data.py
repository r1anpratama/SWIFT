"""Event catalog, event splits and the model input built from the HDF5 datasets (Sections 2.1-2.3).

HDF5 layout: ``data/<key>/{acc_traces, vel_traces, dis_traces, pga, pga_time, p_picks, Vs30, station_location,
station_name}``
with one row per station, and ``metadata/event_metadata`` (pandas) with one row per event. Event keys are
``<source>_<EQ_ID>`` (``tsmip_...`` for Taiwan, ``eew_...`` for Indonesia). Accelerograms are in m/s^2 at 100 Hz,
``pga`` is log10 of the peak three-component acceleration (m/s^2); ``pga_time`` (time of that peak) and ``p_picks``
are sample indices.
"""

from dataclasses import dataclass
from typing import List

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from .constants import (
    EXCLUDED_TEST_EVENTS,
    INDONESIA,
    MAX_STATIONS,
    META_COLUMNS,
    MMI_LOG_PGA,
    SAMPLING_RATE,
    TAIWAN,
    TEST_YEAR,
    VS30_COLUMN,
    VS30_IMPUTED,
    WINDOW_SAMPLES,
)


def eq_id(key):
    return int(key.split('_')[-1])


def domain_of(key):
    return TAIWAN if key.startswith('tsmip_') else INDONESIA


def load_catalog(path):
    """Events of an HDF5 file in file order: year, magnitude, domain and hypocentre (lat, lon, depth)."""
    meta = pd.read_hdf(path, 'metadata/event_metadata')
    lat = meta['event_lat'].copy() if 'event_lat' in meta else pd.Series(np.nan, index=meta.index)
    lon = meta['event_lon'].copy() if 'event_lon' in meta else pd.Series(np.nan, index=meta.index)
    # The stored BMKG event_lat is lat + lat_minute/60 even for southern latitudes (sign error of up to 2 degrees);
    # the catalog file name '<time>_<lat>_<lon>_<depth>_<mag>' carries the correct decimal epicentre.
    if 'filename' in meta:
        parts = meta['filename'].astype(str).str.split('_', expand=True)
        if parts.shape[1] >= 3:
            f_lat, f_lon = (pd.to_numeric(parts[i], errors='coerce') for i in (1, 2))
            ok = f_lat.abs().le(90) & f_lon.abs().le(180)
            lat = f_lat.where(ok).fillna(lat)
            lon = f_lon.where(ok).fillna(lon)
    # TSMIP stores degrees and minutes
    minutes = lambda col: meta[col].fillna(0.0) if col in meta else 0.0  # noqa: E731
    if 'lat' in meta:
        lat = lat.fillna(meta['lat'] + minutes('lat_minute') / 60.0)
    if 'lon' in meta:
        lon = lon.fillna(meta['lon'] + minutes('lon_minute') / 60.0)
    by_id = pd.DataFrame(
        {
            'year': meta['year'].astype(int).values,
            'magnitude': meta['magnitude'].values,
            'lat': lat.fillna(0.0).values,
            'lon': lon.fillna(0.0).values,
            'depth': meta['depth'].fillna(15.0).values,
        },
        index=meta['EQ_ID'].astype(int).values,
    )
    with h5py.File(path, 'r') as f:
        keys = list(f['data'].keys())
    cat = by_id.reindex([eq_id(k) for k in keys])
    cat.index = pd.Index(keys, name='event')
    cat['domain'] = [domain_of(k) for k in keys]
    return cat


def split_events(catalog, domain, test_year=None, val_fraction=0.2, seed=42):
    """Train, validation and test events of one domain: the test year is held out (without EXCLUDED_TEST_EVENTS),
    the rest split at random."""
    test_year = TEST_YEAR[domain] if test_year is None else test_year
    events = catalog[catalog.domain == domain]
    test = [e for e in events.index[events.year == test_year] if e not in EXCLUDED_TEST_EVENTS]
    pool = list(events.index[events.year != test_year])
    train, val = train_test_split(pool, test_size=val_fraction, random_state=seed)
    return train, val, test


def magnitude_copies(magnitude):
    """Additional copies per epoch of a training event (magnitude oversampling, Section 2.3.3)."""
    if magnitude < 5.3:
        return 0
    if magnitude < 5.5:
        return 2
    if magnitude < 6.2:
        return 4
    return 12


def events_with_strong_motion(path, events, threshold=MMI_LOG_PGA['V']):
    """Events with at least one record at or above the threshold (default MMI V+)."""
    with h5py.File(path, 'r') as f:
        return {e for e in events if (f['data'][e]['pga'][:] >= threshold).any()}


def oversample(events, catalog, strong=(), strong_copies=0):
    """Training list with magnitude oversampling, plus extra copies of the events in ``strong``."""
    out = []
    for e in events:
        out += [e] * (1 + magnitude_copies(catalog.magnitude[e]) + strong_copies * (e in strong))
    return out


def station_features(acc, vel, dis):
    """Station features from the observed (masked) waveforms: log10 Pd, log10 CVAV, tau_p, log10 peak acceleration."""
    vel_norm = np.linalg.norm(vel, axis=2)
    dis_norm = np.linalg.norm(dis, axis=2)
    pd_ = np.max(np.abs(dis), axis=(1, 2))
    cvav = vel_norm.sum(axis=1) / SAMPLING_RATE
    tau_p = 2 * np.pi * np.sqrt((dis_norm**2).sum(axis=1) / ((vel_norm**2).sum(axis=1) + 1e-8))
    peak = np.linalg.norm(acc, axis=2).max(axis=1)
    return np.log10(pd_ + 1e-8), np.log10(cvav + 1e-8), tau_p, np.log10(peak + 1e-8)


class EventDataset(Dataset):
    """Model input of one event at one observation horizon (Sections 2.2 and 2.3.2).

    Waveforms after the horizon are set to zero and stations whose P wave has not arrived are removed, so the input
    holds only information available at that time. During training the horizon is drawn at random per sample
    ('horizon_aware': 3-6 s with probability 0.4, else 6-15 s; 'uniform': 3-15 s) and up to ``station_dropout`` of
    the stations are removed (at least three kept).

    Each item: acc (S, 3, 3000), meta (S, 9) with columns ``META_COLUMNS``, target (S,) log10 PGA,
    domain label, event key, the names of the S stations and their P arrival times after the first P pick (s).
    """

    def __init__(
        self,
        path,
        events,
        training=False,
        horizon=None,
        window='horizon_aware',
        max_stations=MAX_STATIONS,
        station_dropout=0.3,
    ):
        if not training and horizon is None:
            raise ValueError('evaluation needs an observation horizon')
        if window not in ('horizon_aware', 'uniform'):
            raise ValueError(f'unknown window sampling {window!r}')
        self.path, self.events = str(path), list(events)
        self.training, self.horizon, self.window = training, horizon, window
        self.max_stations, self.station_dropout = max_stations, station_dropout

    def __len__(self):
        return len(self.events)

    def _random_horizon(self):
        if self.window == 'uniform':
            return np.random.uniform(3.0, 15.0)
        if np.random.rand() < 0.40:
            return np.random.uniform(3.0, 6.0)
        return np.random.uniform(6.0, 15.0)

    def __getitem__(self, i):
        key = self.events[i]
        with h5py.File(self.path, 'r') as f:
            g = f['data'][key]
            n = min(g['acc_traces'].shape[0], self.max_stations)
            idx = np.arange(n)
            if self.training and n > 3:
                n_keep = max(3, int(n * np.random.uniform(1.0 - self.station_dropout, 1.0)))
                if n_keep < n:
                    idx = np.sort(np.random.choice(n, size=n_keep, replace=False))
            acc, vel, dis = (g[k][idx] for k in ('acc_traces', 'vel_traces', 'dis_traces'))
            target, picks, vs30, coords = (g[k][idx] for k in ('pga', 'p_picks', 'Vs30', 'station_location'))
            peak_times = g['pga_time'][idx]
            names = [s.decode() if isinstance(s, bytes) else str(s) for s in g['station_name'][idx]]

        horizon = self._random_horizon() if self.training else self.horizon
        cutoff = int(picks.min() + horizon * SAMPLING_RATE)
        if cutoff < acc.shape[1]:
            for x in (acc, vel, dis):
                x[:, cutoff:] = 0.0
        untriggered = picks > cutoff
        for x in (acc, vel, dis):
            x[untriggered] = 0.0

        log_pd, log_cvav, tau_p, log_peak = station_features(acc, vel, dis)
        keep = ~untriggered
        meta = np.column_stack((coords, vs30, log_pd, log_cvav, tau_p, log_peak))[keep]
        meta[meta[:, VS30_COLUMN] == 0, VS30_COLUMN] = VS30_IMPUTED  # Vs30 == 0 is reserved for padding
        domain = domain_of(key)
        meta = np.column_stack((meta, np.full(len(meta), float(domain))))
        # event files with longer records start them 5 s before the first P as the dataset windows: keep 30 s
        return (
            torch.tensor(acc[keep, :WINDOW_SAMPLES].transpose(0, 2, 1), dtype=torch.float32),
            torch.tensor(meta, dtype=torch.float32),
            torch.tensor(target[keep], dtype=torch.float32),
            domain,
            key,
            [s for s, k in zip(names, keep) if k],
            (peak_times[keep] - picks.min()) / SAMPLING_RATE,
        )


@dataclass
class Batch:
    acc: torch.Tensor  # (B, S, 3, 3000)
    meta: torch.Tensor  # (B, S, 9)
    target: torch.Tensor  # (B, S)
    domain: torch.Tensor  # (B,)
    events: List[str]
    stations: List[List[str]]
    peak_times: List[np.ndarray]  # time of the recorded PGA after the first P pick of the event (s), per station

    @property
    def valid(self):
        """(B, S) True for real stations, False for padding."""
        return self.meta[:, :, VS30_COLUMN] != 0

    def to(self, device):
        return Batch(
            self.acc.to(device),
            self.meta.to(device),
            self.target.to(device),
            self.domain.to(device),
            self.events,
            self.stations,
            self.peak_times,
        )


def collate(items):
    """Pad the events of a batch to the largest station count in the batch."""
    n = max(len(it[2]) for it in items)
    acc = torch.zeros(len(items), n, 3, WINDOW_SAMPLES)
    meta = torch.zeros(len(items), n, len(META_COLUMNS))
    target = torch.zeros(len(items), n)
    for b, (a, m, t, *_) in enumerate(items):
        acc[b, : len(t)], meta[b, : len(t)], target[b, : len(t)] = a, m, t
    return Batch(
        acc,
        meta,
        target,
        torch.tensor([it[3] for it in items], dtype=torch.long),
        [it[4] for it in items],
        [it[5] for it in items],
        [it[6] for it in items],
    )
