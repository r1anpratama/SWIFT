import h5py
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_h5(tmp_path):
    """Two small events in the dataset layout: one BMKG event (stations with P picks 1-12 s after the first) and one
    TSMIP event."""
    path = tmp_path / 'synthetic.hdf5'
    rng = np.random.default_rng(0)
    with h5py.File(path, 'w') as f:
        for key, n, picks in (('eew_1', 5, [500, 600, 900, 1300, 1700]), ('tsmip_2', 4, [500, 520, 560, 700])):
            g = f.create_group(f'data/{key}')
            g['acc_traces'] = rng.normal(0, 0.01, (n, 3000, 3))
            g['vel_traces'] = rng.normal(0, 0.001, (n, 3000, 3))
            g['dis_traces'] = rng.normal(0, 0.0001, (n, 3000, 3))
            g['pga'] = rng.normal(-1.5, 0.5, n)
            g['p_picks'] = np.array(picks)
            g['pga_time'] = np.array(picks) + 300
            g['Vs30'] = np.array([300.0, 0.0, 450.0, 500.0, 250.0][:n])  # station 2 lacks Vs30
            g['station_location'] = np.c_[rng.uniform(-8, -6, n), rng.uniform(105, 110, n), rng.uniform(0, 500, n)]
            g['station_name'] = np.array([f'S{i}'.encode() for i in range(n)])
    meta = pd.DataFrame(
        {
            'EQ_ID': [1, 2],
            'year': [2022, 2010],
            'magnitude': [5.0, 6.0],
            'depth': [10.0, 20.0],
            'event_lat': [-7.0, 23.5],
            'event_lon': [107.0, 121.0],
            'lat': [-7, 23],
            'lat_minute': [0.0, 30.0],
            'lon': [107, 121],
            'lon_minute': [0.0, 0.0],
            'filename': ['2022-01-01T00-00-00_-7.0_107.0_10.0_5.0', 'nan'],
            'source': ['EEW', 'TSMIP'],
        }
    )
    meta.to_hdf(path, key='metadata/event_metadata', mode='a')
    return path
