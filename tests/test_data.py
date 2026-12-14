import numpy as np
import torch

from swift_eew.constants import INDONESIA, PEAK_COLUMN, TAIWAN, VS30_COLUMN, VS30_IMPUTED
from swift_eew.data import EventDataset, collate, load_catalog, magnitude_copies, oversample, split_events


def test_catalog(synthetic_h5):
    cat = load_catalog(synthetic_h5)
    assert list(cat.index) == ['eew_1', 'tsmip_2']
    assert list(cat.domain) == [INDONESIA, TAIWAN]
    assert cat.loc['tsmip_2', 'lat'] == 23.5 and cat.loc['eew_1', 'year'] == 2022


def test_only_triggered_stations_enter(synthetic_h5):
    acc, meta, target, domain, event, stations, peak_times = EventDataset(synthetic_h5, ['eew_1'], horizon=5.0)[0]
    # cutoff = first pick + 5 s = sample 1000: stations with picks 500, 600, 900 have triggered
    assert stations == ['S0', 'S1', 'S2'] and acc.shape == (3, 3, 3000) and meta.shape == (3, 9)
    assert np.allclose(peak_times, [3.0, 4.0, 7.0])
    assert torch.all(acc[:, :, 1000:] == 0)  # nothing after the horizon
    assert meta[1, VS30_COLUMN] == VS30_IMPUTED  # missing Vs30 is imputed, 0 stays reserved for padding
    peak = np.log10(np.linalg.norm(acc.numpy().transpose(0, 2, 1), axis=2).max(axis=1) + 1e-8)
    assert np.allclose(meta[:, PEAK_COLUMN], peak, atol=1e-5)
    assert domain == INDONESIA and torch.all(meta[:, -1] == INDONESIA)


def test_training_items_vary(synthetic_h5):
    np.random.seed(0)
    ds = EventDataset(synthetic_h5, ['eew_1'], training=True)
    sizes = {len(ds[0][2]) for _ in range(30)}
    assert min(sizes) >= 1 and len(sizes) > 1


def test_collate_pads_with_zero_vs30(synthetic_h5):
    ds = EventDataset(synthetic_h5, ['eew_1', 'tsmip_2'], horizon=3.0)
    batch = collate([ds[0], ds[1]])
    assert batch.acc.shape[:2] == (2, 4)
    assert batch.valid.sum(1).tolist() == [2, 4]


def test_excluded_test_event_is_dropped():
    import pandas as pd

    cat = pd.DataFrame(
        {'year': [2022, 2022] + [2021] * 10, 'domain': INDONESIA},
        index=['eew_783153', 'eew_470984'] + [f'eew_{i}' for i in range(10)],
    )
    train, val, test = split_events(cat, INDONESIA)
    assert test == ['eew_470984'] and len(train) + len(val) == 10


def test_oversampling():
    import pandas as pd

    cat = pd.DataFrame({'magnitude': [5.0, 5.4, 6.5]}, index=['a', 'b', 'c'])
    out = oversample(['a', 'b', 'c'], cat, strong={'a'}, strong_copies=4)
    assert out.count('a') == 5 and out.count('b') == 1 + magnitude_copies(5.4) and out.count('c') == 13
