"""Definitions shared by the evaluation scripts: prediction tables, configurations, alert rules and statistics."""

import re

import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy.stats import norm, ttest_ind

from swift_eew import paths
from swift_eew.constants import MMI_LOG_PGA
from swift_eew.inference import mixture

matplotlib.use('Agg')

TTSAM = 'adapted_ttsam'
MAIN = ('indonesia_only', 'transfer')
PRETRAINED = 'pretrain_100sta'  # the TSMIP model that SWIFT Transfer starts from
LABELS = {
    TTSAM: 'Adapted TT-SAM',
    'indonesia_only': 'SWIFT Indonesia-Only',
    'transfer': 'SWIFT Transfer',
    PRETRAINED: 'SWIFT pretrained on TSMIP',
}
COLORS = {TTSAM: '#8B5CF6', 'indonesia_only': '#16A34A', 'transfer': '#2563EB', PRETRAINED: '#EA580C'}
TH_IV, TH_V, TH_VI = (MMI_LOG_PGA[k] for k in ('IV', 'V', 'VI'))
THRESHOLDS = {'MMI IV+': TH_IV, 'MMI V+': TH_V, 'MMI VI+': TH_VI}
LEVELS = np.round(np.arange(0.05, 0.951, 0.05), 2)  # exceedance-probability alert levels


def config_of(run):
    return re.sub(r'_s\d+$', '', run)


def load_predictions(name='swift', split=None):
    """Table results/predictions/<name>.parquet, written by predict.py or baselines/ttsam/predict_ttsam.py."""
    df = pd.read_parquet(paths.PREDICTIONS_DIR / f'{name}.parquet')
    df['config'] = df.run.map(config_of)
    return df if split is None else df[df.split == split].copy()


def test_predictions(configs=MAIN, with_ttsam=False):
    """Test-year predictions of the five runs of each configuration (and of Adapted TT-SAM)."""
    df = load_predictions(split='test')
    df = df[df.config.isin(configs)]
    if with_ttsam:
        tt = load_predictions('ttsam', split='test')
        key = ['horizon', 'event', 'station']
        record = ['lat', 'lon', 'elev', 'vs30', 'log_pd', 'log_cvav', 'tp', 'log_peak', 'hypo_km', 'lead_s']
        records = df[df.run == df.run.iloc[0]][key + record]  # the same for every model
        df = pd.concat([df, tt.merge(records, on=key, how='left')], ignore_index=True)
    return df


def representative_runs(configs=MAIN):
    """Run of each configuration with the median best validation score of its seeds (shown in Figure 5)."""
    out = {}
    for c in configs:
        scores = {
            p.stem: torch.load(p, map_location='cpu', weights_only=True)['val_score']
            for p in sorted(paths.MODELS_DIR.glob(f'{c}_s*.pt'))
        }
        ranked = sorted(scores, key=scores.get)
        out[c] = ranked[len(ranked) // 2]
    return out


def sigma_scale():
    """Factor per run that multiplies the predicted standard deviations (fitted on validation, probabilistic.py)."""
    return pd.read_csv(paths.TABLES_DIR / 'sigma_scale.csv', index_col='run').s


def exceedance_gaussian(df, threshold, scale=None):
    """P(log10 PGA >= threshold) from a Gaussian with the mixture mean and (rescaled) variance."""
    s = 1.0 if scale is None else df.run.map(scale).values
    return norm.sf((threshold - df['mean'].values) / (s * np.sqrt(df['var'].values)))


def exceedance_mixture(df, threshold, scale=None):
    """P(log10 PGA >= threshold) from the full mixture with (rescaled) component standard deviations."""
    pi, mu, sigma = mixture(df)
    if scale is not None:
        sigma = sigma * df.run.map(scale).values[:, None]
    return (pi * norm.sf((threshold - mu) / sigma)).sum(1)


def rmse(x):
    return float(np.sqrt(((x['mean'] - x.target) ** 2).mean()))


def detection(alert, positive):
    """Counts, recall, precision and F1 of boolean alerts against boolean positives."""
    alert, positive = np.asarray(alert, bool), np.asarray(positive, bool)
    tp = int((alert & positive).sum())
    return {
        'positives': int(positive.sum()),
        'alerts': int(alert.sum()),
        'TP': tp,
        'recall': tp / max(positive.sum(), 1),
        'precision': tp / max(alert.sum(), 1),
        'F1': 2 * tp / max(alert.sum() + positive.sum(), 1),
    }


def per_run(df, fn):
    """fn(records of one run at one horizon) -> dict, as a table indexed by (config, run, horizon)."""
    return df.groupby(['config', 'run', 'horizon']).apply(lambda x: pd.Series(fn(x))).reset_index()


def welch_p(a, b):
    return float(ttest_ind(a, b, equal_var=False).pvalue)


def mean_sd(x, digits=3):
    return f'{np.mean(x):.{digits}f} ± {np.std(x, ddof=1):.{digits}f}'


def save_table(df, name):
    paths.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(paths.TABLES_DIR / name, index=False)
    print(f'-> {paths.TABLES_DIR / name}')


def save_figure(fig, stem):
    paths.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(paths.FIGURES_DIR / f'{stem}.{ext}', dpi=300, bbox_inches='tight')
    print(f'-> {paths.FIGURES_DIR / stem}.png/.pdf')
