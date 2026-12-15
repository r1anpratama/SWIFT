"""Hierarchical bootstrap of the SWIFT Transfer - SWIFT Indonesia-Only differences (Section 3) and Table 2.

Each replicate resamples the test events with replacement (the same events for both configurations, so the difference
is paired) and, independently for each configuration, its five runs; the metric is averaged over the resampled runs.
Run after probabilistic.py and single_station_baselines.py.

    python evaluation/bootstrap.py
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from common import (
    LABELS,
    MAIN,
    TH_V,
    TH_VI,
    TTSAM,
    detection,
    exceedance_gaussian,
    load_predictions,
    mean_sd,
    per_run,
    rmse,
    save_table,
    sigma_scale,
    test_predictions,
)
from swift_eew import paths

REPLICATES = 2000
COMBINED = 'Recorded amplitude ≥ threshold or P ≥ q (maximum F1 on validation)'


def metrics(x, q_combined):
    """Metrics of one run at one horizon (NaN when a resample has no positive)."""
    out = {'RMSE': rmse(x)}
    for name, th in (('MMI V+', TH_V), ('MMI VI+', TH_VI)):
        pos = x.target >= th
        out[f'{name} recall'] = detection(x['mean'] >= th, pos)['recall'] if pos.any() else np.nan
    pos = x.target >= TH_V
    out['MMI V+ bias'] = (x['mean'] - x.target)[pos].mean() if pos.any() else np.nan
    to_come = pos & (x.log_peak < TH_V)
    keep = ~(pos & ~to_come)
    out['MMI V+ AP'] = average_precision_score(pos, x.p) if pos.any() else np.nan
    out['AP still to come'] = average_precision_score(to_come[keep], x.p[keep]) if to_come.any() else np.nan
    out['F1 combined rule'] = detection((x.p >= q_combined) | (x.log_peak >= TH_V), pos)['F1']
    return out


def hierarchical_bootstrap(test, q_combined, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for h, g in test.groupby('horizon'):
        g = g.sort_values(['event', 'station'])
        runs = {c: [x.reset_index(drop=True) for _, x in g[g.config == c].groupby('run')] for c in MAIN}
        assert len({len(x) for c in MAIN for x in runs[c]}) == 1, 'runs differ in their records'
        events = runs[MAIN[0]][0].event.values
        rows_of = {e: np.flatnonzero(events == e) for e in np.unique(events)}
        keys = np.array(list(rows_of))
        point = {c: pd.DataFrame([metrics(x, q_combined[c]) for x in runs[c]]).mean() for c in MAIN}
        names = list(point[MAIN[0]].index) if h == 13.0 else ['RMSE', 'MMI V+ recall']
        diffs = []
        for _ in range(REPLICATES):
            sel = np.concatenate([rows_of[e] for e in rng.choice(keys, len(keys))])
            value = {
                c: pd.DataFrame(
                    [metrics(runs[c][i].iloc[sel], q_combined[c]) for i in rng.integers(0, len(runs[c]), len(runs[c]))]
                )[names].mean()
                for c in MAIN
            }
            diffs.append(value[MAIN[1]] - value[MAIN[0]])
        diffs = pd.DataFrame(diffs)
        for k in names:
            d = diffs[k].dropna()
            rows.append(
                {
                    'horizon': h,
                    'metric': k,
                    LABELS[MAIN[0]]: point[MAIN[0]][k],
                    LABELS[MAIN[1]]: point[MAIN[1]][k],
                    'difference': point[MAIN[1]][k] - point[MAIN[0]][k],
                    'ci_low': d.quantile(0.025),
                    'ci_high': d.quantile(0.975),
                    'share_positive': (d > 0).mean(),
                    'n_valid': len(d),
                }
            )
        print(f'{h:g} s done', flush=True)
    return pd.DataFrame(rows)


def detection_table(boot):
    """Table 2: MMI V+ detection at 13 s compared with the single-station baselines."""
    df = test_predictions(with_ttsam=True)
    base = pd.read_csv(paths.TABLES_DIR / 'baselines_by_horizon.csv').set_index(['model', 'horizon'])
    alerts = pd.read_csv(paths.TABLES_DIR / 'validation_alerts_by_run.csv')
    f2 = '{:.2f}'.format
    t13 = df[(df.config == TTSAM) & (df.horizon == 13.0)]
    pos = t13.target >= TH_V
    rows = [  # Adapted TT-SAM is evaluated by its predictive mean only
        [LABELS[TTSAM], f2((t13['mean'] - t13.target)[pos].mean()), f2(detection(t13['mean'] >= TH_V, pos)['recall']), '-', '-']
    ]
    for name in ('On-site Pd regression', 'Station-feature regression'):
        b = base.loc[(name, 13.0)]
        rows.append(
            [name, f2(b['MMI V+ bias']), f2(b['MMI V+ recall']), f2(b['AP still to come']), f2(b['F1 combined rule'])]
        )
    runs = per_run(
        df[df.config.isin(MAIN) & (df.horizon == 13.0)],
        lambda x: {
            'bias': (x['mean'] - x.target)[x.target >= TH_V].mean(),
            'recall': detection(x['mean'] >= TH_V, x.target >= TH_V)['recall'],
        },
    )
    for c in MAIN:
        r = runs[runs.config == c]
        a = alerts[alerts.config == c].set_index(['rule', 'horizon'])
        rows.append(
            [
                LABELS[c],
                mean_sd(r.bias, 2),
                mean_sd(r.recall, 2),
                mean_sd(a.loc[('Average precision over all levels', 13.0), 'recall still to come'], 2),
                mean_sd(a.loc[(COMBINED, 13.0), 'F1'], 2),
            ]
        )
    boot = boot.set_index(['horizon', 'metric'])

    def ci(metric):
        return '{} ({}, {})'.format(*(f2(v) for v in boot.loc[(13.0, metric), ['difference', 'ci_low', 'ci_high']]))

    rows.append(
        [
            f'{LABELS[MAIN[1]]} - {LABELS[MAIN[0]]} (95% CI)',
            ci('MMI V+ bias'),
            ci('MMI V+ recall'),
            ci('AP still to come'),
            ci('F1 combined rule'),
        ]
    )
    t = pd.DataFrame(
        rows, columns=['Model', 'Bias', 'Recall, mean-based alerts', 'AP, shaking still to come', 'F1, combined alerts']
    )
    save_table(t, 'table2_detection.csv')
    print(t.to_string(index=False))


def main():
    test = load_predictions(split='test')
    test = test[test.config.isin(MAIN)].copy()
    test['p'] = exceedance_gaussian(test, TH_V, sigma_scale())
    alerts = pd.read_csv(paths.TABLES_DIR / 'validation_alerts_by_run.csv')
    q = alerts[(alerts.rule == COMBINED) & (alerts.horizon == 13.0)].groupby('config').q.first().to_dict()
    boot = hierarchical_bootstrap(test, q)
    save_table(boot, 'bootstrap_differences.csv')
    print(boot.round(3).to_string(index=False))
    detection_table(boot)


if __name__ == '__main__':
    main()
