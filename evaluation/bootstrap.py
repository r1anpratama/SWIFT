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
    """Table 2: MMI V+ detection compared with the single-station baselines."""
    df = test_predictions(with_ttsam=True)
    base = pd.read_csv(paths.TABLES_DIR / 'baselines_by_horizon.csv').set_index(['model', 'horizon'])
    alerts = pd.read_csv(paths.TABLES_DIR / 'validation_alerts_by_run.csv')
    f2, f3 = '{:.2f}'.format, '{:.3f}'.format
    tt = df[df.config == TTSAM]
    tt_rmse = tt.groupby('horizon').apply(rmse)
    t13 = tt[tt.horizon == 13.0]
    rows = [
        [
            LABELS[TTSAM],
            f3(tt_rmse[3.0]),
            f3(tt_rmse[13.0]),
            '-',
            f2(detection(t13['mean'] >= TH_V, t13.target >= TH_V)['recall']),
            '-',
            '-',
            '-',
        ]
    ]
    for name in ('On-site Pd regression', 'Station-feature regression'):
        b = base.loc[name]
        rows.append(
            [
                name,
                f3(b.RMSE[3.0]),
                f3(b.RMSE[13.0]),
                f2(b['MMI V+ bias'][13.0]),
                f2(b['MMI V+ recall'][13.0]),
                f2(b['AP still to come'][7.0]),
                f2(b['AP still to come'][13.0]),
                f2(b['F1 combined rule'][13.0]),
            ]
        )
    runs = per_run(
        df[df.config.isin(MAIN)],
        lambda x: {
            'rmse': rmse(x),
            'bias': (x['mean'] - x.target)[x.target >= TH_V].mean(),
            'recall': detection(x['mean'] >= TH_V, x.target >= TH_V)['recall'],
        },
    )
    for c in MAIN:
        r = runs[runs.config == c].set_index('horizon')
        a = alerts[alerts.config == c].set_index(['rule', 'horizon'])
        ap = a.loc['Average precision over all levels', 'recall still to come']
        rows.append(
            [
                LABELS[c],
                mean_sd(r.rmse[3.0]),
                mean_sd(r.rmse[13.0]),
                mean_sd(r.bias[13.0], 2),
                mean_sd(r.recall[13.0], 2),
                mean_sd(ap[7.0], 2),
                mean_sd(ap[13.0], 2),
                mean_sd(a.loc[(COMBINED, 13.0), 'F1'], 2),
            ]
        )
    boot = boot.set_index(['horizon', 'metric'])

    def ci(h, metric, fmt):
        return '{} ({}, {})'.format(*(fmt(v) for v in boot.loc[(h, metric), ['difference', 'ci_low', 'ci_high']]))

    rows.append(
        [
            f'{LABELS[MAIN[1]]} - {LABELS[MAIN[0]]} (95% CI)',
            ci(3.0, 'RMSE', f3),
            ci(13.0, 'RMSE', f3),
            '-',
            ci(13.0, 'MMI V+ recall', f2),
            '-',
            ci(13.0, 'AP still to come', f2),
            ci(13.0, 'F1 combined rule', f2),
        ]
    )
    t = pd.DataFrame(
        rows,
        columns=[
            'Model',
            'RMSE 3 s',
            'RMSE 13 s',
            'MMI V+ bias 13 s',
            'MMI V+ recall 13 s',
            'AP still to come 7 s',
            'AP still to come 13 s',
            'F1 combined rule 13 s',
        ],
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
