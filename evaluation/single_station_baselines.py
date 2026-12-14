"""Single-station baselines (Section 3.3.2, Table S4) on the same records as SWIFT.

  on-site Pd regression     log10 PGA = a + b log10 Pd                                  (Wu & Kanamori, 2005)
  station-feature regression log10 PGA linear in log10 Pd, log10 CVAV, tau_p, log10 A and log10 Vs30

Fitted by least squares per horizon on the training events; a Gaussian error with the standard deviation of the
validation residuals gives the exceedance probability, and the level of the combined rule (recorded amplitude or
P >= q) is chosen on the validation events. Run after probabilistic.py.

    python evaluation/single_station_baselines.py
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import average_precision_score

from common import LABELS, LEVELS, MAIN, TH_V, detection, load_predictions, per_run, rmse, save_table
from swift_eew import paths

FEATURES = {
    'On-site Pd regression': ['log_pd'],
    'Station-feature regression': ['log_pd', 'log_cvav', 'tp', 'log_peak', 'log_vs30'],
}


def fit_baselines(records):
    rows = []
    for h, g in records.groupby('horizon'):
        for name, cols in FEATURES.items():
            design = lambda x: np.c_[np.ones(len(x)), x[cols].values]  # noqa: E731
            train, val, test = (g[g.split == s].copy() for s in ('train', 'val', 'test'))
            coef = np.linalg.lstsq(design(train), train.target.values, rcond=None)[0]
            sd = np.std(val.target.values - design(val) @ coef)
            for x in (val, test):
                x['mean'] = design(x) @ coef
                x['p'] = norm.sf((TH_V - x['mean']) / sd)
            recorded = lambda x: x.log_peak >= TH_V  # noqa: E731
            q = max(LEVELS, key=lambda q: detection((val.p >= q) | recorded(val), val.target >= TH_V)['F1'])
            pos = test.target >= TH_V
            to_come = pos & ~recorded(test)
            keep = ~(pos & ~to_come)
            rows.append(
                {
                    'horizon': h,
                    'model': name,
                    'RMSE': rmse(test),
                    'sd_val': sd,
                    'MMI V+ bias': (test['mean'] - test.target)[pos].mean(),
                    'MMI V+ recall': detection(test['mean'] >= TH_V, pos)['recall'],
                    'MMI V+ AP': average_precision_score(pos, test.p),
                    'AP still to come': average_precision_score(to_come[keep], test.p[keep]),
                    'q combined': q,
                    'F1 combined rule': detection((test.p >= q) | recorded(test), pos)['F1'],
                    'coefficients': np.round(coef, 3).tolist(),
                }
            )
    return pd.DataFrame(rows)


def main():
    df = load_predictions()
    df = df[df.config.isin(MAIN)]
    records = df[df.run == df.run.iloc[0]].assign(log_vs30=lambda x: np.log10(x.vs30.clip(lower=100)))
    base = fit_baselines(records)
    save_table(base, 'baselines_by_horizon.csv')

    # Table S4: baselines next to the SWIFT means over five runs (same test records)
    alerts = pd.read_csv(paths.TABLES_DIR / 'validation_alerts_by_run.csv')
    test = df[df.split == 'test']
    swift = per_run(test, lambda x: {'rmse': rmse(x), 'bias': (x['mean'] - x.target)[x.target >= TH_V].mean()})
    f2, f3 = '{:.2f}'.format, '{:.3f}'.format
    rows = []
    for name in FEATURES:
        b = base[base.model == name].set_index('horizon')
        rows.append(
            [
                name,
                f3(b.RMSE[3.0]),
                f3(b.RMSE[13.0]),
                f2(b['MMI V+ bias'][13.0]),
                f2(b['MMI V+ AP'][13.0]),
                f2(b['AP still to come'][3.0]),
                f2(b['AP still to come'][7.0]),
                f2(b['AP still to come'][13.0]),
                f2(b['F1 combined rule'][13.0]),
            ]
        )
    for c in MAIN:
        s = swift[swift.config == c].groupby('horizon').mean(numeric_only=True)
        a = alerts[alerts.config == c]
        ap = (
            a[a.rule == 'Average precision over all levels']
            .groupby('horizon')[['recall', 'recall still to come']]
            .mean()
        )
        comb = a[(a.rule.str.startswith('Recorded amplitude')) & (a.horizon == 13.0)].F1.mean()
        rows.append(
            [
                LABELS[c],
                f3(s.rmse[3.0]),
                f3(s.rmse[13.0]),
                f2(s.bias[13.0]),
                f2(ap.recall[13.0]),
                f2(ap['recall still to come'][3.0]),
                f2(ap['recall still to come'][7.0]),
                f2(ap['recall still to come'][13.0]),
                f2(comb),
            ]
        )
    t = pd.DataFrame(
        rows,
        columns=[
            'Model',
            'RMSE 3 s',
            'RMSE 13 s',
            'MMI V+ bias 13 s',
            'MMI V+ AP 13 s',
            'AP still to come 3 s',
            'AP still to come 7 s',
            'AP still to come 13 s',
            'F1 combined rule 13 s',
        ],
    )
    save_table(t, 'table_s4_baselines.csv')
    print(t.to_string(index=False))


if __name__ == '__main__':
    main()
