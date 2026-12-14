"""Station terms and five-run ensembles (Section 3.4, Table S5).

The term of a station at a horizon is its shrunk mean residual sum(obs - pred) / (n + k), fitted on non-test events;
k is chosen on the validation events with terms fitted on the training events. Stations without fitted terms get 0.
Variants: terms from all training and validation events (2017-2025 without 2022), from the validation events only, and
from the events before 2022 only (as available to an operator in 2022).

    python evaluation/station_terms.py
"""

import pandas as pd

from common import LABELS, MAIN, THRESHOLDS, detection, load_predictions, mean_sd, rmse, save_table, welch_p
from swift_eew import paths
from swift_eew.data import load_catalog

SHRINKAGE = [0, 0.3, 1, 3, 10, 30, 100]
KEY = ['horizon', 'event', 'station']


def terms(fit, k):
    g = (fit.target - fit['mean']).groupby([fit.horizon, fit.station])
    return (g.sum() / (g.count() + k)).rename('term')


def corrected(df, t):
    out = df.join(t, on=['horizon', 'station'])
    return out.assign(mean=out['mean'] + out.term.fillna(0.0))


def choose_shrinkage(df):
    train, val = df[df.split == 'train'], df[df.split == 'val']
    return min(SHRINKAGE, key=lambda k: rmse(corrected(val, terms(train, k))))


def ensemble(df):
    """Mean prediction of the five runs; variance = mean variance + spread of the means."""
    g = df.groupby(['config', 'split'] + KEY)
    e = g.agg(mean=('mean', 'mean'), var=('var', 'mean'), target=('target', 'first'), sd=('mean', 'std'))
    return e.assign(
        var=e['var'] + e.sd**2, run=lambda x: x.index.get_level_values('config') + '_ensemble'
    ).reset_index()


def scores(x):
    out = {'rmse': rmse(x), 'bias': (x['mean'] - x.target).mean()}
    for name, th in THRESHOLDS.items():
        d = detection(x['mean'] >= th, x.target >= th)
        out[f'{name} recall'], out[f'{name} precision'] = d['recall'], d['precision']
    return out


def main():
    df = load_predictions()
    df = df[df.config.isin(MAIN)]
    year = load_catalog(paths.COMBINED_DATASET).year
    pre2022 = lambda x: x[(x.split != 'test') & (x.event.map(year) < 2022)]  # noqa: E731
    one = df[df.run == df.run.iloc[0]]
    seen = set(one[one.split != 'test'].station)
    print(
        'test records at stations with training or validation records:',
        round(one[one.split == 'test'].station.isin(seen).mean(), 3),
        '| with pre-2022 records:',
        round(one[one.split == 'test'].station.isin(set(pre2022(one).station)).mean(), 3),
    )
    rows = []
    for kind, src in (('single', df), ('ensemble', ensemble(df))):
        for run, x in src.groupby('run'):
            k = choose_shrinkage(x)
            variants = {
                'none': x,
                'all non-test events': corrected(x, terms(x[x.split != 'test'], k)),
                'validation events': corrected(x, terms(x[x.split == 'val'], k)),
                'events before 2022': corrected(x, terms(pre2022(x), k)),
            }
            for corr, y in variants.items():
                for h, t in y[y.split == 'test'].groupby('horizon'):
                    rows.append(
                        {
                            'config': x.config.iloc[0],
                            'kind': kind,
                            'run': run,
                            'k': k,
                            'correction': corr,
                            'horizon': h,
                            **scores(t),
                        }
                    )
    r = pd.DataFrame(rows)
    save_table(r, 'station_terms_results.csv')

    labels = [
        ('none', 'single', 'None (single runs)'),
        ('none', 'ensemble', 'Five-run ensemble'),
        ('all non-test events', 'single', 'Station terms (single runs)'),
        ('all non-test events', 'ensemble', 'Station terms + ensemble'),
        ('validation events', 'single', 'Station terms from validation events only'),
        ('events before 2022', 'single', 'Station terms from events before 2022 (single runs)'),
    ]
    table = []
    for c in MAIN:
        for corr, kind, label in labels:
            x = r[(r.config == c) & (r.correction == corr) & (r.kind == kind)]
            fmt = mean_sd if kind == 'single' else (lambda v: f'{v.iloc[0]:.3f}')
            at = lambda h, col: x[x.horizon == h][col]  # noqa: E731
            table.append(
                [
                    LABELS[c],
                    label,
                    fmt(at(3.0, 'rmse')),
                    fmt(at(7.0, 'rmse')),
                    fmt(at(13.0, 'rmse')),
                    fmt(at(13.0, 'MMI V+ recall')),
                    fmt(at(13.0, 'MMI V+ precision')),
                ]
            )
    t = pd.DataFrame(
        table,
        columns=['Model', 'Correction', 'RMSE 3 s', 'RMSE 7 s', 'RMSE 13 s', 'Recall V+ 13 s', 'Precision V+ 13 s'],
    )
    save_table(t, 'table_s5_station_terms.csv')
    print(t.to_string(index=False))
    for corr in ('none', 'all non-test events'):
        x = r[(r.kind == 'single') & (r.correction == corr) & (r.horizon == 13.0)]
        print(
            f'13 s, {corr}: Welch p RMSE {welch_p(*(x[x.config == c].rmse for c in MAIN)):.3f}, MMI V+ recall '
            f'{welch_p(*(x[x.config == c]["MMI V+ recall"] for c in MAIN)):.4f}'
        )


if __name__ == '__main__':
    main()
