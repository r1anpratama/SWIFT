"""Probabilistic predictions (Section 3.3): variance correction, Figure S2, mixture structure, probability-based alerts
(Tables S2 and S3) and Figure S3.

The standard deviations of each run are multiplied by one factor fitted by maximum likelihood on the validation events
(Gaussian approximation of the mixture, all horizons pooled) and applied unchanged to the test year.

    python evaluation/probabilistic.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import average_precision_score, precision_recall_curve

from common import (
    COLORS,
    LABELS,
    LEVELS,
    MAIN,
    TH_V,
    detection,
    exceedance_gaussian,
    exceedance_mixture,
    load_predictions,
    mean_sd,
    representative_runs,
    save_figure,
    save_table,
    welch_p,
)
from swift_eew.inference import haversine_km, mixture

SCALES = np.round(np.arange(0.8, 2.501, 0.01), 2)
GRID = np.linspace(-5.0, 3.0, 801)  # log10 m/s^2
COVERAGE = (0.5, 0.68, 0.9, 0.95)


def fit_sigma_scale(val):
    """Scale of the standard deviation that maximizes the Gaussian likelihood of the validation residuals."""
    rows = []
    for run, x in val.groupby('run'):
        z = ((x.target - x['mean']) / np.sqrt(x['var'])).values
        s = SCALES[np.argmin([(np.log(s) + 0.5 * (z / s) ** 2).mean() for s in SCALES])]
        assert SCALES[0] < s < SCALES[-1], (run, s)
        rows.append({'run': run, 's': s})
    save_table(pd.DataFrame(rows), 'sigma_scale.csv')
    return pd.DataFrame(rows).set_index('run').s


def nearest_neighbour_km(x):
    """Distance from each station to the nearest other triggered station of the same event at the same horizon."""
    out = pd.Series(np.nan, index=x.index)
    for _, g in x.groupby(['horizon', 'event']):
        if len(g) > 1:
            d = haversine_km(g.lat.values[:, None], g.lon.values[:, None], g.lat.values[None], g.lon.values[None])
            np.fill_diagonal(d, np.inf)
            out[g.index] = d.min(1)
    return out


def distribution_scores(x, scale):
    """NLL, CRPS, PIT, central-interval coverage and predictive mean and standard deviation of the mixtures."""
    pi, mu, sigma = mixture(x)
    sigma = sigma * scale
    y = x.target.values
    cdf = (pi[:, None] * norm.cdf((GRID[None, :, None] - mu[:, None]) / sigma[:, None])).sum(-1)
    crps = ((cdf - (GRID[None] >= y[:, None])) ** 2).sum(1) * (GRID[1] - GRID[0])
    pit = np.array([np.interp(v, GRID, f) for v, f in zip(y, cdf)])
    quantile = lambda p: np.array([np.interp(p, f, GRID) for f in cdf])  # noqa: E731
    density = (pi * norm.pdf((y[:, None] - mu) / sigma) / sigma).sum(1)
    mean = (pi * mu).sum(1)
    std = np.sqrt((pi * (sigma**2 + mu**2)).sum(1) - mean**2)
    scores = {
        'n': len(y),
        'rmse': np.sqrt(((mean - y) ** 2).mean()),
        'nll': -np.log(density + 1e-12).mean(),
        'crps': crps.mean(),
        'mean_std': std.mean(),
        'width90': (quantile(0.95) - quantile(0.05)).mean(),
        **{
            f'cov{int(c * 100)}': np.mean((y >= quantile((1 - c) / 2)) & (y <= quantile((1 + c) / 2))) for c in COVERAGE
        },
    }
    return scores, pit, mean, std


def probabilistic_figure(test, shown, scale):
    rows, records, pits = [], [], {}
    for c, run in shown.items():
        x = test[test.run == run].copy()
        x['nn_km'] = nearest_neighbour_km(x)
        for h, g in x.groupby('horizon'):
            s, pit, mean, std = distribution_scores(g, scale[run])
            rows.append({'model': LABELS[c], 'horizon': h, **s})
            records.append(
                g[['horizon', 'event', 'station', 'target', 'nn_km']].assign(
                    model=LABELS[c], mean=mean, std=std, pit=pit
                )
            )
            if h == 13.0:
                pits[c] = pit
    metrics, rec = pd.DataFrame(rows), pd.concat(records, ignore_index=True)
    save_table(metrics, 'probabilistic_metrics.csv')
    print(metrics.round(3).to_string(index=False))
    r13 = rec[rec.horizon == 13.0].copy()
    r13['nn_bin'] = pd.cut(r13.nn_km, [0, 10, 25, 50, 100, 1000])
    print(
        r13.groupby(['model', 'nn_bin'], observed=True)
        .apply(
            lambda g: pd.Series(
                {'n': len(g), 'mean_std': g['std'].mean(), 'rmse': np.sqrt(((g['mean'] - g.target) ** 2).mean())}
            )
        )
        .round(3)
    )

    fig, ax = plt.subplots(1, 4, figsize=(19, 4.6))
    nominal = np.linspace(0.05, 0.95, 19)
    for c in shown:
        r = r13[r13.model == LABELS[c]]
        ax[0].plot(nominal, [np.mean(pits[c] <= v) for v in nominal], 'o-', ms=3, color=COLORS[c], label=LABELS[c])
        ax[1].hist(pits[c], bins=10, range=(0, 1), histtype='step', lw=1.8, color=COLORS[c], density=True)
        bins = np.quantile(r['std'], np.linspace(0, 1, 7))
        sextile = np.clip(np.digitize(r['std'], bins[1:-1]), 0, 5)
        ax[2].plot(
            [r['std'][sextile == i].mean() for i in range(6)],
            [np.sqrt(((r['mean'] - r.target)[sextile == i] ** 2).mean()) for i in range(6)],
            'o-',
            color=COLORS[c],
        )
        m = metrics[metrics.model == LABELS[c]]
        ax[3].plot(m.horizon, m.mean_std, 'o-', color=COLORS[c])
    ax[0].plot([0, 1], [0, 1], 'k--', lw=1)
    ax[0].set(
        xlabel='Nominal quantile level', ylabel='Observed frequency', title='(a) Reliability ($t_{\\rm warn}$ = 13 s)'
    )
    ax[0].legend(fontsize=8)
    ax[1].axhline(1, c='k', ls='--', lw=1)
    ax[1].set(xlabel='PIT value', ylabel='Density', title='(b) PIT histogram (13 s)')
    ax[2].plot([0.1, 0.45], [0.1, 0.45], 'k--', lw=1)
    ax[2].set(
        xlabel='Predicted std (log$_{10}$ m/s$^2$)', ylabel='RMSE (log$_{10}$ m/s$^2$)', title='(c) Spread-skill (13 s)'
    )
    ax[3].set(xlabel='$t_{\\rm warn}$ (s)', ylabel='Mean predicted std', title='(d) Uncertainty vs. horizon')
    for a in ax:
        a.grid(alpha=0.3, ls=':')
    fig.tight_layout()
    save_figure(fig, 'probabilistic')


def mixture_structure(test, scale):
    """Dominant mixture weight, effective number of components, within/between-component and between-run spread."""
    pi, mu, sigma = mixture(test)
    sigma = sigma * test.run.map(scale).values[:, None]
    mean = (pi * mu).sum(1)
    x = test[['config', 'run', 'horizon', 'event', 'station']].assign(
        mean=mean,
        pi_max=pi.max(1),
        n_eff=np.exp(-(pi * np.log(pi + 1e-12)).sum(1)),
        v_within=(pi * sigma**2).sum(1),
        v_between=(pi * mu**2).sum(1) - mean**2,
    )
    per_run = x.groupby(['horizon', 'config', 'run']).agg(
        n_eff=('n_eff', 'mean'),
        pi_max=('pi_max', 'mean'),
        one_component=('pi_max', lambda v: (v > 0.9).mean()),
        sd_within=('v_within', lambda v: np.sqrt(v.mean())),
        sd_between=('v_between', lambda v: np.sqrt(v.mean())),
    )
    out = per_run.groupby(['horizon', 'config']).mean()
    out['sd_between_runs'] = np.sqrt(
        x.groupby(['horizon', 'config', 'event', 'station'])['mean'].var().groupby(['horizon', 'config']).mean()
    )
    save_table(out.reset_index(), 'mixture_structure.csv')
    print(out.round(3).to_string())
    return x


def mixture_alerts(test, scale, horizon=13.0):
    """Table S2: alerts from the mixture exceedance probability at fixed levels, average precision, recall at
    matched precision and Brier score per run."""
    x = test[test.horizon == horizon].copy()
    x['p'] = exceedance_mixture(x, TH_V, scale)
    rows = []
    for (c, run), g in x.groupby(['config', 'run']):
        pos = g.target >= TH_V
        rules = {
            'Predictive mean ≥ threshold': g['mean'] >= TH_V,
            **{f'P ≥ {q}': g.p >= q for q in (0.5, 0.3, 0.2, 0.1)},
        }
        prec, rec, _ = precision_recall_curve(pos, g.p)
        row = {
            'config': c,
            'run': run,
            'AP': average_precision_score(pos, g.p),
            'brier': ((g.p - pos) ** 2).mean(),
            **{f'recall at precision {q}': rec[prec >= q].max() if (prec >= q).any() else 0.0 for q in (0.6, 0.7, 0.8)},
        }
        for name, a in rules.items():
            d = detection(a, pos)
            row.update({f'{name}: {k}': d[k] for k in ('recall', 'precision', 'F1', 'alerts')})
        rows.append(row)
    r = pd.DataFrame(rows)
    save_table(r, 'mixture_alerts_by_run.csv')
    cols = [c for c in r.columns if c not in ('config', 'run')]
    summary = pd.DataFrame(
        [
            {
                'metric': k,
                **{LABELS[c]: mean_sd(r[r.config == c][k]) for c in MAIN},
                'p': welch_p(*(r[r.config == c][k] for c in MAIN)),
            }
            for k in cols
        ]
    )
    save_table(summary, 'table_s2_mixture_alerts.csv')
    print(summary.to_string(index=False))
    return x


def mixture_figure(x13, structure13):
    """(a) Precision-recall of the mixture exceedance probability, (b) weight of the dominant component, at 13 s."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for c in MAIN:
        for i, (run, g) in enumerate(x13[x13.config == c].groupby('run')):
            pos = g.target >= TH_V
            prec, rec, _ = precision_recall_curve(pos, g.p)
            ax[0].plot(rec, prec, color=COLORS[c], lw=1.2, alpha=0.8, label=f'{LABELS[c]} (5 runs)' if i == 0 else None)
            d = detection(g['mean'] >= TH_V, pos)
            ax[0].plot(d['recall'], d['precision'], 'o', mfc='white', mec=COLORS[c], ms=7)
        w = structure13[structure13.config == c].pi_max
        ax[1].hist(
            w,
            bins=np.linspace(0.2, 1, 33),
            color=COLORS[c],
            alpha=0.55,
            label=LABELS[c],
            weights=np.full(len(w), 1 / len(w)),
        )
    ax[0].plot([], [], 'o', mfc='white', mec='0.3', ms=7, label='Alert when predictive mean ≥ threshold')
    ax[0].set(
        xlabel='Recall (MMI V+)',
        ylabel='Precision (MMI V+)',
        xlim=(0, 1),
        ylim=(0, 1.02),
        title='(a) Alerts from the exceedance probability, 13 s',
    )
    ax[0].legend(loc='lower left', frameon=False, fontsize=9)
    ax[1].set(
        xlabel='Weight of the dominant mixture component',
        ylabel='Fraction of records',
        title='(b) Use of the five mixture components, 13 s',
    )
    ax[1].legend(loc='upper left', frameon=False, fontsize=9)
    for a in ax:
        a.spines[['top', 'right']].set_visible(False)
        a.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    save_figure(fig, 'mixture_alerts')


def validation_selected_alerts(df, scale):
    """Table S3: exceedance-probability levels chosen on the validation events (Gaussian approximation), alone or
    combined with alerts from the recorded amplitude, applied to the test year."""
    x = df[df.split.isin(['val', 'test'])].copy()
    x['p'] = exceedance_gaussian(x, TH_V, scale)
    x['pos'] = x.target >= TH_V
    x['to_come'] = x.pos & (x.log_peak < TH_V)
    f1 = lambda pos, a: detection(a, pos)['F1']  # noqa: E731
    rows = []
    for (c, h), g in x.groupby(['config', 'horizon']):
        v = g[g.split == 'val']
        recorded = v.log_peak >= TH_V
        levels = {
            'P ≥ q (maximum F1 on validation)': max(LEVELS, key=lambda q: f1(v.pos, v.p >= q)),
            'P ≥ q (validation precision ≥ 0.8)': next(
                (q for q in LEVELS if detection(v.p >= q, v.pos)['precision'] >= 0.8), LEVELS[-1]
            ),
            'Recorded amplitude ≥ threshold or P ≥ q (maximum F1 on validation)': max(
                LEVELS, key=lambda q: f1(v.pos, (v.p >= q) | recorded)
            ),
        }
        for run, t in g[g.split == 'test'].groupby('run'):
            keep = ~(t.pos & ~t.to_come)  # records already above the threshold removed: forecast skill
            rows.append(
                {
                    'config': c,
                    'horizon': h,
                    'run': run,
                    'rule': 'Average precision over all levels',
                    'recall': average_precision_score(t.pos, t.p),
                    'recall still to come': average_precision_score(t.to_come[keep], t.p[keep]),
                }
            )
            alerts = {'Predictive mean ≥ threshold': (np.nan, t['mean'] >= TH_V)}
            for name, q in levels.items():
                alerts[name] = (q, (t.p >= q) | ((t.log_peak >= TH_V) if name.startswith('Recorded') else False))
            for name, (q, a) in alerts.items():
                d = detection(a, t.pos)
                rows.append(
                    {
                        'config': c,
                        'horizon': h,
                        'run': run,
                        'rule': name,
                        'q': q,
                        'recall': d['recall'],
                        'precision': d['precision'],
                        'F1': d['F1'],
                        'recall still to come': a[t.to_come].mean(),
                    }
                )
    r = pd.DataFrame(rows)
    save_table(r, 'validation_alerts_by_run.csv')
    out = []
    for c in MAIN:
        for rule, g in r[r.config == c].groupby('rule', sort=False):
            g13, g3 = g[g.horizon == 13.0], g[g.horizon == 3.0]
            cell = lambda x: mean_sd(x, 2) if x.notna().all() else '-'  # noqa: E731
            q = g13.q.iloc[0]
            out.append(
                {
                    'Model': LABELS[c],
                    'Alert rule': rule,
                    'q at 13 s': '-' if np.isnan(q) else f'{q:.2f}',
                    'Recall': cell(g13.recall),
                    'Precision': cell(g13.precision),
                    'F1': cell(g13.F1),
                    'Recall (shaking still to come)': cell(g13['recall still to come']),
                    'F1 at 3 s': cell(g3.F1),
                }
            )
    save_table(pd.DataFrame(out), 'table_s3_validation_alerts.csv')
    print(pd.DataFrame(out).to_string(index=False))


def main():
    df = load_predictions()
    df = df[df.config.isin(MAIN)]
    scale = fit_sigma_scale(df[df.split == 'val'])
    print(scale.groupby(scale.index.map(lambda r: r.rsplit('_s', 1)[0])).agg(['mean', 'std']))
    test = df[df.split == 'test']
    probabilistic_figure(test, representative_runs(), scale)
    structure = mixture_structure(test, scale)
    x13 = mixture_alerts(test, scale)
    mixture_figure(x13, structure[structure.horizon == 13.0])
    validation_selected_alerts(df, scale)


if __name__ == '__main__':
    main()
