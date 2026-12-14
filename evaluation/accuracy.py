"""Ground-motion prediction accuracy (Section 3.1): Table 1, Table S1, Figure 5 and Figure 6.

    python evaluation/accuracy.py
"""

import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from common import (
    LABELS,
    MAIN,
    TTSAM,
    mean_sd,
    per_run,
    representative_runs,
    rmse,
    save_figure,
    save_table,
    test_predictions,
    welch_p,
)
from swift_eew import paths
from swift_eew.constants import HORIZONS
from swift_eew.data import load_catalog

# Worden et al. (2012) PGA (log10 m/s^2) at the boundaries between MMI classes I/II ... IX/X+
MMI_EDGES = np.log10(
    np.r_[10 ** ((np.array([1.5, 2.5, 3.5]) - 1.78) / 1.55), 10 ** ((np.arange(4.5, 10.0) + 1.60) / 3.70)] / 100.0
)
MMI_NAMES = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X+']


def regression_stats(x):
    p, t = x['mean'].values, x.target.values
    r = p - t
    return {
        'n': len(t),
        'rmse': np.sqrt((r**2).mean()),
        'mae': np.abs(r).mean(),
        'r2': 1 - (r**2).sum() / ((t - t.mean()) ** 2).sum(),
        'r': np.corrcoef(p, t)[0, 1],
        'bias': r.mean(),
        'sd': r.std(),
    }


def rmse_table(df):
    runs = per_run(df[df.config.isin(MAIN)], lambda x: {'rmse': rmse(x)})
    rows = []
    tt = df[df.config == TTSAM].groupby('horizon').apply(rmse)
    rows.append({'model': LABELS[TTSAM], **{f'{h:g} s': f'{tt[h]:.3f}' for h in HORIZONS}})
    for c in MAIN:
        r = runs[runs.config == c]
        rows.append({'model': LABELS[c], **{f'{h:g} s': mean_sd(r[r.horizon == h].rmse) for h in HORIZONS}})
    p = {
        f'{h:g} s': f'{welch_p(*(runs[(runs.config == c) & (runs.horizon == h)].rmse for c in MAIN)):.3f}'
        for h in HORIZONS
    }
    rows.append({'model': "Welch's t test p (Transfer vs Indonesia-Only)", **p})
    save_table(pd.DataFrame(rows), 'table1_rmse.csv')
    print(pd.DataFrame(rows).to_string(index=False))


def neighbour_density(x, y, radius=0.25):
    """Number of points within ``radius`` of each point (colors of Figure 5)."""
    return ((x[:, None] - x[None]) ** 2 + (y[:, None] - y[None]) ** 2 <= radius**2).sum(1)


def scatter_panel(ax, x, dens, norm, title):
    """Observed versus predicted log10 PGA of the records ``x`` on the MMI grid, colored by point density."""
    lims = (-3.5, 1.5)
    edges = np.r_[lims[0], MMI_EDGES[(MMI_EDGES > lims[0]) & (MMI_EDGES < lims[1])], lims[1]]
    names = MMI_NAMES[int(np.searchsorted(MMI_EDGES, lims[0])) :][: len(edges) - 1]
    for i in range(len(edges) - 1):  # background: within one MMI class (white), under- or overprediction
        for j in range(len(edges) - 1):
            color, alpha = ('#ffffff', 1.0) if abs(i - j) <= 1 else (('#ffd5c2', 1.0) if i > j else ('#588b8b', 0.5))
            ax.add_patch(
                patches.Rectangle(
                    (edges[i], edges[j]),
                    edges[i + 1] - edges[i],
                    edges[j + 1] - edges[j],
                    lw=0.5,
                    ec='gray',
                    ls='dotted',
                    fc=color,
                    alpha=alpha,
                    zorder=0,
                )
            )
    for i, name in enumerate(names):
        mid = (edges[i] + edges[i + 1]) / 2
        ax.text(mid, lims[1], name, va='bottom', ha='center', fontsize=11, alpha=0.8)
        ax.text(lims[1], mid, name, va='center', ha='left', fontsize=11, alpha=0.8)
    order = np.argsort(dens)
    ax.scatter(
        x.target.values[order],
        x['mean'].values[order],
        c=dens[order],
        cmap='turbo',
        norm=norm,
        s=15,
        alpha=0.6,
        edgecolors='none',
        zorder=2,
    )
    ax.plot(lims, lims, 'k-', lw=1.5, zorder=3)
    s = regression_stats(x)
    ax.text(
        0.04,
        0.93,
        f"$R^2$ = {s['r2']:.4f}\nRMSE = {s['rmse']:.4f}\nMAE = {s['mae']:.4f}",
        transform=ax.transAxes,
        ha='left',
        va='top',
        fontsize=11,
        zorder=5,
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.92, edgecolor='0.35'),
    )
    ax.set(
        xlim=lims,
        ylim=lims,
        aspect='equal',
        xlabel=r'$\log_{10}(\mathrm{PGA}_{\mathrm{obs}}$ [m/s$^2$])',
        ylabel=r'$\log_{10}(\mathrm{PGA}_{\mathrm{pred}}$ [m/s$^2$])',
    )
    ax.set_title(title, fontsize=13, pad=18, fontweight='bold')


def density_scale(fig, axes, dens):
    """Color scale shared by the panels ``axes`` with the point densities ``dens``."""
    norm = mcolors.Normalize(vmin=1, vmax=max(z.max() for z in dens))
    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap='turbo'),
        ax=axes,
        shrink=0.8,
        label='Number of records within 0.25',
    )
    return norm


def observed_vs_predicted_figure(shown):
    """Observed versus predicted log10 PGA at 5, 7 and 13 s (rows a-c) for the runs in ``shown``."""
    fig, axes = plt.subplots(3, len(shown), figsize=(6.5 * len(shown), 18))
    for row, h in enumerate((5.0, 7.0, 13.0)):
        data = {c: x[x.horizon == h] for c, x in shown.items()}
        dens = {c: neighbour_density(x.target.values, x['mean'].values) for c, x in data.items()}
        norm = density_scale(fig, axes[row].tolist(), dens.values())
        for ax, (c, x) in zip(axes[row], data.items()):
            scatter_panel(ax, x, dens[c], norm, LABELS[c])
        axes[row, 0].text(
            -0.25, 1.05, f'({"abc"[row]})', transform=axes[row, 0].transAxes, fontsize=16, fontweight='bold'
        )
    save_figure(fig, 'observed_vs_predicted')


def residual_figure(shown, horizon=13.0):
    """Residuals versus magnitude and epicentral distance at 13 s, with binned means (± 95% CI) and SD."""
    cat = load_catalog(paths.COMBINED_DATASET)
    bins = {'magnitude': [3.0, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0], 'epi_km': [0, 50, 100, 150, 200, 250, 350]}
    fig, axes = plt.subplots(2, len(shown), figsize=(6 * len(shown), 10.2), sharey=True)
    rows = []
    for col, (c, x) in enumerate(shown.items()):
        x = x[x.horizon == horizon]
        ev = cat.loc[x.event]
        res = (x['mean'] - x.target).values
        hypo = x.hypo_km.values
        var = {'magnitude': ev.magnitude.values, 'epi_km': np.sqrt(np.maximum(hypo**2 - ev.depth.values**2, 0.0))}
        for row, (key, v) in enumerate(var.items()):
            ax = axes[row, col]
            z = gaussian_kde(np.vstack([v, res]))(np.vstack([v, res]))
            o = np.argsort(z)
            ax.scatter(v[o], res[o], c=z[o], cmap='turbo', s=16, alpha=0.55, edgecolors='none', zorder=2)
            ax.axhline(0, color='red', ls='--', lw=1.3, zorder=3)
            stats = []
            for lo, hi in zip(bins[key][:-1], bins[key][1:]):
                i = (v >= lo) & (v < hi)
                if i.sum() >= 5:
                    m, sd = res[i].mean(), res[i].std()
                    stats.append((v[i].mean(), m, 1.96 * sd / np.sqrt(i.sum()), sd))
                    rows.append(
                        {
                            'model': LABELS[c],
                            'variable': key,
                            'bin': f'{lo}-{hi}',
                            'n': int(i.sum()),
                            'mean': m,
                            'ci95': 1.96 * sd / np.sqrt(i.sum()),
                            'sd': sd,
                        }
                    )
            sx, sm, ci, sd = map(np.array, zip(*stats))
            ax.fill_between(sx, sm - sd, sm + sd, color='#475569', alpha=0.18, zorder=4, label='± 1 SD')
            ax.errorbar(
                sx,
                sm,
                yerr=ci,
                fmt='-s',
                color='#0F172A',
                capsize=4,
                ms=5,
                mfc='white',
                zorder=5,
                label='Binned mean ± 95% CI',
            )
            ax.set(ylim=(-1.55, 1.55), xlabel='Magnitude' if key == 'magnitude' else 'Epicentral distance (km)')
            ax.grid(ls='--', alpha=0.45)
            if row == 0:
                ax.set_title(LABELS[c], fontsize=13, fontweight='bold')
            if col == 0:
                ax.set_ylabel(r'$\log_{10}\mathrm{PGA}_{\mathrm{pred}} - \log_{10}\mathrm{PGA}_{\mathrm{obs}}$')
                ax.legend(loc='lower left', fontsize=8.5)
        big = ev.magnitude.values >= 6.0
        rows.append(
            {
                'model': LABELS[c],
                'variable': 'magnitude',
                'bin': '>=6.0',
                'n': int(big.sum()),
                'mean': res[big].mean(),
                'ci95': 1.96 * res[big].std() / np.sqrt(big.sum()),
                'sd': res[big].std(),
            }
        )
    save_figure(fig, 'residuals')
    save_table(pd.DataFrame(rows), 'residual_bins.csv')


def main():
    df = test_predictions(with_ttsam=True)
    rmse_table(df)
    rep = representative_runs()
    shown = {TTSAM: df[df.config == TTSAM], **{c: df[df.run == rep[c]] for c in MAIN}}
    print('runs shown in Figure 5:', rep)
    stats = pd.DataFrame(
        [
            {'model': LABELS[c], 't_warn': h, **regression_stats(x[x.horizon == h])}
            for c, x in shown.items()
            for h in HORIZONS
        ]
    )
    save_table(stats, 'table_s1_regression.csv')
    observed_vs_predicted_figure(shown)
    residual_figure(shown)


if __name__ == '__main__':
    main()
