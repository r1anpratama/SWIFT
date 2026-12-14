"""Variability across runs and controlled ablations (Section 3.4): Figure S1, Figure 9 and the ablation statistics.

Each ablation variant differs from its reference in one factor. Needs the predictions of the main runs and of the
ablations (predict.py) and the training histories in models/.

    python evaluation/ablations.py
"""

import matplotlib.pyplot as plt
import pandas as pd

from common import (
    COLORS,
    LABELS,
    MAIN,
    TH_V,
    TH_VI,
    detection,
    load_predictions,
    mean_sd,
    per_run,
    representative_runs,
    rmse,
    save_figure,
    save_table,
    welch_p,
)
from swift_eew import paths

VARIANTS = [  # (config, label, color) from top to bottom of Figure 9
    ('indonesia_only', 'SWIFT Indonesia-Only', '#16A34A'),
    ('indonesia_only_uniform', 'SWIFT Indonesia-Only, uniform truncation', '#16A34A'),
    ('transfer20', '20-station pretraining', '#7FA7E8'),
    ('transfer20_uniform', '20-station pretraining, uniform truncation', '#7FA7E8'),
    ('transfer20_no_l2sp', '20-station pretraining, no L2-SP', '#7FA7E8'),
    ('transfer20_no_hinge', '20-station pretraining, no hinge penalty', '#7FA7E8'),
    ('transfer', 'SWIFT Transfer (100-station pretraining)', '#2563EB'),
    ('transfer_uniform', 'SWIFT Transfer, uniform truncation', '#2563EB'),
]
PAIRS = [
    ('transfer20', 'transfer'),
    ('transfer20', 'indonesia_only'),
    ('indonesia_only_uniform', 'indonesia_only'),
    ('transfer_uniform', 'transfer'),
    ('transfer20_uniform', 'transfer20'),
    ('transfer20_no_l2sp', 'transfer20'),
    ('transfer20_no_hinge', 'transfer20'),
    ('transfer20_uniform', 'indonesia_only'),
]


def scores(x):
    out = {'rmse': rmse(x), 'bias V+': (x['mean'] - x.target)[x.target >= TH_V].mean()}
    for name, th in (('V+', TH_V), ('VI+', TH_VI)):
        d = detection(x['mean'] >= th, x.target >= th)
        out[f'recall {name}'], out[f'precision {name}'] = d['recall'], d['precision']
    return out


def ablation_stats(runs):
    cols = ['rmse', 'recall V+', 'recall VI+', 'precision V+', 'precision VI+', 'bias V+']
    summary = runs.groupby(['config', 'horizon'])[cols].agg(['mean', 'std', 'count'])
    summary.columns = [' '.join(c) for c in summary.columns]
    save_table(summary.reset_index(), 'ablation_summary.csv')
    rows = []
    for a, b in PAIRS:
        for h in sorted(runs.horizon.unique()):
            A, B = (runs[(runs.config == c) & (runs.horizon == h)] for c in (a, b))
            if len(A) and len(B):
                rows.append(
                    {
                        'variant': a,
                        'reference': b,
                        'horizon': h,
                        **{f'{c}': f'{mean_sd(A[c])} vs {mean_sd(B[c])}' for c in cols[:3]},
                        **{f'p {c}': welch_p(A[c], B[c]) for c in cols[:3]},
                    }
                )
    save_table(pd.DataFrame(rows), 'ablation_tests.csv')
    print(pd.DataFrame(rows)[lambda d: d.horizon == 13.0].to_string(index=False))


def run_variability_figure(runs, rep):
    """(a) RMSE and (b) MMI V+ recall of the five runs versus horizon, (c) validation score during fine-tuning."""
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for c in MAIN:
        r = runs[runs.config == c]
        for a, col in zip(ax[:2], ('rmse', 'recall V+')):
            g = r.groupby('horizon')[col]
            m, sd = g.mean(), g.std()
            a.plot(m.index, m, '-', color=COLORS[c], lw=2, label=f'{LABELS[c]} (5 runs)')
            a.fill_between(m.index, m - sd, m + sd, color=COLORS[c], alpha=0.15)
            a.plot(r.horizon, r[col], '.', color=COLORS[c], ms=5, alpha=0.6)
            s = r[r.run == rep[c]].sort_values('horizon')
            a.plot(s.horizon, s[col], 's', mfc='none', mec=COLORS[c], ms=7)
        histories = [pd.read_csv(f) for f in sorted(paths.MODELS_DIR.glob(f'{c}_s*_history.csv'))]
        for h in histories:
            ax[2].plot(h.epoch, h.val_score, color=COLORS[c], lw=0.7, alpha=0.3)
        median = pd.concat([h.set_index('epoch').val_score for h in histories], axis=1).median(axis=1)
        ax[2].plot(median.index, median.values, color=COLORS[c], lw=2, label=f'{LABELS[c]} (median of 5)')
    ax[0].plot([], [], 's', mfc='none', mec='k', label='Run shown in Figure 5')
    ax[0].plot([], [], '.', color='k', label='Individual training runs')
    ax[0].set_ylabel('RMSE of log$_{10}$ PGA')
    ax[1].set_ylabel('MMI V+ recall')
    for a in ax[:2]:
        a.set_xlabel('Observation horizon $t_{\\rm warn}$ (s)')
    ax[2].set(xlabel='Fine-tuning epoch', ylabel='Validation score (weighted MAE)', ylim=(0.19, 0.30))
    for a, tag in zip(ax, 'abc'):
        a.set_title(f'({tag})', loc='left')
        a.grid(alpha=0.3, ls=':')
    ax[0].legend(fontsize=8)
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, 'run_variability')
    best = {
        c: [pd.read_csv(f).val_score.min() for f in sorted(paths.MODELS_DIR.glob(f'{c}_s*_history.csv'))] for c in MAIN
    }
    print('best validation score:', {c: mean_sd(v) for c, v in best.items()})


def ablation_figure(runs, horizon=13.0):
    """RMSE and MMI V+ recall at 13 s of each variant: runs as dots, mean as a bar."""
    rows = [v for v in VARIANTS if v[0] in set(runs.config)]
    x = runs[runs.horizon == horizon]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for a, col, label in zip(ax, ('rmse', 'recall V+'), ('RMSE at $t_{\\rm warn}$ = 13 s', 'MMI V+ recall at 13 s')):
        for i, (c, _, color) in enumerate(rows):
            y = len(rows) - 1 - i
            v = x.loc[x.config == c, col]
            a.plot(v, [y] * len(v), 'o', color=color, ms=6, alpha=0.7, mec='white', mew=0.8)
            a.plot([v.mean()] * 2, [y - 0.3, y + 0.3], color='k', lw=2)
        a.set_xlabel(label)
        a.grid(alpha=0.3, ls=':', axis='x')
    ax[0].set_yticks(range(len(rows)))
    ax[0].set_yticklabels([label for _, label, _ in rows][::-1], fontsize=9)
    ax[0].set_title('(a)', loc='left')
    ax[1].set_title('(b)', loc='left')
    fig.tight_layout()
    save_figure(fig, 'ablations')


def main():
    test = pd.concat([load_predictions(split='test'), load_predictions('swift_ablations', split='test')])
    runs = per_run(test, scores)
    save_table(runs, 'runs_scores.csv')
    ablation_stats(runs)
    run_variability_figure(runs, representative_runs())
    ablation_figure(runs)


if __name__ == '__main__':
    main()
