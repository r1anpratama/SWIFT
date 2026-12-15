"""Strong-motion detection and lead time (Section 3.2): detection statistics, Figure 7 and Figure 8.

Alerts are issued when the predictive mean reaches the threshold. Records whose recorded amplitude (peak seen so far)
has already reached the threshold are 'already exceeded', the other positives are 'still to come'.

    python evaluation/detection.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb

from accuracy import MMI_EDGES, MMI_NAMES
from common import (
    COLORS,
    LABELS,
    MAIN,
    TH_V,
    TH_VI,
    THRESHOLDS,
    TTSAM,
    detection,
    mean_sd,
    per_run,
    representative_runs,
    save_figure,
    save_table,
    test_predictions,
    welch_p,
)
from swift_eew.constants import MMI_PGA


def run_scores(x):
    out = {}
    for name, th in THRESHOLDS.items():
        pos = x.target >= th
        alert = x['mean'] >= th
        d = detection(alert, pos)
        out.update({f'{name} {k}': v for k, v in d.items()})
        out[f'{name} bias'] = (x['mean'] - x.target)[pos].mean()
        if 'log_peak' in x and x.log_peak.notna().all():
            done = pos & (x.log_peak >= th)
            out[f'{name} recall already exceeded'] = alert[done].mean()
            out[f'{name} recall still to come'] = alert[pos & ~done].mean()
            out[f'{name} n already exceeded'] = int(done.sum())
    return out


def detection_tables(df):
    runs = per_run(df[df.config.isin(MAIN)], run_scores)
    save_table(runs, 'detection_by_run.csv')
    tt = per_run(df[df.config == TTSAM], run_scores)
    rows = []
    for h, g in runs.groupby('horizon'):
        for col in [c for c in runs.columns if c.startswith('MMI')]:
            a, b = (g[g.config == c][col] for c in MAIN)
            rows.append(
                {
                    'horizon': h,
                    'metric': col,
                    LABELS[MAIN[0]]: mean_sd(a),
                    LABELS[MAIN[1]]: mean_sd(b),
                    'p': welch_p(a, b) if a.std() + b.std() > 0 else np.nan,
                    LABELS[TTSAM]: tt.loc[tt.horizon == h, col].iloc[0] if col in tt else np.nan,
                }
            )
    out = pd.DataFrame(rows)
    save_table(out, 'detection_summary.csv')
    x13 = df[(df.config == MAIN[0]) & (df.horizon == 13.0)].drop_duplicates(['event', 'station'])
    near = ((x13.target < TH_VI) & (x13.target >= TH_VI - 0.25)).sum()
    print(f'13 s: {(x13.target >= TH_VI).sum()} records >= MMI VI+, {near} within 0.25 log10 units below it')
    print(out[out.horizon == 13.0].to_string(index=False))


def detection_curves_figure(shown, horizon=13.0, stem='detection_curves'):
    """(a) Precision, (b) recall and (c) F1-score of mean-based alerts versus the PGA threshold, with the MMI on top."""
    thresholds = np.linspace(np.log10(0.025), np.log10(1.4), 100)
    edges_cm = 100 * 10**MMI_EDGES
    lo, hi = 100 * 10 ** thresholds[[0, -1]]
    with plt.rc_context({'font.size': 11}):  # drawn near print size: about 8 pt at the width of a page
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), sharey=True)
        for c, x in shown.items():
            x = x[x.horizon == horizon]
            scores = np.array(
                [[detection(x['mean'] > t, x.target > t)[k] for k in ('precision', 'recall')] for t in thresholds]
            )
            p, r = scores.T
            f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)
            for ax, y in zip(axes, (p, r, f1)):
                ax.plot(100 * 10**thresholds, y, color=COLORS[c], lw=1.8, label=LABELS[c])
        inside = edges_cm[(edges_cm > lo) & (edges_cm < hi)]
        bounds = np.r_[lo, inside, hi]
        first = int(np.searchsorted(edges_cm, lo))
        wide = np.diff(bounds) > 0.05 * (hi - lo)  # no label for a class too narrow to read (MMI II here)
        for ax, letter, name in zip(axes, 'abc', ('Precision', 'Recall', 'F1-score')):
            ax.set(xlabel='PGA threshold (cm/s$^2$)', ylim=(-0.02, 1.05), xlim=(lo, hi))
            ax.grid(axis='y', ls='--', alpha=0.45)
            for v in 100 * np.array(list(MMI_PGA.values())):  # MMI IV+, V+ and VI+ thresholds
                ax.axvline(v, color='#475569', ls=':', lw=1.2)
            top = ax.twiny()
            top.set_xlim(lo, hi)
            top.set_xticks(((bounds[:-1] + bounds[1:]) / 2)[wide])
            top.set_xticklabels(np.array(MMI_NAMES[first : first + len(bounds) - 1])[wide], fontweight='bold')
            top.tick_params(length=0)
            top.set_xlabel('MMI')
            top.set_title(f'({letter}) {name}', loc='left')
        axes[0].set_ylabel('Score')
        fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.07))
        fig.tight_layout()
        save_figure(fig, stem)


def first_alerts(x, horizon=13.0):
    """MMI V+ records at the first horizon (up to `horizon`) at which the predictive mean reaches the threshold."""
    q = x[(x.target >= TH_V) & (x.horizon <= horizon) & (x['mean'] >= TH_V)]
    return q.sort_values('horizon').groupby(['event', 'station']).first()


def lead_time(df, shown, horizon=13.0):
    """Lead times at 13 s (Section 3.2.2), first-crossing alerts over 3-13 s, and Figure 8."""
    x = df[df.config.isin(MAIN) & (df.horizon == horizon)]
    rec = x.drop_duplicates(['event', 'station'])
    pos = rec[rec.target >= TH_V]
    print(
        f'{horizon:g} s: {(rec.lead_s > 0).sum()} of {len(rec)} records with positive lead time '
        f'({(rec.lead_s > 0).mean():.1%}); median R of the others {rec[rec.lead_s <= 0].hypo_km.median():.1f} km; '
        f'MMI V+: {(pos.lead_s > 0).sum()} with positive lead time, {(pos.lead_s <= 0).sum()} at or after the PGA'
    )
    rows = []
    for run, g in x.groupby('run'):
        p = g[g.target >= TH_V]
        alert = p['mean'] >= TH_V
        warned = alert & (p.lead_s > 0)
        # alert at the first horizon (3-13 s) at which the mean reaches the threshold; a warning if before the PGA
        first = first_alerts(df[df.run == run], horizon)
        first_warned = first[first.lead_s > 0]
        neg = df[(df.run == run) & (df.target < TH_V) & (df.horizon <= horizon)]
        fa_ever = neg[neg['mean'] >= TH_V].groupby(['event', 'station']).ngroups
        tp_ever = len(first)
        fa_fixed = int(((g.target < TH_V) & (g['mean'] >= TH_V)).sum())
        rows.append(
            {
                'config': g.config.iloc[0],
                'run': run,
                'warned': int(warned.sum()),
                'lead_median': p.lead_s[warned].median(),
                'identified_after_pga': int((alert & (p.lead_s <= 0)).sum()),
                'first_crossing_warned': len(first_warned),
                'first_crossing_before_recorded': int((first_warned.log_peak < TH_V).sum()),
                'first_crossing_at_3_or_5_s': int(first_warned.horizon.isin([3.0, 5.0]).sum()),
                'first_crossing_lead_median': first_warned.lead_s.median(),
                'false_alarm_ratio_fixed': fa_fixed / max(fa_fixed + alert.sum(), 1),
                'false_alarm_ratio_first_crossing': fa_ever / max(fa_ever + tp_ever, 1),
            }
        )
    r = pd.DataFrame(rows)
    save_table(r, 'lead_time_by_run.csv')
    print(r.drop(columns='run').groupby('config').agg(['mean', 'std']).round(2).T.to_string())
    tt = shown[TTSAM]
    tt = tt[(tt.horizon == horizon) & (tt.target >= TH_V)]
    print(f'Adapted TT-SAM warns {int(((tt["mean"] >= TH_V) & (tt.lead_s > 0)).sum())} MMI V+ records at {horizon:g} s')
    lead_time_figure(df[df.config.isin(MAIN)], horizon)


@plt.rc_context({'font.size': 11})  # drawn near print size: about 8 pt at the width of a page
def lead_time_figure(df, horizon):
    """Figure 8: when the PGA of the MMI V+ records arrives, and how many earlier alerts warn (all five runs)."""
    hs = sorted(h for h in df.horizon.unique() if h <= horizon)
    rec = df[(df.horizon == horizon) & (df.target >= TH_V)].drop_duplicates(['event', 'station'])
    t_pga = rec.lead_s.values + horizon  # time of the PGA after the first P pick of the network
    n_late = int((t_pga > horizon).sum())
    fig, ax = plt.subplots(1, 3, figsize=(10, 4.3), gridspec_kw={'width_ratios': [1.15, 1.0, 1.0]})
    # (a) time of the PGA relative to the alert horizons
    a = ax[0]
    a.axvspan(horizon, 40, color='#E2E8F0', zorder=0)
    for h in hs:
        a.axvline(h, c='#475569', ls='--', lw=0.9, zorder=1)
        last = h == hs[-1]  # unit once, left-aligned so that it clears the 10 s label
        a.text(h - 0.6 * last, 1.01, f'{h:g}' + ' s' * last, transform=a.get_xaxis_transform(), ha='left' if last else 'center',
               va='bottom', fontsize=9, color='#475569')
    a.scatter(t_pga, rec.hypo_km, s=30, c='#DC2626', ec='k', lw=0.5, zorder=3)
    a.text(26.5, 0.04, f'PGA after {horizon:g} s:\n{n_late} records', transform=a.get_xaxis_transform(), ha='center',
           fontsize=9.5)
    a.text(6.5, 190, f'PGA before\n{horizon:g} s:\n{len(rec) - n_late} records', ha='center', va='center', fontsize=9.5,
           bbox=dict(fc='white', ec='none', pad=1.5))
    a.set(xlim=(0, 40), ylim=(0, rec.hypo_km.max() * 1.12), xlabel='Time of the PGA after the first P wave (s)',
          ylabel='Hypocentral distance $R$ (km)')
    a.set_title('(a) When the PGA arrives', loc='left', pad=18)
    # (b) records warned before their PGA: alert at the horizon versus the first alert, by horizon; five-run means
    b = ax[1]
    for k, c in enumerate(MAIN):
        rows = []
        for run, g in df[df.config == c].groupby('run'):
            x = g[(g.horizon == horizon) & (g.target >= TH_V)]
            first = first_alerts(g, horizon)
            first = first[first.lead_s > 0]
            rows.append([((x['mean'] >= TH_V) & (x.lead_s > 0)).sum()] + [(first.horizon == h).sum() for h in hs])
        n = np.array(rows, dtype=float)
        m, total = n.mean(0), n[:, 1:].sum(1)
        b.bar(k - 0.19, m[0], 0.34, color=COLORS[c], ec='k', lw=0.5, hatch='///', alpha=0.55, zorder=2)
        b.text(k - 0.19, m[0] + 1, f'{m[0]:.0f} ± {n[:, 0].std(ddof=1):.0f}', ha='center', fontsize=9.5)
        bottom = 0.0
        for j, h in enumerate(hs):
            shade = 1 - (1 - np.array(to_rgb(COLORS[c]))) * (1.0, 0.78, 0.58, 0.42, 0.28)[j]  # lighter for later horizons
            b.bar(k + 0.19, m[1 + j], 0.34, bottom=bottom, color=shade, ec='k', lw=0.5, zorder=2)
            if m[1 + j] >= 2.5:
                b.text(k + 0.19, bottom + m[1 + j] / 2, f'{h:g} s', ha='center', va='center', fontsize=8.5,
                       color='white' if j < 2 else 'k', zorder=3)
            bottom += m[1 + j]
        b.text(k + 0.19, bottom + 1, f'{total.mean():.0f} ± {total.std(ddof=1):.0f}', ha='center', fontsize=9.5)
    b.axhline(n_late, c='k', ls='--', lw=0.9, zorder=1)
    b.axhline(len(rec), c='k', ls=':', lw=0.9, zorder=1)
    b.set_xticks(range(len(MAIN)))
    b.set_xticklabels([LABELS[c].replace('SWIFT ', 'SWIFT\n') for c in MAIN])
    b.set(ylim=(0, 56), xlim=(-0.6, 1.6), ylabel=f'MMI V+ records (of {len(rec)})')
    b.set_title('(b) Warned before the PGA', loc='left', pad=18)
    # (c) records warned at least t seconds before their PGA by alerts at the first and the last horizon; five-run means
    d = ax[2]
    t = np.arange(0, 22.01, 0.05)
    for c in MAIN:
        for h, ls in ((horizon, '--'), (hs[0], '-')):
            x = df[(df.config == c) & (df.horizon == h) & (df.target >= TH_V)]
            leads = [g.lead_s[(g['mean'] >= TH_V) & (g.lead_s > 0)].values for _, g in x.groupby('run')]
            d.step(t, np.mean([[(lead >= max(v, 1e-9)).sum() for v in t] for lead in leads], axis=0), where='post',
                   c=COLORS[c], ls=ls, lw=2)
    d.set_yticks(range(0, 21, 5))
    d.set(xlim=(0, 22), ylim=(0, 22), xlabel='Lead time t (s)', ylabel='Records warned at least t s before PGA')
    d.set_title('(c) Lead time of warned records', loc='left', pad=18)
    d.legend(
        handles=[
            plt.Line2D([], [], c='#475569', ls='-', lw=2, label=f'Alert at {hs[0]:g} s'),
            plt.Line2D([], [], c='#475569', ls='--', lw=2, label=f'Alert at {horizon:g} s'),
        ]
        + [plt.Line2D([], [], c=COLORS[c], lw=2, label=LABELS[c]) for c in MAIN],
        loc='upper right',
        fontsize=8.5,
    )
    for x in ax:
        x.grid(alpha=0.3, ls=':')
    kinds = [
        plt.Rectangle((0, 0), 1, 1, fc='#CBD5E1', ec='k', lw=0.5, hatch='///', label=f'Alert at {horizon:g} s'),
        plt.Rectangle((0, 0), 1, 1, fc='#64748B', ec='k', lw=0.5,
                      label=f'First alert at {hs[0]:g}–{horizon:g} s (shaded by horizon)'),
        plt.Line2D([], [], c='#475569', ls='--', lw=0.9, label='Alert horizons (a)'),
        plt.Line2D([], [], c='k', ls='--', lw=0.9, label=f'Records with PGA after {horizon:g} s (b)'),
        plt.Line2D([], [], c='k', ls=':', lw=0.9, label='All MMI V+ records (b)'),
    ]
    fig.legend(handles=kinds, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.11), fontsize=9.5)
    fig.tight_layout()
    save_figure(fig, 'lead_time')


def main():
    df = test_predictions(with_ttsam=True)
    detection_tables(df)
    rep = representative_runs()
    shown = {TTSAM: df[df.config == TTSAM], **{c: df[df.run == rep[c]] for c in MAIN}}
    detection_curves_figure(shown)
    lead_time(df, shown)


if __name__ == '__main__':
    main()
