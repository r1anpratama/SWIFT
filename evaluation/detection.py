"""Strong-motion detection and lead time (Section 3.2): detection statistics, Figure 7 and Figure 8.

Alerts are issued when the predictive mean reaches the threshold. Records whose recorded amplitude (peak seen so far)
has already reached the threshold are 'already exceeded', the other positives are 'still to come'.

    python evaluation/detection.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
    lead_time_figure(rec, shown, horizon)


@plt.rc_context({'font.size': 11})  # drawn near print size: about 8 pt at the width of a page
def lead_time_figure(rec, shown, horizon):
    pos = rec.target >= TH_V
    per = {c: shown[c][shown[c].horizon == horizon].set_index(['event', 'station'])['mean'] for c in shown}
    key = pd.MultiIndex.from_frame(rec[['event', 'station']])
    pred = {c: per[c].reindex(key).values for c in shown}  # NaN: not predicted (Adapted TT-SAM, beyond 25 stations)
    fig, ax = plt.subplots(1, 3, figsize=(9.5, 4.4), gridspec_kw={'width_ratios': [1.1, 0.9, 1.3]})
    hit = pos.values & (pred['transfer'] >= TH_V)
    ax[0].scatter(rec.hypo_km, rec.lead_s, s=6, c='#94A3B8', alpha=0.35, lw=0, label=f'All records (N={len(rec)})')
    ax[0].scatter(
        rec.hypo_km[hit], rec.lead_s[hit], s=26, c='#DC2626', ec='k', lw=0.6, label='MMI V+, detected'
    )
    miss = pos.values & ~hit
    ax[0].scatter(rec.hypo_km[miss], rec.lead_s[miss], s=26, fc='white', ec='#DC2626', lw=1.2, label='MMI V+, missed')
    ax[0].axhline(0, c='k', lw=1)
    ax[0].set(xlabel='Hypocentral distance $R$ (km)', ylabel='Lead time to the recorded PGA (s)')
    ax[0].set_title(f'(a) Lead time at $t_{{\\rm warn}}$ = {horizon:g} s', loc='left')
    ax[0].legend(fontsize=9.5, loc='upper left')
    n_pos, n_ahead = int(pos.sum()), int((pos & (rec.lead_s > 0)).sum())
    cats = [
        ('Alert before PGA', rec.lead_s.values > 0, n_ahead),
        ('Alert after PGA', rec.lead_s.values <= 0, n_pos - n_ahead),
        ('All MMI V+', True, n_pos),
    ]
    for k, c in enumerate(shown):
        det = pos.values & (pred[c] >= TH_V)
        counts = [int((det & sel).sum()) for _, sel, _ in cats]
        bars = ax[1].bar(
            np.arange(3) + (k - 1) * 0.2,
            [100 * n / tot for n, (_, _, tot) in zip(counts, cats)],
            0.2,
            color=COLORS[c],
            ec='k',
            lw=0.5,
            label=LABELS[c],
        )
        for bar, n, (_, _, tot) in zip(bars, counts, cats):
            ax[1].text(bar.get_x() + 0.1, bar.get_height() + 1, f'{n}/{tot}', ha='center', fontsize=9, rotation=90)
        fixed = rec.lead_s.values[det & (rec.lead_s.values > 0)]
        first = first_alerts(shown[c], horizon).lead_s
        for dx, lead, filled in ((-0.19, fixed, True), (0.19, first[first > 0].values, False)):
            ax[2].scatter(
                np.full(len(lead), k + dx) + np.linspace(-0.08, 0.08, max(len(lead), 1))[: len(lead)],
                lead,
                fc=COLORS[c] if filled else 'white',
                ec='k' if filled else COLORS[c],
                lw=0.5 if filled else 1.1,
                s=18,
            )
            if len(lead):
                ax[2].plot([k + dx - 0.14, k + dx + 0.14], [np.median(lead)] * 2, c='k', lw=2)
        if not len(fixed) and not (first > 0).any():
            ax[2].text(k, 1, 'no alerts', ha='center', fontsize=9.5, color='#475569')
    ax[1].set_xticks(range(3))
    ax[1].set_xticklabels(['Before\nPGA', 'After\nPGA', 'All'])
    ax[1].set(ylabel='MMI V+ records (%)', ylim=(0, 115))
    ax[1].set_title('(b) MMI V+ detection', loc='left')
    ax[2].set_xticks(range(len(shown)))
    ax[2].set_xlim(-0.5, len(shown) - 0.5)  # keep an empty first column inside the panel
    ax[2].set_xticklabels([LABELS[c].replace(' ', '\n', 1).replace('Indonesia-', 'Indonesia-\n') for c in shown], fontsize=10)
    ax[2].set_ylabel('Lead time of warned MMI V+ records (s)')
    ax[2].set_ylim(top=ax[2].get_ylim()[1] * 1.2)  # room for the legend above the points
    ax[2].set_title('(c) Delivered lead time', loc='left')
    kinds = [
        plt.Line2D([], [], ls='', marker='o', mfc='#94A3B8', mec='k', label=f'Alert at {horizon:g} s'),
        plt.Line2D([], [], ls='', marker='o', mfc='white', mec='#64748B', label=f'First alert, 3–{horizon:g} s'),
    ]
    ax[2].legend(handles=kinds, fontsize=9.5, loc='upper left')
    for a in ax:
        a.grid(alpha=0.3, ls=':')
    fig.legend(*ax[1].get_legend_handles_labels(), loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.07))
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
