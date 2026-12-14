"""Pretrained model on the held-out TSMIP events of 2016 (Text S1, Figures S4 and S5): regression statistics, observed
versus predicted PGA and detection curves, in the style of Figures 5 and 7.

    python evaluation/pretraining_test.py
"""

import matplotlib.pyplot as plt
import pandas as pd
from detection import detection_curves_figure, run_scores

from accuracy import density_scale, neighbour_density, regression_stats, scatter_panel
from common import PRETRAINED, load_predictions, save_figure, save_table


def main():
    df = load_predictions('pretrained_tsmip', split='test')
    stats = pd.DataFrame([{'t_warn': h, **regression_stats(x), **run_scores(x)} for h, x in df.groupby('horizon')])
    save_table(stats, 'tsmip_test_scores.csv')
    print(f'{df.event.nunique()} events')
    print(stats.T.to_string())

    fig, axes = plt.subplots(1, 3, figsize=(24, 6), gridspec_kw={'wspace': 0.3})
    data = [df[df.horizon == h] for h in (5.0, 7.0, 13.0)]
    dens = [neighbour_density(x.target.values, x['mean'].values) for x in data]
    norm = density_scale(fig, axes.tolist(), dens)
    for ax, x, z, letter in zip(axes, data, dens, 'abc'):
        scatter_panel(ax, x, z, norm, f'({letter}) {x.horizon.iloc[0]:g} s')
    save_figure(fig, 'tsmip_observed_vs_predicted')
    detection_curves_figure({PRETRAINED: df}, stem='tsmip_detection_curves')


if __name__ == '__main__':
    main()
