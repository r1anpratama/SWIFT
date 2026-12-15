"""The datasets (Section 2.1): summary statistics, Figure 1 (network sparsity), Figure 2 (stations and PGA) and
Figure 3 (early-warning features at one station). Figure 2 draws shaded relief from the GMT remote data (PyGMT).

    python evaluation/dataset.py
"""

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LightSource
from scipy import stats

from common import save_figure, save_table
from swift_eew import paths
from swift_eew.constants import INDONESIA, MMI_LOG_PGA, SAMPLING_RATE, TAIWAN, TEST_YEAR
from swift_eew.data import domain_of, load_catalog
from swift_eew.data import station_features as data_station_features
from swift_eew.inference import haversine_km

NETWORKS = {TAIWAN: 'TSMIP (Taiwan)', INDONESIA: 'BMKG (Indonesia)'}
NETWORK_COLORS = {TAIWAN: '#1F5C58', INDONESIA: '#D2691E'}
MAP_REGION = {INDONESIA: (95.0, 116.0, -9.5, 6.0), TAIWAN: (119.9, 122.1, 21.8, 25.4)}
RELIEF_RESOLUTION = {INDONESIA: '01m', TAIWAN: '30s'}


def records():
    """One row per record: event, network, station, coordinates, Vs30, log10 PGA and epicentral distance."""
    cat = load_catalog(paths.COMBINED_DATASET)
    rows = []
    with h5py.File(paths.COMBINED_DATASET, 'r') as f:
        for key in f['data']:
            g = f['data'][key]
            loc = g['station_location'][:]
            rows.append(
                pd.DataFrame(
                    {
                        'event': key,
                        'domain': domain_of(key),
                        'station': [s.decode() for s in g['station_name'][:]],
                        'lat': loc[:, 0],
                        'lon': loc[:, 1],
                        'vs30': g['Vs30'][:],
                        'pga': g['pga'][:],
                    }
                )
            )
    rec = pd.concat(rows, ignore_index=True)
    ev = cat.loc[rec.event]
    rec['year'], rec['magnitude'] = ev.year.values, ev.magnitude.values
    rec['epi_km'] = haversine_km(rec.lat.values, rec.lon.values, ev.lat.values, ev.lon.values)
    return rec, cat


def summary(rec, cat):
    rows = []
    for d, name in NETWORKS.items():
        r, c = rec[rec.domain == d], cat[cat.domain == d]
        rows.append(
            {
                'network': name,
                'events': len(c),
                'records': len(r),
                'stations': r.station.nunique(),
                'years': f'{c.year.min()}-{c.year.max()}',
                'magnitude range': f'{c.magnitude.min()}-{c.magnitude.max()}',
                'median magnitude': c.magnitude.median(),
                'records within 200 km': (r.epi_km <= 200).mean(),
                'records without Vs30': int((r.vs30 == 0).sum()),
                'stations without Vs30': r[r.vs30 == 0].station.nunique(),
                'records >= MMI V': (r.pga >= MMI_LOG_PGA['V']).mean(),
            }
        )
    save_table(pd.DataFrame(rows), 'dataset_summary.csv')
    print(pd.DataFrame(rows).T.to_string())


def relief(region, resolution):
    import pygmt

    grid = pygmt.datasets.load_earth_relief(resolution=resolution, region=list(region)).fillna(0.0)
    return grid.values, (grid.lon.values.min(), grid.lon.values.max(), grid.lat.values.min(), grid.lat.values.max())


def station_maps(rec):
    """(a, b) stations colored by Vs30 on shaded relief; (c, d) log10 PGA of training and test records."""
    stations = (
        rec[rec.vs30 > 0]
        .groupby(['domain', 'station'])
        .agg(lat=('lat', 'first'), lon=('lon', 'first'), vs30=('vs30', 'median'))
        .reset_index()
    )
    fig = plt.figure(figsize=(12, 9))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.6, 1], width_ratios=[1.9, 1])
    ls = LightSource(azdeg=315, altdeg=45)
    vs30_norm = plt.Normalize(150, 900)
    for i, d in enumerate((INDONESIA, TAIWAN)):
        ax = fig.add_subplot(grid[0, i])
        z, extent = relief(MAP_REGION[d], RELIEF_RESOLUTION[d])
        ax.imshow(ls.hillshade(z, vert_exag=0.05), cmap='gray', extent=extent, origin='lower', alpha=0.45)
        ax.contour(
            np.linspace(extent[0], extent[1], z.shape[1]),
            np.linspace(extent[2], extent[3], z.shape[0]),
            z,
            [0],
            colors='k',
            linewidths=0.4,
        )
        s = stations[stations.domain == d]
        sc = ax.scatter(s.lon, s.lat, c=s.vs30, cmap='viridis_r', norm=vs30_norm, s=14, marker='^', ec='k', lw=0.3)
        if d == INDONESIA:
            p = s[s.station == 'PGJM']
            ax.scatter(p.lon, p.lat, s=110, marker='^', fc='none', ec='red', lw=1.5, label='PGJM (Figure 3)')
            ax.legend(loc='lower left', fontsize=8)
        ax.set(
            xlim=MAP_REGION[d][:2],
            ylim=MAP_REGION[d][2:],
            aspect='equal',
            xlabel='Longitude (°)',
            ylabel='Latitude (°)',
        )
        ax.set_title(f'({"ab"[i]}) {NETWORKS[d]} stations (n = {len(s)})', loc='left')
    fig.colorbar(sc, ax=ax, shrink=0.8, label='Vs30 (m/s)')
    for i, d in enumerate((INDONESIA, TAIWAN)):
        ax = fig.add_subplot(grid[1, i])
        r = rec[rec.domain == d]
        test = r.year == TEST_YEAR[d]
        bins = np.linspace(-3.5, 1.5, 41)
        ax.hist(
            r.pga[~test],
            bins=bins,
            color=NETWORK_COLORS[d],
            alpha=0.6,
            label=f'Training and validation ({(~test).sum()})',
        )
        ax.hist(r.pga[test], bins=bins, color='k', histtype='step', lw=1.2, label=f'Test {TEST_YEAR[d]} ({test.sum()})')
        ax.axvline(MMI_LOG_PGA['V'], color='r', ls='--', lw=1, label='MMI V+ threshold')
        ax.set(yscale='log', xlabel='log$_{10}$ PGA (m/s$^2$)', ylabel='Records')
        ax.set_title(f'({"cd"[i]}) {NETWORKS[d].split()[0]}', loc='left')
        ax.legend(fontsize=8)
    save_figure(fig, 'dataset_maps')


def nn_median_km(lat, lon):
    if len(lat) < 2:
        return np.nan
    d = haversine_km(lat[:, None], lon[:, None], lat[None], lon[None])
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(1)))


def network_sparsity_figure(rec):
    """(a) recording stations per event and (b) median nearest-neighbor distance between them, per network."""
    per_event = (
        rec.groupby(['domain', 'event'])
        .apply(lambda g: pd.Series({'n': len(g), 'nn': nn_median_km(g.lat.values, g.lon.values)}))
        .reset_index()
    )
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    out = []
    for a, col, bins, label in (
        (ax[0], 'n', np.logspace(0, np.log10(500), 30), 'Recording stations per event'),
        (
            ax[1],
            'nn',
            np.logspace(np.log10(0.5), np.log10(300), 30),
            'Median nearest-neighbor distance between recording stations (km)',
        ),
    ):
        v = {d: per_event[per_event.domain == d][col].dropna() for d in NETWORKS}
        ks = stats.ks_2samp(v[TAIWAN], v[INDONESIA])
        for d, x in v.items():
            a.hist(
                x,
                bins=bins,
                color=NETWORK_COLORS[d],
                alpha=0.55,
                label=f'{NETWORKS[d]}: median {np.median(x):.{0 if col == "n" else 1}f}{"" if col == "n" else " km"}',
            )
            a.axvline(np.median(x), color=NETWORK_COLORS[d], ls='--', lw=1.5)
            out.append(
                {
                    'quantity': col,
                    'network': NETWORKS[d],
                    'events': len(x),
                    'mean': x.mean(),
                    'median': x.median(),
                    'max': x.max(),
                    'ks_D': ks.statistic,
                    'ks_p': ks.pvalue,
                }
            )
        a.set(xscale='log', xlabel=label, ylabel='Number of events', ylim=(0, a.get_ylim()[1] * 1.15))  # room for the legend
        a.set_title(f'({"ab"[col == "nn"]}) KS D = {ks.statistic:.2f}', loc='left', fontsize=10)
        h, lab = a.get_legend_handles_labels()
        a.legend(h[::-1], lab[::-1], fontsize=8, loc='upper right')  # BMKG first, as in the text
        a.grid(alpha=0.3, ls=':')
    ax[0].axvline(100, color='k', ls=':', lw=1)
    fig.tight_layout()
    save_figure(fig, 'network_sparsity')
    save_table(pd.DataFrame(out), 'network_sparsity_stats.csv')


def station_features(event='eew_847362', station='PGJM', window_s=3.0):
    """The four waveform features of SWIFT at one station, each at time t from all samples up to t (Section 2.2)."""
    with h5py.File(paths.COMBINED_DATASET, 'r') as f:
        g = f['data'][event]
        i = [s.decode() for s in g['station_name'][:]].index(station)
        acc, vel, dis, p = g['acc_traces'][i], g['vel_traces'][i], g['dis_traces'][i], int(g['p_picks'][i])
    t = np.arange(acc.shape[0]) / SAMPLING_RATE
    end = p + int(window_s * SAMPLING_RATE)
    v2, d2 = (vel**2).sum(axis=1), (dis**2).sum(axis=1)
    feats = {  # as swift_eew.data.station_features, evaluated on the traces cut at every sample
        'A': np.maximum.accumulate(np.linalg.norm(acc, axis=1)),
        'Pd': np.maximum.accumulate(np.abs(dis).max(axis=1)),
        'CVAV': np.cumsum(np.sqrt(v2)) / SAMPLING_RATE,
        'Tp': 2 * np.pi * np.sqrt(np.cumsum(d2) / (np.cumsum(v2) + 1e-8)),
    }
    ref = data_station_features(*(x[None, :end] for x in (acc, vel, dis)))
    got = (np.log10(feats['Pd'][end - 1] + 1e-8), np.log10(feats['CVAV'][end - 1] + 1e-8), feats['Tp'][end - 1])
    assert np.allclose(np.ravel(ref[:3]), got, rtol=1e-4), (ref, got)
    comps = {'Z': 2, 'H1': 0, 'H2': 1}
    fig, ax = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
    for a in ax:
        a.axvline(p / SAMPLING_RATE, color='red', ls='--', lw=1.2)
        a.axvspan(p / SAMPLING_RATE, end / SAMPLING_RATE, color='yellow', alpha=0.3)
        a.grid(alpha=0.3, ls=':')
    for (name, k), c in zip(comps.items(), ('k', '#2563eb', '#f97316')):
        ax[0].plot(t, acc[:, k], color=c, lw=0.6, label=name)
        ax[1].plot(t, dis[:, k], color=c, lw=0.9, label=name)
    ax[0].plot(t, feats['A'], color='#64748b', lw=1.6, label='A (three-component vector)')
    ax[0].set_ylabel('Acceleration (m/s$^2$)')
    ax[1].plot(t, feats['Pd'], color='#64748b', lw=1.6, label='$P_d$ (largest |displacement|)')
    ax[1].set_ylabel('Displacement (m)')
    ax[2].plot(t, feats['CVAV'], color='#15803d', lw=1.4)
    ax[2].set_ylabel('CVAV (m)')
    k = p + int(0.2 * SAMPLING_RATE)  # Tp of the first 0.2 s after P rests on a few samples
    ax[3].plot(t[k:], feats['Tp'][k:], color='#7c3aed', lw=1.4)
    ax[3].set(ylabel='$T_p$ (s)', xlabel='Time (s)')
    for a, letter in zip(ax, 'abcd'):
        a.text(-0.1, 1.02, f'({letter})', transform=a.transAxes, fontweight='bold', fontsize=12)
    for a in ax[:2]:
        a.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)
    fig.tight_layout()
    save_figure(fig, 'features_PGJM')
    print(f'at {window_s:g} s: Pd = {feats["Pd"][end - 1]:.3e} m, CVAV = {feats["CVAV"][end - 1]:.3e} m, '
          f'Tp = {feats["Tp"][end - 1]:.2f} s, A = {feats["A"][end - 1]:.3f} m/s2')


def main():
    rec, cat = records()
    summary(rec, cat)
    station_maps(rec)
    network_sparsity_figure(rec)
    station_features()


if __name__ == '__main__':
    main()
