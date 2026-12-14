"""Shaking maps of the 2022 Cianjur (Figure 10) and 2026 Flores (Figure 11) earthquakes. Needs PyGMT.

Every panel interpolates the station predictions of one model in the same ShakeMap-like way: the Zhao et al. (2006)
GMPE with the catalog magnitude, epicentre and depth and a slope-based Vs30 grid (Wald & Allen, 2007), plus the
event-mean residual and a Gaussian-kernel interpolation of the station residuals. Cells farther than 60 km from an
evaluated station are blank, and intensities follow Worden et al. (2012). The triangles show the observed MMI.

Needs the prediction tables of the runs shown in Figure 5 and of Adapted TT-SAM for the Cianjur and Flores event
files (swift_cianjur.parquet and ttsam_cianjur.parquet in results/predictions/, likewise for Flores; see run_all.sh).

    python evaluation/shakemaps.py
"""

import tempfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pygmt
import xarray as xr
from scipy.ndimage import gaussian_filter

from common import LABELS, MAIN, TTSAM, load_predictions, representative_runs, save_table
from swift_eew import paths
from swift_eew.data import load_catalog
from swift_eew.inference import haversine_km

MMI_CPT = Path(__file__).with_name('mmi_usgs.cpt')
HORIZONS = (7.0, 13.0)
CORR_DEG, NUGGET, MASK_KM, NX = 0.35, 0.08, 60.0, 220
# Wald & Allen (2007) topographic slope -> Vs30 (active tectonic regions)
SLOPE = np.log10([1e-4, 2.2e-3, 6.3e-3, 1.8e-2, 5.0e-2, 0.10, 0.14, 0.25])
SLOPE_VS30 = np.array([180.0, 240.0, 310.0, 390.0, 520.0, 670.0, 760.0, 850.0])
EVENTS = {  # figure: (HDF5 file, event key, name in the files of the predictions)
    'shakemap_cianjur_2022': (paths.CIANJUR_DATASET, '20221121', 'cianjur'),
    'shakemap_flores_2026': (paths.FLORES_DATASET, '20260814', 'flores'),
}


def worden_mmi(log_gal):
    return np.clip(np.where(log_gal <= 1.57, 1.78 + 1.55 * log_gal, -1.60 + 3.70 * log_gal), 1.0, 10.0)


def zhao_site_term(vs30):
    return np.interp(vs30, [100.0, 200.0, 300.0, 600.0, 1100.0, 1500.0], [1.420, 1.420, 1.355, 1.344, 1.111, 0.293])


def gmpe_log10_gal(mag, depth, r_hypo, vs30):
    """Zhao et al. (2006) PGA (log10 gal) with a continuous site term."""
    ln = (
        1.101 * mag
        - 0.00564 * r_hypo
        - np.log(r_hypo + 0.0055 * np.exp(1.080 * mag))
        + 0.01412 * max(0.0, min(max(depth, 0.0), 125.0) - 15.0)
        + zhao_site_term(vs30)
    )
    return ln / np.log(10.0)


def vs30_grid(relief, region, n=NX):
    """Vs30 from the smoothed topographic slope of the relief grid."""
    lon, lat = np.linspace(region[0], region[1], n), np.linspace(region[2], region[3], n)
    z = np.maximum(relief.interp(lat=lat, lon=lon).values, 0.0)
    dy = (lat[-1] - lat[0]) / (n - 1) * 111132.0
    dx = np.cos(np.radians(lat))[:, None] * ((lon[-1] - lon[0]) / (n - 1) * 111320.0)
    slope = gaussian_filter(np.hypot(np.gradient(z, axis=1) / dx, np.gradient(z, axis=0) / dy), sigma=1.2)
    return lon, lat, np.interp(np.log10(np.clip(slope, 1e-4, 0.25)), SLOPE, SLOPE_VS30)


def interpolate(X, Y, gmpe_grid, lon, lat, gmpe_sta, log_sta):
    """GMPE + event-mean residual + kernel-interpolated within-event residuals (log10 gal)."""
    res = log_sta - gmpe_sta
    b = res.mean()
    w = np.exp(-((X[..., None] - lon) ** 2 + (Y[..., None] - lat) ** 2) / (2 * CORR_DEG**2))
    return gmpe_grid + b + (w * (res - b)).sum(-1) / (w.sum(-1) + NUGGET)


def station_table(event, name, runs):
    """Observed and predicted log10 PGA (m/s^2) per station and horizon, one column per model."""
    swift = load_predictions(f'swift_{name}')
    tt = load_predictions(f'ttsam_{name}')
    keep = ['horizon', 'station', 'lat', 'lon', 'target']
    d = swift[(swift.event == event) & swift.horizon.isin(HORIZONS)]
    out = d[d.run == runs[MAIN[0]]][keep].reset_index(drop=True)
    for c in MAIN:
        out[c] = d[d.run == runs[c]]['mean'].values
    tt = tt[tt.event == event].set_index(['horizon', 'station'])['mean']
    out[TTSAM] = tt.reindex(pd.MultiIndex.from_frame(out[['horizon', 'station']])).values  # NaN beyond 25 stations
    return out


def shakemap(stem, path, event, name, runs):
    ev = load_catalog(path).loc[event]
    d = station_table(event, name, runs)
    with h5py.File(path, 'r') as f:
        g = f['data'][event]
        all_sta = pd.DataFrame(
            {
                'station': [s.decode() for s in g['station_name'][:]],
                'lat': g['station_location'][:, 0],
                'lon': g['station_location'][:, 1],
            }
        )
    used = d[d.horizon == max(HORIZONS)]
    lo, la = np.r_[used.lon, ev.lon], np.r_[used.lat, ev.lat]
    cx, cy = (lo.min() + lo.max()) / 2, (la.min() + la.max()) / 2
    half = max((lo.max() - lo.min()) * np.cos(np.radians(cy)), la.max() - la.min()) / 2 + 0.45  # square map
    region = [cx - half / np.cos(np.radians(cy)), cx + half / np.cos(np.radians(cy)), cy - half, cy + half]
    relief = pygmt.datasets.load_earth_relief(resolution='30s', region=region).fillna(0.0)
    glon, glat, vs30 = vs30_grid(relief, region)
    X, Y = np.meshgrid(glon, glat)
    gmpe = gmpe_log10_gal(ev.magnitude, ev.depth, np.hypot(haversine_km(Y, X, ev.lat, ev.lon), ev.depth), vs30)
    models = [TTSAM, *MAIN]
    stats, panels = [], {}
    for h in HORIZONS:
        e = d[d.horizon == h]
        iy, ix = np.abs(glat[:, None] - e.lat.values).argmin(0), np.abs(glon[:, None] - e.lon.values).argmin(0)
        r_sta = np.hypot(haversine_km(e.lat.values, e.lon.values, ev.lat, ev.lon), ev.depth)
        gmpe_sta = gmpe_log10_gal(ev.magnitude, ev.depth, r_sta, vs30[iy, ix])
        near = np.min(
            np.hypot(
                (X[..., None] - e.lon.values) * 111.32 * np.cos(np.radians(Y[..., None])),
                (Y[..., None] - e.lat.values) * 110.57,
            ),
            axis=-1,
        )
        observed = worden_mmi(e.target.values + 2.0)  # log10 m/s^2 -> log10 gal
        for m in models:
            k = e[m].notna().values
            log_sta = e[m].values[k] + 2.0
            grid = worden_mmi(interpolate(X, Y, gmpe, e.lon.values[k], e.lat.values[k], gmpe_sta[k], log_sta))
            grid[near > MASK_KM] = np.nan
            panels[(h, m)] = (xr.DataArray(grid, coords=[('lat', glat), ('lon', glon)]), observed[k], e[k])
            err = worden_mmi(log_sta) - observed[k]
            stats.append(
                {
                    'event': event,
                    'horizon': h,
                    'model': LABELS[m],
                    'n': int(k.sum()),
                    'mae_mmi': np.abs(err).mean(),
                    'bias_mmi': err.mean(),
                    'rmse_log': np.sqrt(((e[m] - e.target) ** 2).mean()),
                    'n_mmi_v': int((observed[k] >= 4.5).sum()),
                    'hit_mmi_v': int(((observed[k] >= 4.5) & (worden_mmi(log_sta) >= 4.5)).sum()),
                }
            )

    relief_cpt = str(Path(tempfile.gettempdir()) / 'swift_relief_gray.cpt')
    pygmt.makecpt(cmap='gray', series=[-9000, 3500], output=relief_cpt)
    fig = pygmt.Figure()
    pygmt.config(
        FONT_ANNOT_PRIMARY='5p',
        FONT_TITLE='6.5p,Helvetica-Bold',
        MAP_FRAME_TYPE='fancy',
        MAP_FRAME_WIDTH='1.5p',
        MAP_TITLE_OFFSET='3p',
        MAP_TICK_LENGTH_PRIMARY='2p',
        FONT_LABEL='6p',
        FORMAT_GEO_MAP='ddd:mmF',
    )
    with fig.subplot(
        nrows=len(HORIZONS),
        ncols=len(models),
        subsize=('4c', '4c'),
        margins=['0.15c', '0.2c'],
        sharex='b',
        sharey='l',
        frame='a1f0.5',
    ):
        for r, h in enumerate(HORIZONS):
            for c, m in enumerate(models):
                grid, mmi, sta = panels[(h, m)]
                with fig.set_panel(panel=[r, c]):
                    fig.grdimage(
                        grid=relief,
                        region=region,
                        projection='M?',
                        cmap=relief_cpt,
                        shading=True,
                        frame=['a1f0.5', f'+t{LABELS[m]}'] if r == 0 else 'a1f0.5',
                    )
                    fig.coast(land='c', resolution='h')  # clip the intensity grid to land
                    fig.grdimage(grid=grid, cmap=str(MMI_CPT), nan_transparent=True, transparency=32)
                    with pygmt.clib.Session() as lib:
                        lib.call_module('coast', '-Q')
                    fig.coast(water='white', shorelines='0.5p,black', resolution='h')
                    idle = ~all_sta.station.isin(d[d.horizon == h].station)
                    fig.plot(
                        x=all_sta.lon[idle], y=all_sta.lat[idle], style='i0.15c', fill='white', pen='0.4p,gray40,dashed'
                    )
                    fig.plot(x=sta.lon, y=sta.lat, style='i0.21c', fill=mmi, cmap=str(MMI_CPT), pen='0.35p,black')
                    fig.plot(x=[ev.lon], y=[ev.lat], style='a0.25c', fill='black', pen='0.3p,black')
                    if r == 0 and c == 0:
                        fig.basemap(map_scale=f'jBL+w50k+o0.35c/0.3c+c{ev.lat:.1f}+f+u')
                    fig.text(
                        position='TL',
                        text=f'({"abcdefgh"[r * len(models) + c]}) {h:g} s',
                        font='5.5p,Helvetica-Bold',
                        offset='0.08c/-0.08c',
                        justify='TL',
                        fill='white@15',
                        clearance='0.03c/0.03c',
                    )
                    s = next(x for x in stats if x['horizon'] == h and x['model'] == LABELS[m])
                    fig.text(
                        position='BR',
                        text=f'MAE {s["mae_mmi"]:.2f}',
                        font='5.5p,Helvetica-Bold',
                        offset='-0.08c/0.08c',
                        justify='BR',
                        fill='white@15',
                        clearance='0.03c/0.03c',
                    )
    fig.colorbar(
        cmap=str(MMI_CPT), position='JBC+w7c/0.22c+h+o0/0.55c', frame=['xa1', 'x+lModified Mercalli Intensity']
    )
    paths.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(str(paths.FIGURES_DIR / f'{stem}.{ext}'), dpi=400)
    save_table(pd.DataFrame(stats), f'{stem}_stats.csv')
    print(pd.DataFrame(stats).round(3).to_string(index=False))


def main():
    runs = representative_runs()
    for stem, (path, event, name) in EVENTS.items():
        shakemap(stem, path, event, name, runs)


if __name__ == '__main__':
    main()
