# data

Put the datasets here. They are not part of the repository: the files are large, and the BMKG records are not public.

| File | Size | Content | Needed for |
|---|---|---|---|
| `combined_dataset_100hz.hdf5` | 27 GB | all TSMIP and BMKG events | training and evaluation |
| `cianjur_event.hdf5` | 25 MB | Cianjur earthquake, 21 November 2022 | evaluation (Figure 10) |
| `flores_event.hdf5` | 5 MB | Flores earthquake, 14 August 2026 | evaluation (Figure 11) |
| `EEW_2017_2025_Vs30_integral.hdf5` | 4 GB | BMKG records in the TT-SAM layout | training Adapted TT-SAM only |

## Access

| Network | Events (training / validation / test) | Source |
|---|---|---|
| TSMIP, Taiwan, 1999–2019 | 904 / 226 / 129 (2016) | 2016: [Zenodo](https://doi.org/10.5281/zenodo.18885307) (Chen, 2026); other years: [GDMS](https://gdms.cwa.gov.tw) of the Central Weather Administration |
| BMKG, Indonesia, 2017–2025 | 1,064 / 267 / 202 (2022) | from [Rian Pratama](https://github.com/r1anpratama) upon reasonable request |

The preprocessing is described in Section 2.1 of the paper and is not part of this repository. The public file of the
2016 events is sampled at 200 Hz and prepared for TT-SAM, so it must first be converted to the layout below.

## File layout

Every file except the TT-SAM one has the same layout, which is also the layout for your own events.

**`data/<source>_<EQ_ID>/`**, one group per event (`tsmip_...` for Taiwan), with one row per station:

| Dataset | Content |
|---|---|
| `acc_traces`, `vel_traces`, `dis_traces` | stations × 3000 samples × 3 components: 30 s at 100 Hz, starting 5 s before the first P arrival (m/s², m/s, m) |
| `pga` | log10 of the peak three-component acceleration (m/s²) |
| `pga_time`, `p_picks` | time of the PGA and P arrival (samples) |
| `Vs30` | m/s, 0 if unknown |
| `station_location` | latitude, longitude, elevation |
| `station_name` | station code |

**`metadata/event_metadata`**, a pandas table with one row per event: `EQ_ID`, `year`, `magnitude`, `depth`, `event_lat`,
`event_lon`.
