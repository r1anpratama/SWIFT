# results

Output of `evaluation/run_all.sh`. The tables and figures hold the numbers of the paper; some figures were redrawn for the
paper and look different there.

| Folder | Content |
|---|---|
| `predictions/` | predicted PGA of every model at every station (not in the repository, about 200 MB) |
| `tables/` | CSV files |
| `figures/` | PNG files; the script also writes a PDF of each |

## Figures

| Paper | File in `figures/` | Script in `evaluation/` |
|---|---|---|
| Figure 1 | `network_sparsity.png` | `dataset.py` |
| Figure 2 | `dataset_maps.png` | `dataset.py` |
| Figure 3 | `features_PGJM.png` | `dataset.py` |
| Figure 5 | `observed_vs_predicted.png` | `accuracy.py` |
| Figure 6 | `residuals.png` | `accuracy.py` |
| Figure 7 | `detection_curves.png` | `detection.py` |
| Figure 8 | `lead_time.png` | `detection.py` |
| Figure 9 | `ablations.png` | `ablations.py` |
| Figure 10 | `shakemap_cianjur_2022.png` | `shakemaps.py` |
| Figure 11 | `shakemap_flores_2026.png` | `shakemaps.py` |
| Figure S1 | `run_variability.png` | `ablations.py` |
| Figure S2 | `probabilistic.png` | `probabilistic.py` |
| Figure S3 | `mixture_alerts.png` | `probabilistic.py` |
| Figure S4 | `tsmip_observed_vs_predicted.png` | `pretraining_test.py` |
| Figure S5 | `tsmip_detection_curves.png` | `pretraining_test.py` |

Figure 4, the model architecture, was drawn by hand.

## Tables

| Paper | File in `tables/` | Script in `evaluation/` |
|---|---|---|
| Table 1 | `table1_rmse.csv` | `accuracy.py` |
| Table 2 | `table2_detection.csv` | `bootstrap.py` |
| Table S1 | `table_s1_regression.csv` | `accuracy.py` |
| Table S2 | `table_s2_mixture_alerts.csv` | `probabilistic.py` |
| Table S3 | `table_s3_validation_alerts.csv` | `probabilistic.py` |
| Table S4 | `table_s4_baselines.csv` | `single_station_baselines.py` |
| Table S5 | `table_s5_station_terms.csv` | `station_terms.py` |

The other CSV files hold the numbers behind the figures and the text, for example the scores of every run.
