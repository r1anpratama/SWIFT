# Adapted TT-SAM

External baseline of the paper (Text S2): TT-SAM (Chen et al., 2026; https://github.com/JasonChang0320/TT-SAM)
trained once on the BMKG records with the pipeline of its original code, changed only where the data required it
(three-component acceleration at 100 Hz instead of velocity at 200 Hz). It was not tuned for the sparse network.

| File | Content |
|---|---|
| `ttsam_model.py`, `ttsam_dataset.py` | TT-SAM model and dataset code in the versions used here |
| `train_ttsam.py` | training on the BMKG records (2022 held out) |
| `predict_ttsam.py` | predictions on the SWIFT input records, in the table format of `evaluation/predict.py` |

TT-SAM takes at most 25 stations; stations beyond the first 25 triggered stations of an event are not predicted.

The files in this folder are licensed under GPL-3.0 (`LICENSE`), because they contain or use TT-SAM code.
