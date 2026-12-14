"""Per-record predictions of trained runs at the six observation horizons (input of the analysis scripts).

    python scripts/predict.py --runs runs/indonesia_only_s?.pt runs/transfer_s?.pt --out results/predictions.parquet
    python scripts/predict.py --runs runs/transfer20*_s?.pt runs/*_uniform_s?.pt \
        --out results/predictions_ablation.parquet
    python scripts/predict.py --runs runs/indonesia_only_s0.pt runs/transfer_s3.pt --data data/flores_event.hdf5 \
        --out results/predictions_flores.parquet
    python scripts/predict.py --domain taiwan --runs runs/pretrain_100sta.pt --out results/predictions_tsmip.parquet

On the combined dataset all events of one network are predicted (split column: train, val, test); on a file with a single
event (Cianjur, Flores) the split is 'event'. Run names are the checkpoint file names without extension.
"""

import argparse
from pathlib import Path

from swift_eew import paths
from swift_eew.constants import INDONESIA, TAIWAN
from swift_eew.data import load_catalog, split_events
from swift_eew.inference import predict
from swift_eew.training import load_model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='+', required=True, help='checkpoints')
    ap.add_argument('--data', default=str(paths.COMBINED_DATASET), help='HDF5 file')
    ap.add_argument('--out', required=True, help='parquet file to write')
    ap.add_argument('--domain', choices=('indonesia', 'taiwan'), default='indonesia', help='network to predict')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    catalog = load_catalog(args.data)
    if len(catalog) == 1:
        events = list(catalog.index)
        split = dict.fromkeys(events, 'event')
    else:
        train, val, test = split_events(catalog, TAIWAN if args.domain == 'taiwan' else INDONESIA)
        split = {**dict.fromkeys(train, 'train'), **dict.fromkeys(val, 'val'), **dict.fromkeys(test, 'test')}
        events = [e for e in catalog.index if split.get(e) in ('train', 'val')] + test
    models = {Path(r).stem: load_model(r, args.device) for r in args.runs}
    df = predict(models, args.data, events, split=split, device=args.device)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f'{len(df)} rows -> {args.out}')


if __name__ == '__main__':
    main()
