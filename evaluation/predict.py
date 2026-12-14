"""Per-record predictions of trained runs at the six observation horizons (input of the other evaluation scripts).

    python evaluation/predict.py --checkpoints models/indonesia_only_s?.pt models/transfer_s?.pt \
        --out results/predictions/swift.parquet
    python evaluation/predict.py --checkpoints models/indonesia_only_s0.pt models/transfer_s3.pt \
        --data data/flores_event.hdf5 --out results/predictions/swift_flores.parquet
    python evaluation/predict.py --checkpoints models/pretrain_100sta.pt --domain taiwan \
        --out results/predictions/pretrained_tsmip.parquet

On the combined dataset all events of one network are predicted (split column: train, val, test); on a file with a
single event (Cianjur, Flores) the split is 'event'. Run names are the checkpoint file names without extension.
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
    ap.add_argument('--checkpoints', nargs='+', required=True, help='trained models (.pt)')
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
    models = {Path(c).stem: load_model(c, args.device) for c in args.checkpoints}
    df = predict(models, args.data, events, split=split, device=args.device)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f'{len(df)} rows -> {args.out}')


if __name__ == '__main__':
    main()
