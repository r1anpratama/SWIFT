"""Pretrain SWIFT on the TSMIP training events (2016 held out).

    python training/pretrain.py --out models/pretrain_100sta.pt
    python training/pretrain.py --max-stations 20 --out models/pretrain_20sta.pt   # ablation, Section 3.4
"""

import argparse

from swift_eew import paths
from swift_eew.constants import TAIWAN
from swift_eew.data import load_catalog, oversample, split_events
from swift_eew.training import PRETRAIN, Trainer, new_model, set_seed


def pretrain(out, max_stations=100, seed=42, cfg=PRETRAIN, data=paths.COMBINED_DATASET, device='cuda'):
    catalog = load_catalog(data)
    train, val, _ = split_events(catalog, TAIWAN)
    set_seed(seed)
    model = new_model(device)
    trainer = Trainer(model, cfg.replace(max_stations=max_stations), data, oversample(train, catalog), val, device)
    return trainer.fit(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, help='checkpoint to write')
    ap.add_argument('--max-stations', type=int, default=100, help='stations per Taiwanese event')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    pretrain(args.out, args.max_stations, args.seed)


if __name__ == '__main__':
    main()
