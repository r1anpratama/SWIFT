"""Train SWIFT on the BMKG training events (2022 held out).

SWIFT Indonesia-Only starts from random weights, SWIFT Transfer from the TSMIP pretraining:

    python training/finetune.py --init scratch --lr-scale 3 --seed 0 --out models/indonesia_only_s0.pt
    python training/finetune.py --init models/pretrain_100sta.pt --seed 0 --out models/transfer_s0.pt

The learning rates are those selected on the validation events for each configuration.
"""

import argparse

from swift_eew import paths
from swift_eew.constants import INDONESIA
from swift_eew.data import events_with_strong_motion, load_catalog, oversample, split_events
from swift_eew.training import FINETUNE, Trainer, copy_taiwan_batchnorm, new_model, set_seed


def finetune(
    out, init=None, seed=0, lr_scale=1.0, strong_copies=4, cfg=FINETUNE, data=paths.COMBINED_DATASET, device='cuda'
):
    """``init``: pretrained checkpoint, or None for random weights (no L2-SP penalty then)."""
    set_seed(seed)
    catalog = load_catalog(data)
    train, val, _ = split_events(catalog, INDONESIA)
    strong = events_with_strong_motion(data, train)  # events with an MMI V+ record get extra copies
    model = new_model(device, init)
    copy_taiwan_batchnorm(model)
    cfg = cfg.replace(lr=tuple(lr * lr_scale for lr in cfg.lr), l2sp_weight=cfg.l2sp_weight if init else 0.0)
    trainer = Trainer(model, cfg, data, oversample(train, catalog, strong, strong_copies), val, device)
    return trainer.fit(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--init', required=True, help="pretrained checkpoint, or 'scratch'")
    ap.add_argument('--out', required=True, help='checkpoint to write')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr-scale', type=float, default=1.0, help='multiplies the three learning rates')
    ap.add_argument('--uniform-window', action='store_true', help='ablation: horizons drawn uniformly from 3-15 s')
    ap.add_argument('--no-l2sp', action='store_true', help='ablation: no L2-SP penalty')
    ap.add_argument('--no-hinge', action='store_true', help='ablation: no under-prediction hinge')
    args = ap.parse_args()
    cfg = FINETUNE
    if args.uniform_window:
        cfg = cfg.replace(window='uniform')
    if args.no_l2sp:
        cfg = cfg.replace(l2sp_weight=0.0)
    if args.no_hinge:
        cfg = cfg.replace(hinge_weight=0.0)
    finetune(args.out, None if args.init == 'scratch' else args.init, args.seed, args.lr_scale, cfg=cfg)


if __name__ == '__main__':
    main()
