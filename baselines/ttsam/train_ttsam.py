"""Train Adapted TT-SAM on the BMKG records (Text S2): the TT-SAM pipeline with 100 Hz three-component acceleration.

    python baselines/ttsam/train_ttsam.py --out runs/adapted_ttsam.pt

Settings of the original code, changed only where the data required it: 30 s at 100 Hz (CNN input 5665), at most 25
stations, 2022 held out, random 80/20 split of the remaining records, Adam (5e-5), 100 epochs, early stopping on the
validation loss (patience 20). Licensed under GPL-3.0 (LICENSE in this folder).
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, random_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ttsam_dataset import multiple_station_dataset  # noqa: E402
from ttsam_model import CNN, MDN, MLP, PositionEmbedding_Vs30, TransformerEncoder, full_model  # noqa: E402

from swift_eew import paths  # noqa: E402

BMKG_DATASET = paths.DATA_DIR / 'EEW_2017_2025_Vs30_integral.hdf5'  # BMKG records in the TT-SAM file layout
MAX_STATIONS, BATCH, COMPONENTS = 25, 16, 5


def build_model():
    cnn, pos, transformer = (
        CNN(mlp_input=5665).cuda(),
        PositionEmbedding_Vs30(emb_dim=150).cuda(),
        TransformerEncoder().cuda(),
    )
    mlp, mdn = MLP(input_shape=(150,), dims=(150, 100, 50, 30, 10)).cuda(), MDN(input_shape=(10,)).cuda()
    model = full_model(
        cnn,
        pos,
        transformer,
        mlp,
        mdn,
        max_station=MAX_STATIONS,
        pga_targets=MAX_STATIONS,
        emb_dim=150,
        data_length=3000,
    ).cuda()
    return model, [cnn, transformer, mlp, mdn]


def masked_nll(model, sample):
    """Gaussian-mixture NLL over the stations with a target (zero-padded targets are ignored)."""
    weight, sigma, mu = model(sample)
    label = sample['label'].reshape(BATCH, MAX_STATIONS, 1).cuda()
    mask = ~label.eq(0)
    y = torch.masked_select(label, mask).reshape(-1, 1)
    w, s, m = (torch.masked_select(x, mask).reshape(-1, COMPONENTS) for x in (weight, sigma, mu))
    nll = (w * torch.nn.GaussianNLLLoss(reduction='none')(m, y, s)).sum(axis=1).mean()
    return nll, ((w * m).sum(dim=1, keepdim=True) - y).abs().mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, help='checkpoint to write')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--patience', type=int, default=20)
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    model, parts = build_model()
    optimizer = torch.optim.Adam([{'params': p.parameters()} for p in parts], lr=5e-5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=7, min_lr=1e-6)
    data = multiple_station_dataset(
        str(BMKG_DATASET),
        mode='train',
        sampling_rate=100,
        data_length_sec=30,
        mask_waveform_sec=3,
        weight_label=False,
        oversample=1.5,
        oversample_mag=4,
        test_year=2022,
        mask_waveform_random=True,
        mag_threshold=0,
        label_key='pga',
        input_type='acc',
        station_blind=True,
        bias_to_closer_station=True,
        label_target=MAX_STATIONS,
        max_station_num=MAX_STATIONS,
    )
    n_train = int(len(data) * 0.8)
    torch.manual_seed(42)
    train, val = random_split(data, [n_train, len(data) - n_train])
    loaders = {
        k: DataLoader(d, batch_size=BATCH, shuffle=k == 'train', pin_memory=True, num_workers=2, drop_last=True)
        for k, d in (('train', train), ('val', val))
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    best, stale, history = float('inf'), 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = []
        for sample in loaders['train']:
            optimizer.zero_grad()
            loss, _ = masked_nll(model, sample)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_loss.append(loss.item())
        model.eval()
        with torch.no_grad():
            val = np.array([[x.item() for x in masked_nll(model, s)] for s in loaders['val']])
        val_loss, val_mae = val.mean(0)
        scheduler.step(val_loss)
        history.append(
            {
                'epoch': epoch,
                'train_loss': np.mean(train_loss),
                'val_loss': val_loss,
                'val_mae': val_mae,
                'lr': optimizer.param_groups[0]['lr'],
            }
        )
        print(f'epoch {epoch:3d}  train {np.mean(train_loss):.4f}  val {val_loss:.4f}  MAE {val_mae:.4f}', flush=True)
        if val_loss < best:
            best, stale = val_loss, 0
            torch.save(model.state_dict(), out)
        else:
            stale += 1
            if stale >= args.patience:
                break
    pd.DataFrame(history).to_csv(out.with_name(out.stem + '_history.csv'), index=False)


if __name__ == '__main__':
    main()
