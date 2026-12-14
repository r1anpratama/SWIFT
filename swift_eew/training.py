"""Pretraining on TSMIP and fine-tuning on BMKG (Sections 2.3.3 and 2.4.2, Text S1).

Both stages run the same loop; they differ in the settings collected in ``StageConfig``.
"""

import dataclasses
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .constants import INDONESIA
from .data import EventDataset, collate
from .loss import AutoBalanceLoss
from .model import SWIFT, DSBatchNorm1d, mixture_mean_var


@dataclass
class StageConfig:
    lr: Tuple[float, float, float]  # first convolution block, other CNN layers, Transformer and output head
    max_epochs: int
    hinge_weight: float
    hinge_min_class: int  # PGA class from which the hinge applies (3: 0.5 %g, 4: 2.4 %g)
    clip_norm: float
    scheduler_patience: int  # epochs without improvement before the learning rates are halved
    warmup_epochs: int  # epochs with fixed class weights
    hypergrad_every: int  # batches between class-weight updates
    hypergrad_hinge: bool  # include the hinge in the training loss of the hypergradient
    alpha_lr: float
    alpha_range: Optional[Tuple[float, float]]
    val_weights: Dict[float, float]  # horizon (s) -> weight of its validation MAE in the early-stopping score
    min_delta: float = 0.0  # improvement of the score needed to reset early stopping
    patience: int = 20
    l2sp_weight: float = 0.0  # L2-SP penalty towards the initial CNN weights, first convolution block exempt
    loss_domain: Optional[int] = None  # train on the stations of this domain only (None: all)
    window: str = 'horizon_aware'  # training horizon sampling, see EventDataset
    max_stations: int = 100  # stations per event (first in file order)
    batch_size: int = 16

    def replace(self, **changes):
        return dataclasses.replace(self, **changes)


PRETRAIN = StageConfig(
    lr=(1e-4, 1e-4, 1e-4),
    max_epochs=150,
    hinge_weight=0.05,
    hinge_min_class=3,
    clip_norm=1.0,
    scheduler_patience=10,
    warmup_epochs=15,
    hypergrad_every=1,
    hypergrad_hinge=True,
    alpha_lr=0.01,
    alpha_range=None,
    val_weights={10.0: 1.0},
    min_delta=1e-4,
    window='uniform',
)
FINETUNE = StageConfig(
    lr=(4e-5, 2.5e-5, 5e-5),
    max_epochs=80,
    hinge_weight=0.04,
    hinge_min_class=4,
    clip_norm=1.5,
    scheduler_patience=8,
    warmup_epochs=12,
    hypergrad_every=4,
    hypergrad_hinge=False,
    alpha_lr=0.005,
    alpha_range=(0.2, 2.5),
    val_weights={3.0: 0.3, 5.0: 0.2, 10.0: 0.3, 15.0: 0.2},
    l2sp_weight=3e-5,
    loss_domain=INDONESIA,
)


def _repeat(loader):
    while True:
        yield from loader


def _is_first_block(name):
    return 'conv1' in name or 'bn1' in name


def parameter_groups(model, lr):
    cnn = list(model.feature_extractor.named_parameters())
    rest = [p for n, p in model.named_parameters() if not n.startswith('feature_extractor')]
    return [
        {'params': [p for n, p in cnn if _is_first_block(n)], 'lr': lr[0]},
        {'params': [p for n, p in cnn if not _is_first_block(n)], 'lr': lr[1]},
        {'params': rest, 'lr': lr[2]},
    ]


def copy_taiwan_batchnorm(model):
    """Start the Indonesian batch-normalization branch from the Taiwanese one."""
    for m in model.modules():
        if isinstance(m, DSBatchNorm1d):
            m.bns[1].load_state_dict(m.bns[0].state_dict())


class Trainer:
    def __init__(self, model, cfg: StageConfig, path, train_events, val_events, device):
        self.model, self.cfg, self.device = model.to(device), cfg, device
        self.train_loader = DataLoader(
            EventDataset(path, train_events, training=True, window=cfg.window, max_stations=cfg.max_stations),
            batch_size=cfg.batch_size,
            shuffle=True,
            drop_last=True,
            pin_memory=True,
            collate_fn=collate,
        )
        self.val_loaders = {
            h: DataLoader(
                EventDataset(path, val_events, horizon=h, max_stations=cfg.max_stations),
                batch_size=cfg.batch_size,
                pin_memory=True,
                collate_fn=collate,
            )
            for h in cfg.val_weights
        }
        self.hypergrad_batches = _repeat(self.val_loaders[10.0])
        self.loss = AutoBalanceLoss(cfg.hinge_weight, cfg.hinge_min_class).to(device)
        self.alpha_opt = torch.optim.Adam([self.loss.alpha_logits], lr=cfg.alpha_lr)
        self.opt = torch.optim.AdamW(parameter_groups(model, cfg.lr), weight_decay=1e-4)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.opt, mode='min', factor=0.5, patience=cfg.scheduler_patience, min_lr=1e-6
        )
        self.cnn_init = {n: p.detach().clone() for n, p in model.feature_extractor.named_parameters()}

    def station_mask(self, batch):
        mask = batch.valid
        if self.cfg.loss_domain is not None:
            mask = mask & (batch.domain == self.cfg.loss_domain).unsqueeze(1)
        return mask.float()

    def l2sp(self):
        return sum(
            ((p - self.cnn_init[n]) ** 2).sum()
            for n, p in self.model.feature_extractor.named_parameters()
            if not _is_first_block(n)
        )

    def update_class_weights(self, batch, mask):
        """One-step hypergradient of the class-balanced validation NLL with respect to the class weights."""
        val = next(self.hypergrad_batches).to(self.device)
        val_mask = self.station_mask(val)
        if not val_mask.any():
            return
        head = [p for p in self.model.mdn_head.parameters() if p.requires_grad]
        self.model.zero_grad()
        g_val = torch.autograd.grad(
            self.loss.balanced_nll(*self.model(val.acc, val.meta, val.domain), val.target, val_mask),
            head,
            retain_graph=True,
        )
        self.model.zero_grad()
        self.loss.zero_grad()
        train_loss = self.loss(
            *self.model(batch.acc, batch.meta, batch.domain),
            batch.target,
            mask,
            hinge=self.cfg.hypergrad_hinge,
            detach_weights=False,
        )
        g_train = torch.autograd.grad(train_loss, head, create_graph=True)
        alignment = sum((a * b.detach()).sum() for a, b in zip(g_train, g_val))
        grad = torch.autograd.grad(alignment, self.loss.alpha_logits, retain_graph=True)[0]
        self.alpha_opt.zero_grad()
        self.loss.alpha_logits.grad = -self.opt.param_groups[2]['lr'] * grad
        self.alpha_opt.step()
        if self.cfg.alpha_range:
            self.loss.alpha_logits.data.clamp_(*self.cfg.alpha_range)

    def train_epoch(self, epoch):
        self.model.train()
        total, n_batches = 0.0, 0
        for batch in self.train_loader:
            batch = batch.to(self.device)
            mask = self.station_mask(batch)
            if not mask.any():
                continue
            if epoch > self.cfg.warmup_epochs and n_batches % self.cfg.hypergrad_every == 0:
                self.update_class_weights(batch, mask)
            self.opt.zero_grad()
            loss = self.loss(*self.model(batch.acc, batch.meta, batch.domain), batch.target, mask)
            if self.cfg.l2sp_weight > 0:
                loss = loss + 0.5 * self.cfg.l2sp_weight * self.l2sp()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.cfg.clip_norm)
            self.opt.step()
            total += loss.item()
            n_batches += 1
        return total / max(1, n_batches)

    @torch.no_grad()
    def validate(self):
        """Validation MAE per horizon and the weighted early-stopping score."""
        self.model.eval()
        mae = {}
        for h, loader in self.val_loaders.items():
            err = []
            for batch in loader:
                batch = batch.to(self.device)
                mask = self.station_mask(batch).bool()
                if mask.any():
                    mean, _ = mixture_mean_var(*self.model(batch.acc, batch.meta, batch.domain))
                    err.append((mean - batch.target)[mask].abs().cpu().numpy())
            mae[h] = float(np.concatenate(err).mean())
        return sum(w * mae[h] for h, w in self.cfg.val_weights.items()), mae

    def fit(self, out_path):
        """Train with early stopping; the best model (lowest validation score) is saved to ``out_path``."""
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        best, best_epoch, stale, history = float('inf'), 0, 0, []
        for epoch in range(1, self.cfg.max_epochs + 1):
            t0 = time.time()
            train_loss = self.train_epoch(epoch)
            score, mae = self.validate()
            self.scheduler.step(score)
            history.append(
                {
                    'epoch': epoch,
                    'train_loss': train_loss,
                    'val_score': score,
                    **{f'val_mae_{h:g}s': v for h, v in mae.items()},
                    'lr': self.opt.param_groups[2]['lr'],
                    'time_s': time.time() - t0,
                }
            )
            print(
                f'epoch {epoch:3d}  train {train_loss:.4f}  val {score:.4f}  '
                + '  '.join(f'{h:g}s {v:.4f}' for h, v in mae.items()),
                flush=True,
            )
            if score < best - self.cfg.min_delta:
                best, best_epoch, stale = score, epoch, 0
                torch.save(
                    {
                        'model_state_dict': self.model.state_dict(),
                        'epoch': epoch,
                        'val_score': score,
                        'val_mae': mae,
                        'alpha_logits': self.loss.alpha_logits.detach().cpu(),
                        'config': dataclasses.asdict(self.cfg),
                    },
                    out_path,
                )
            else:
                stale += 1
                if stale >= self.cfg.patience:
                    break
        pd.DataFrame(history).to_csv(out_path.with_name(out_path.stem + '_history.csv'), index=False)
        print(f'best epoch {best_epoch}: validation score {best:.4f} -> {out_path}')
        return best


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def new_model(device, init=None):
    """SWIFT with random weights, optionally overwritten by the weights of the checkpoint ``init``."""
    model = SWIFT()
    if init is not None:
        model.load_state_dict(load_state_dict(init))
    return model.to(device)


def load_state_dict(path):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    return ckpt.get('model_state_dict', ckpt)


def load_model(path, device='cpu'):
    """SWIFT in evaluation mode from a checkpoint written by ``Trainer.fit``."""
    model = SWIFT()
    model.load_state_dict(load_state_dict(path))
    return model.to(device).eval()
