"""SWIFT: CNN waveform encoder, Transformer across stations and mixture density output (Section 2.3.1)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import META_COLUMNS, VS30_COLUMN

# The results in the paper were computed on the standard (non fast-path) attention kernels
if hasattr(torch.backends, 'mha'):
    torch.backends.mha.set_fastpath_enabled(False)


class DSBatchNorm1d(nn.Module):
    """Domain-specific batch normalization: one BatchNorm1d per domain (0 = Taiwan, 1 = Indonesia)."""

    def __init__(self, num_features, num_domains=2):
        super().__init__()
        self.bns = nn.ModuleList(nn.BatchNorm1d(num_features) for _ in range(num_domains))

    def forward(self, x, domain):
        out = torch.zeros_like(x)
        for d, bn in enumerate(self.bns):
            rows = domain == d
            if rows.any():
                out[rows] = bn(x[rows])
        return out


class WaveformCNN(nn.Module):
    """Four Conv1d blocks and two dense layers: (B, S, 3, 3000) accelerograms -> (B, S, d_model) features."""

    def __init__(self, d_model=500):
        super().__init__()
        channels = (3, 32, 64, 128, 256)
        for i in range(1, 5):
            setattr(self, f'conv{i}', nn.Conv1d(channels[i - 1], channels[i], kernel_size=8))
            setattr(self, f'bn{i}', DSBatchNorm1d(channels[i]))
        self.pool = nn.MaxPool1d(2, 2)
        self.fc = nn.Sequential(nn.Linear(256 * 180, 1024), nn.ReLU(), nn.Dropout(0.5), nn.Linear(1024, d_model))

    def forward(self, acc, domain):
        b, s, c, n = acc.shape
        x = acc.reshape(b * s, c, n)
        station_domain = domain.view(b, 1).expand(b, s).reshape(b * s)
        for i in range(1, 5):
            x = getattr(self, f'conv{i}')(x)
            x = self.pool(F.relu(getattr(self, f'bn{i}')(x, station_domain)))
        return self.fc(x.flatten(1)).view(b, s, -1)


class StationTransformer(nn.Module):
    """Adds the projected station features to the waveform features and applies self-attention across stations.

    Padded stations (Vs30 == 0) are excluded from attention.
    """

    def __init__(self, d_model=500, n_heads=10, num_layers=6, meta_dim=len(META_COLUMNS)):
        super().__init__()
        self.meta_norm = nn.LayerNorm(meta_dim)
        self.meta_proj = nn.Linear(meta_dim, d_model)
        self.cnn_norm = nn.LayerNorm(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=1000, dropout=0.1, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )  # unused with norm_first

    def forward(self, features, meta):
        x = self.cnn_norm(features) + self.meta_proj(self.meta_norm(meta))
        return self.transformer(x, src_key_padding_mask=meta[:, :, VS30_COLUMN] == 0)


class MDNHead(nn.Module):
    """Gaussian mixture of log10 PGA per station: weights pi, means mu and standard deviations sigma (B, S, K)."""

    def __init__(self, d_model=500, num_components=5):
        super().__init__()
        self.z_pi = nn.Linear(d_model, num_components)
        self.z_mu = nn.Linear(d_model, num_components)
        self.z_sigma = nn.Linear(d_model, num_components)

    def forward(self, x):
        pi = F.softmax(self.z_pi(x), dim=-1)
        mu = self.z_mu(x) - 2.0  # offset puts the initial means at moderate shaking while the weights stay small
        sigma = F.softplus(self.z_sigma(x)) + 0.05  # floor against variance collapse
        return pi, mu, sigma


class SWIFT(nn.Module):
    def __init__(self, d_model=500, n_heads=10, num_layers=6, num_components=5):
        super().__init__()
        self.feature_extractor = WaveformCNN(d_model)
        self.transformer_block = StationTransformer(d_model, n_heads, num_layers)
        self.mdn_head = MDNHead(d_model, num_components)

    def forward(self, acc, meta, domain):
        """acc (B, S, 3, 3000), meta (B, S, 9), domain (B,) -> pi, mu, sigma (B, S, K)."""
        return self.mdn_head(self.transformer_block(self.feature_extractor(acc, domain), meta))


def mixture_mean_var(pi, mu, sigma):
    """Mean and variance of the Gaussian mixture (within-component plus between-component variance)."""
    mean = (pi * mu).sum(-1)
    var = (pi * sigma**2).sum(-1) + (pi * mu**2).sum(-1) - mean**2
    return mean, var
