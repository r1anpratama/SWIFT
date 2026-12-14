"""Training loss: class-weighted mixture negative log-likelihood (AutoBalance) plus a hinge on under-prediction."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import mixture_mean_var

# Edges (%g) of the ten PGA classes used for the class weights; the hinge applies from class ``hinge_min_class``
CLASS_EDGES_PCT_G = (0.1, 0.25, 0.5, 2.4, 6.7, 13.0, 24.0, 44.0, 83.0)


def mixture_nll(pi, mu, sigma, target):
    """Negative log-likelihood of the target under the Gaussian mixture, per station (B, S)."""
    z = (target.unsqueeze(-1) - mu) / sigma
    log_normal = -torch.log(sigma) - 0.5 * math.log(2 * math.pi) - 0.5 * z**2
    return -torch.logsumexp(torch.log(pi + 1e-6) + log_normal, dim=-1)


class AutoBalanceLoss(nn.Module):
    """Mixture NLL weighted by PGA class, with class weights adapted on validation batches (Text S1).

    The weights softplus(alpha_c) of the ten classes are trained by a one-step hypergradient that lowers the
    class-balanced validation NLL (``balanced_nll``). ``hinge_weight`` adds mean(max(0, y - mean prediction)) over
    the stations of class >= ``hinge_min_class``.
    """

    def __init__(self, hinge_weight=0.0, hinge_min_class=3, num_classes=10):
        super().__init__()
        self.hinge_weight = float(hinge_weight)
        self.hinge_min_class = int(hinge_min_class)
        self.alpha_logits = nn.Parameter(torch.full((num_classes,), 0.5413))  # softplus(0.5413) = 1
        edges = torch.tensor(CLASS_EDGES_PCT_G) / 100.0 * 9.80665
        self.register_buffer('class_edges', torch.log10(edges))

    def pga_class(self, target):
        return torch.bucketize(target, self.class_edges).clamp(max=self.alpha_logits.numel() - 1)

    def forward(self, pi, mu, sigma, target, mask, hinge=True, detach_weights=True):
        """Weighted NLL (shifted by +3 so that it stays positive) plus the hinge; mask (B, S) selects stations."""
        nll = mixture_nll(pi, mu, sigma, target)
        cls = self.pga_class(target)
        alpha = self.alpha_logits[cls]
        if detach_weights:
            alpha = alpha.detach()
        loss = ((nll + 3.0) * F.softplus(alpha) * mask).sum() / (mask.sum() + 1e-8)
        if hinge and self.hinge_weight > 0:
            mean, _ = mixture_mean_var(pi, mu, sigma)
            strong = (cls >= self.hinge_min_class).float() * mask
            loss = loss + self.hinge_weight * (F.relu(target - mean) * strong).sum() / (strong.sum() + 1e-8)
        return loss

    def balanced_nll(self, pi, mu, sigma, target, mask):
        """Mean over the PGA classes present of the class-mean NLL (the objective of the class weights)."""
        nll = mixture_nll(pi, mu, sigma, target)
        cls = self.pga_class(target)
        valid = mask.bool()
        per_class = [nll[(cls == c) & valid].mean() for c in torch.unique(cls[valid])]
        return sum(per_class) / max(1, len(per_class))
