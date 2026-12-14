import torch

from swift_eew.loss import AutoBalanceLoss
from swift_eew.model import SWIFT, mixture_mean_var


def small_batch(n_stations, seed=0):
    g = torch.Generator().manual_seed(seed)
    acc = torch.randn(1, n_stations, 3, 3000, generator=g) * 0.01
    meta = torch.rand(1, n_stations, 9, generator=g) + 0.5  # Vs30 column > 0: real stations
    return acc, meta


def test_output_shapes_and_mixture():
    model = SWIFT().eval()
    acc, meta = small_batch(4)
    pi, mu, sigma = model(acc, meta, torch.tensor([1]))
    assert pi.shape == mu.shape == sigma.shape == (1, 4, 5)
    assert torch.allclose(pi.sum(-1), torch.ones(1, 4)) and torch.all(sigma > 0.05)
    mean, var = mixture_mean_var(pi, mu, sigma)
    assert mean.shape == (1, 4) and torch.all(var > 0)


@torch.no_grad()
def test_padding_does_not_change_predictions():
    torch.manual_seed(0)
    model = SWIFT().eval()
    acc, meta = small_batch(3)
    alone = model(acc, meta, torch.tensor([1]))[1]
    pad_acc = torch.cat([acc, torch.zeros(1, 2, 3, 3000)], dim=1)
    pad_meta = torch.cat([meta, torch.zeros(1, 2, 9)], dim=1)  # Vs30 == 0 marks padding
    padded = model(pad_acc, pad_meta, torch.tensor([1]))[1][:, :3]
    assert torch.allclose(alone, padded, atol=1e-5)


def test_loss_hinge_only_above_class():
    loss = AutoBalanceLoss(hinge_weight=1.0, hinge_min_class=4)
    pi = torch.ones(1, 2, 1)
    mu, sigma = torch.full((1, 2, 1), -2.0), torch.ones(1, 2, 1)
    weak = torch.tensor([[-2.5, -2.5]])  # below class 4 (2.4 %g): no hinge
    strong = torch.tensor([[0.0, 0.0]])
    mask = torch.ones(1, 2)
    assert torch.isclose(loss(pi, mu, sigma, weak, mask), loss(pi, mu, sigma, weak, mask, hinge=False))
    assert loss(pi, mu, sigma, strong, mask) > loss(pi, mu, sigma, strong, mask, hinge=False)
