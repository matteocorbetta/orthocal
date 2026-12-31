import math

import pytest
import torch

from orthocal import AveragedHyperparameters, FixedHyperparameters, OrthogonalBias
from orthocal.bias.averaged import FromData
from orthocal.bias.hyperparameters import WeightedHyperparameters

N = 17


class Case:
    """1 input, 1 output, 2 parameters, a model linear in t. The best t is 0, 0 before noise."""

    def __init__(self):
        rng = torch.Generator().manual_seed(1)
        x = torch.linspace(0, 1, N, dtype=torch.double)
        self.x, self.A = x[:, None], torch.stack([x, torch.sin(4 * x)], dim=-1)
        self.g = self.A[:, None]
        noise = torch.randn(N, generator=rng, dtype=torch.double)
        self.y = (0.3 * torch.cos(9 * x) + 0.1 * noise)[:, None]
        best = torch.linalg.lstsq(self.A, self.y).solution[:, 0]
        steps = torch.randn(200, 2, generator=rng, dtype=torch.double)
        half = torch.linalg.cholesky(torch.linalg.inv(self.A.mT @ self.A))
        self.t = best + 0.15 * steps @ half.mT
        self.curves = self.t @ self.A.mT

    def averaged(self, **options) -> OrthogonalBias:
        bias = OrthogonalBias(self.x, self.y, AveragedHyperparameters(**options), [1.0])
        return bias.fitted_to(self.curves[:8], self.g.expand(8, -1, -1, -1))


@pytest.fixture(scope="module")
def case():
    return Case()


@pytest.fixture(scope="module")
def bias(case):
    return case.averaged()


def test_agrees_with_a_grid(case, bias):
    """The average over all hyperparameters, done the simple and slow way."""
    axes = [math.log(low) + (math.log(high) - math.log(low)) * (torch.arange(12) + 0.5) / 12
            for low, high in (FromData.BIAS_SD, FromData.LENGTHSCALE, FromData.NOISE_SD)]
    grid = torch.cartesian_prod(*axes).exp().tolist()
    each = [OrthogonalBias(case.x, case.y, FixedHyperparameters(*one), [1.0])
            .given(case.g).log_marginal(case.curves) for one in grid]
    expected = torch.stack(each).logsumexp(dim=0) - math.log(len(grid))
    found = bias.given(case.g).log_marginal(case.curves)
    misplaced = (found.softmax(dim=0) - expected.softmax(dim=0)).abs().sum() / 2
    assert misplaced < 0.05
    assert (found - expected).mean().abs() < 0.3


def test_the_same_seed_gives_the_same_score(case, bias):
    again, other = case.averaged(), case.averaged(seed=1)
    score, same, close = (b.given(case.g).log_marginal(case.curves) for b in (bias, again, other))
    assert torch.equal(score, same)
    assert not torch.equal(score, close)


def test_known_noise_is_kept(case):
    sets = case.averaged(noise_sd=0.1).hyperparameters.sets
    torch.testing.assert_close(torch.cat([s.noise_sd for s in sets]),
                               torch.full((len(sets),), 0.1, dtype=torch.double))


def test_the_range_holds_the_true_noise(bias):
    low, middle, high = bias.hyperparameters.range("noise_sd").ravel().tolist()
    assert low < 0.1 < high and low < middle < high
    assert "noise sd" in str(bias.hyperparameters)


def test_the_range_counts_the_shares():
    sets = [FixedHyperparameters(1.0, 1.0, noise) for noise in (3.0, 1.0, 2.0)]
    shares = torch.tensor([0.01, 0.01, 0.98], dtype=torch.double)
    found = WeightedHyperparameters(sets, torch.zeros(3), shares).range("noise_sd")
    assert found.ravel().tolist() == [2.0, 2.0, 2.0]


def test_the_bias_is_the_mixture(case):
    """Mean and variance of two GPs with weights, against the textbook formula."""
    sets = [FixedHyperparameters(0.3, 0.2, 0.1), FixedHyperparameters(0.5, 0.6, 0.2)]
    log_w = torch.tensor([0.0, 3.0], dtype=torch.double)
    x_new, curve = torch.tensor([0.13, 0.71], dtype=torch.double), case.curves[0]
    both = OrthogonalBias(case.x, case.y,
                          WeightedHyperparameters(sets, log_w, log_w.softmax(dim=0)), [1.0])
    found = both.given(case.g).posterior(x_new, curve)

    alone = [OrthogonalBias(case.x, case.y, one, [1.0]).given(case.g) for one in sets]
    scores = torch.stack([gp.log_marginal(curve) for gp in alone])
    w = (scores + log_w).softmax(dim=0)
    assert w.min() > 1e-3                                      # both of them count
    parts = [gp.posterior(x_new, curve) for gp in alone]
    mean = sum(p * one.mean for p, one in zip(w, parts))
    variance = sum(p * (one.variance + (one.mean - mean) ** 2) for p, one in zip(w, parts))
    torch.testing.assert_close(found.mean, mean)
    torch.testing.assert_close(found.variance, variance)


def test_two_outputs_many_t(case):
    """Shapes, with one curve per t."""
    y, g = case.y.repeat(1, 2), case.g.repeat(1, 2, 1)
    curves = case.curves.unflatten(-1, (N, 1)).repeat(1, 1, 2).flatten(1)
    bias = OrthogonalBias(case.x, y, AveragedHyperparameters(draws=32), [1.0, 1.0])
    gp = bias.fitted_to(curves[:4], g.expand(4, -1, -1, -1)).given(g.expand(5, -1, -1, -1))
    assert gp.log_marginal(curves[:5]).shape == (5,)
    assert gp.posterior(torch.tensor([0.1, 0.2, 0.3]), curves[:5]).mean.shape == (5, 3, 2)
