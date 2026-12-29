"""A small problem: 1 input, 2 outputs in different units, 3 parameters."""

import pytest
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize
from gpytorch.mlls import ExactMarginalLogLikelihood
from torch import Tensor

from orthocal import FixedHyperparameters, OrthogonalBias


class Problem:
    N, Q, P = 12, 2, 3
    BOUNDS = torch.tensor([[-1.0] * 3, [1.0] * 3], dtype=torch.double)
    THETA = torch.tensor([0.3, -0.2, 0.4], dtype=torch.double)
    UNIT = torch.tensor([10.0, 0.1], dtype=torch.double)

    def __init__(self, redundant: bool = False):
        """redundant: only t1 + t3 matters, not each."""
        self.redundant = redundant
        self.x = torch.linspace(0, 1, self.N, dtype=torch.double)[:, None]
        rng = torch.Generator().manual_seed(3)
        unexplained = torch.stack([torch.sin(9 * self.x[:, 0]), torch.cos(7 * self.x[:, 0])], -1)
        noise = 0.02 * torch.randn(self.N, self.Q, generator=rng, dtype=torch.double)
        self.y = self.model(self.THETA).unflatten(-1, (self.N, self.Q)) + self.UNIT * (
            0.1 * unexplained + noise)
        self.bias = OrthogonalBias(self.x, self.y, FixedHyperparameters(
            0.1 * self.UNIT, [[0.2], [0.2]], 0.02 * self.UNIT))

    def model(self, t: Tensor) -> Tensor:
        """(..., p) -> flat curves (..., n q)"""
        x, (a, b, c) = self.x[:, 0], (v[..., None] for v in t.unbind(-1))
        if self.redundant:
            a, c = a + c, torch.zeros_like(c)
        first = torch.sin(2 * x + a) + b * x + 0.2 * c * x**2
        second = torch.exp(-x * (1 + 0.5 * a)) + 0.7 * c * torch.cos(3 * x) + 0.1 * b
        return (torch.stack([first, second], dim=-1) * self.UNIT).flatten(-2)

    def gradient(self, t: Tensor) -> Tensor:
        """The exact one, (..., n, q, p)."""
        flat = t.reshape(-1, self.P)
        J = torch.func.vmap(torch.func.jacfwd(self.model))(flat)
        return J.reshape(*t.shape[:-1], self.N, self.Q, self.P)

    def runs(self, count: int) -> tuple[Tensor, Tensor]:
        u = torch.quasirandom.SobolEngine(self.P, scramble=True, seed=0).draw(count).double()
        T = self.BOUNDS[0] + u * (self.BOUNDS[1] - self.BOUNDS[0])
        return T, self.model(T)

    def emulator(self, T: Tensor, curves: Tensor) -> SingleTaskGP:
        gp = SingleTaskGP(T, curves, 1e-6 * curves.var(dim=0).expand_as(curves),
                          input_transform=Normalize(self.P, bounds=self.BOUNDS))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
        return gp


@pytest.fixture(scope="session")
def problem() -> Problem:
    return Problem()


@pytest.fixture(scope="session")
def redundant() -> Problem:
    return Problem(redundant=True)


@pytest.fixture(scope="session")
def runs(problem):
    return problem.runs(20)


@pytest.fixture(scope="session")
def emulator(problem, runs):
    return problem.emulator(*runs)
