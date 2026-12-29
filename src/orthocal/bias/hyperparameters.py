"""The numbers that describe the bias GP, for each output: given, or fitted to the data."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize
from torch import Tensor
from torch.types import Number

from orthocal.bias.kernel import squared_exponential

type ArrayLike = Tensor | list | tuple | Number


@dataclass(frozen=True)
class Residuals:
    """What the solver leaves unexplained at a few candidate t, divided by the scales.

    x           operating points, (n, d)
    r           measurements minus curve, (candidates, q, n)
    g           df/dt along the directions that are imposed, (candidates, q, n, p)
    scales      size of each output, (q,)
    """

    x: Tensor
    r: Tensor
    g: Tensor
    scales: Tensor


class Hyperparameters(ABC):
    """Where the numbers come from."""

    @abstractmethod
    def check(self, q: int, d: int) -> None:
        """Do they fit an experiment with q outputs and d inputs?"""

    @abstractmethod
    def fit(self, residuals: Residuals) -> FixedHyperparameters:
        """The values to use, given what the runs leave unexplained."""


def _check_shapes(owner: Hyperparameters, expected: dict[str, tuple[int, ...]]) -> None:
    for name, shape in expected.items():
        found = tuple(getattr(owner, name).shape)
        if found != shape:
            raise ValueError(f"{name} has shape {found}, expected {shape}")


class FixedHyperparameters(Hyperparameters):
    """Values that you give. They are taken as certain.

    bias_sd        typical size of the bias, one per output, in the units of that output
    lengthscales   how far x must move before the bias changes, in the units of x:
                   one row per output, one column per input
    noise_sd       measurement error, one per output, in the units of that output
    """

    def __init__(self, bias_sd: ArrayLike, lengthscales: ArrayLike, noise_sd: ArrayLike):
        self.bias_sd = torch.atleast_1d(torch.as_tensor(bias_sd, dtype=torch.double))
        self.lengthscales = torch.atleast_2d(torch.as_tensor(lengthscales, dtype=torch.double))
        self.noise_sd = torch.atleast_1d(torch.as_tensor(noise_sd, dtype=torch.double))
        for name in ("bias_sd", "lengthscales", "noise_sd"):
            if not (getattr(self, name) > 0).all():
                raise ValueError(f"{name} must be positive")

    def check(self, q: int, d: int) -> None:
        _check_shapes(self, {"bias_sd": (q,), "lengthscales": (q, d), "noise_sd": (q,)})

    def fit(self, residuals: Residuals) -> FixedHyperparameters:
        return self

    def __str__(self) -> str:
        rows = zip(self.bias_sd.tolist(), self.noise_sd.tolist(), self.lengthscales.tolist())
        return "\n".join(
            f"output {j + 1}: bias sd {sd:.3g}, noise sd {noise:.3g}, lengthscales "
            + ", ".join(f"{v:.3g}" for v in lengths) for j, (sd, noise, lengths) in enumerate(rows))


class FittedHyperparameters(Hyperparameters):
    """One best set of values: those under which the measurements are most plausible.

    The bias is what the solver leaves unexplained, so it depends on t. We look at a few
    candidates, the best runs, and maximise log p(y | t, hyperparameters) over both.

    noise_sd   the measurement error, one per output, if you know it. Worth giving: with few
               measurements, the fit may take the noise for bias, and is then too sure of t.

    The fit stays inside these limits. Sizes are fractions of the scale of the output, and
    lengthscales are fractions of the range of the input.
    """

    BIAS_SD, NOISE_SD, LENGTHSCALE = (0.03, 3.0), (0.01, 1.0), (0.05, 3.0)
    #: The fit starts from every pair of these. It is then completed from the best few.
    START_NOISE, START_LENGTHSCALE, COMPLETED = (0.03, 0.2), (0.1, 0.3, 1.0), 2

    def __init__(self, noise_sd: ArrayLike | None = None):
        self.noise_sd = None if noise_sd is None else torch.atleast_1d(
            torch.as_tensor(noise_sd, dtype=torch.double))
        if self.noise_sd is not None and not (self.noise_sd > 0).all():
            raise ValueError("noise_sd must be positive")

    def check(self, q: int, d: int) -> None:
        if self.noise_sd is not None:
            _check_shapes(self, {"noise_sd": (q,)})

    def fit(self, residuals: Residuals) -> FixedHyperparameters:
        """Everything is fitted on a log scale, all outputs together: the condition ties them."""
        (_, q, _), d, scales = residuals.r.shape, residuals.x.shape[1], residuals.scales
        width = residuals.x.max(dim=0).values - residuals.x.min(dim=0).values
        width = torch.where(width > 0, width, 1.0)

        def unpack(z: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            """One row of z per output -> scaled bias sd, lengthscales, scaled noise sd."""
            v = z.reshape(q, -1).exp()
            noise = v[:, 1 + d] if self.noise_sd is None else self.noise_sd / scales
            return v[:, 0], v[:, 1:1 + d] * width, noise

        def loss(z: np.ndarray) -> tuple[float, np.ndarray]:
            with torch.enable_grad():
                z = torch.as_tensor(z, dtype=torch.double).requires_grad_()
                value = -self._log_marginal(residuals, *unpack(z)).max()
                value.backward()
            return value.item(), z.grad.numpy()

        rms = residuals.r.square().mean(dim=-1).sqrt().amin(dim=0).clamp(*self.BIAS_SD)
        fitted_noise = self.noise_sd is None
        limits = [self.BIAS_SD] + [self.LENGTHSCALE] * d + [self.NOISE_SD] * fitted_noise
        starts = [np.log([[size] + [length] * d + [noise] * fitted_noise for size in rms.tolist()])
                  for length in self.START_LENGTHSCALE
                  for noise in (self.START_NOISE if fitted_noise else (0.0,))]
        starts = sorted((z.ravel() for z in starts), key=lambda z: loss(z)[0])[:self.COMPLETED]
        fits = [minimize(loss, z, jac=True, method="L-BFGS-B",
                         bounds=[tuple(np.log(v)) for v in limits] * q) for z in starts]
        z = torch.as_tensor(min(fits, key=lambda f: f.fun).x, dtype=torch.double)
        sd, lengthscales, noise = unpack(z)
        return FixedHyperparameters(sd * scales, lengthscales, noise * scales)

    @staticmethod
    def _log_marginal(data: Residuals, sd: Tensor, lengthscales: Tensor, noise: Tensor) -> Tensor:
        """The score of BiasGP, up to a constant, at each candidate t.

        The same formula (see orthogonal_bias.py), with Cholesky factors instead of eigenvectors:
        their derivative with respect to the hyperparameters is reliable.
        """
        R = squared_exponential(data.x, data.x, sd, lengthscales)
        L = torch.linalg.cholesky(R + noise[:, None, None] ** 2 * torch.eye(len(data.x)).to(R))
        u = torch.linalg.solve_triangular(L, data.r[..., None], upper=False)
        value = -0.5 * u.square().sum(dim=(-3, -2, -1)) - L.diagonal(
            dim1=-2, dim2=-1).log().sum()
        # the pull: covariance H before the data, V and mean mu after
        size = (data.g.mT @ R @ data.g).sum(dim=-3).diagonal(dim1=-2, dim2=-1).detach()
        g = data.g / torch.where(size > 0, size, 1.0).sqrt()[:, None, None]
        h = R @ g
        w = torch.linalg.solve_triangular(L, h, upper=False)
        H = (g.mT @ h).sum(dim=-3) + 1e-10 * torch.eye(g.shape[-1]).to(R)
        V = H - (w.mT @ w).sum(dim=-3)
        mu = (w.mT @ u).sum(dim=-3)
        half = torch.linalg.cholesky(V)
        pull = torch.linalg.solve_triangular(half, mu, upper=False)
        log_det = [M.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1)
                   for M in (torch.linalg.cholesky(H), half)]
        return value + log_det[0] - log_det[1] - 0.5 * pull.square().sum(dim=(-2, -1))
