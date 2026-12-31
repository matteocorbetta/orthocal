"""Hyperparameters that come from the data: the search space, and the best single set."""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import minimize
from torch import Tensor

from orthocal.bias.hyperparameters import (
    ArrayLike,
    FixedHyperparameters,
    Hyperparameters,
    check_shape,
    positive,
)
from orthocal.bias.residuals import Residuals


class FromData(Hyperparameters):
    """Hyperparameters that nobody gives. They are searched within these limits.

    Sizes are fractions of the scale of the output, and lengthscales are fractions of the range
    of the input. Everything is on a log scale.

    noise_sd   the measurement error, one per output, if you know it. Worth giving, above all
               with few measurements.
    """

    BIAS_SD, NOISE_SD, LENGTHSCALE = (0.03, 3.0), (0.01, 1.0), (0.05, 3.0)

    def __init__(self, noise_sd: ArrayLike | None = None):
        self.noise_sd = None if noise_sd is None else positive("noise_sd", noise_sd)

    def check(self, q: int, d: int) -> None:
        if self.noise_sd is not None:
            check_shape("noise_sd", self.noise_sd, (q,))

    def limits(self, d: int) -> Tensor:
        """Lowest and highest log value of the unknowns of one output, (2, unknowns)."""
        rows = [self.BIAS_SD] + [self.LENGTHSCALE] * d
        if self.noise_sd is None:
            rows.append(self.NOISE_SD)
        return torch.tensor(rows, dtype=torch.double).log().T

    def unpack(self, z: Tensor, data: Residuals, outputs: slice = slice(None)
               ) -> tuple[Tensor, Tensor, Tensor]:
        """Log values (..., q, unknowns) -> bias sd, lengthscales, noise sd, in scaled units."""
        v, d = z.exp(), data.x.shape[1]
        width = data.x.max(dim=0).values - data.x.min(dim=0).values
        noise = (v[..., 1 + d] if self.noise_sd is None
                 else (self.noise_sd / data.scales)[outputs].expand(v.shape[:-1]))
        return v[..., 0], v[..., 1:1 + d] * torch.where(width > 0, width, 1.0), noise

    def fixed(self, z: Tensor, data: Residuals) -> FixedHyperparameters:
        """Log values (q, unknowns) -> hyperparameters in the units of the user."""
        sd, lengthscales, noise = self.unpack(z, data)
        return FixedHyperparameters(sd * data.scales, lengthscales, noise * data.scales)


class FittedHyperparameters(FromData):
    """One best set of values: those under which the measurements are most plausible.

    The bias is what the solver leaves unexplained, so it depends on t. We look at a few
    candidates, the best runs, and maximise log p(y | t, hyperparameters) over both.

    With few measurements and unknown noise, the best set may take the noise for bias. We are
    then too sure of t: see AveragedHyperparameters.
    """

    #: The fit starts from every pair of these. It is then completed from the best few.
    START_NOISE, START_LENGTHSCALE, COMPLETED = (0.03, 0.2), (0.1, 0.3, 1.0), 2

    def fit(self, residuals: Residuals) -> FixedHyperparameters:
        """All outputs together: the condition ties them."""
        (_, q, _), d = residuals.r.shape, residuals.x.shape[1]

        def loss(z: np.ndarray) -> tuple[float, np.ndarray]:
            with torch.enable_grad():
                z = torch.as_tensor(z, dtype=torch.double).requires_grad_()
                psi = self.unpack(z.reshape(q, -1), residuals)
                value = -residuals.evidence(*psi).total().max()
                value.backward()
            return value.item(), z.grad.numpy()

        rms = residuals.r.square().mean(dim=-1).sqrt().amin(dim=0).clamp(*self.BIAS_SD)
        noises = self.START_NOISE if self.noise_sd is None else (None,)
        starts = [np.log([[size] + [length] * d + ([noise] if noise else [])
                          for size in rms.tolist()]).ravel()
                  for length in self.START_LENGTHSCALE for noise in noises]
        starts = sorted(starts, key=lambda z: loss(z)[0])[:self.COMPLETED]
        bounds = self.limits(d).T.repeat(q, 1).numpy()
        fits = [minimize(loss, z, jac=True, method="L-BFGS-B", bounds=bounds) for z in starts]
        best = min(fits, key=lambda f: f.fun).x
        return self.fixed(torch.as_tensor(best, dtype=torch.double).reshape(q, -1), residuals)
