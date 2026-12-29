"""
A toy where the bias hyperparameters are known
==============================================

To judge an estimate we need the right answer. In gradient_study/ the bias was one
fixed curve (a trend plus a bump), which has no "true lengthscale". Here the bias is
DRAWN from the orthogonal prior, with hyperparameters that we choose:

    draw z from the GP  ->  remove what looks like the gradients at theta.

The second step is the usual conditioning formula, applied to a draw:

    z  <-  z - h H^{-1} <g, z>.

What comes out is a draw from the orthogonal prior, so theta, the lengthscale, the sd
and the noise are all known, and we can draw as many data sets as we like.

The model is the wave toy of gradient_study/ with 2 parameters and an exact gradient,
to look at one difficulty at a time.
"""

from __future__ import annotations

import numpy as np

from bias_likelihood import BiasHyperparameters, BiasLikelihood, LikelihoodAtT

from multi_parameter_toy import GradientCorrelation, MultiParameterToy  # isort: skip
from two_parameter_core import SquaredExponentialKernel  # isort: skip


class BiasToy:
    """Model, measurement points, and data sets with a known bias."""

    def __init__(self, n_data: int = 33, p: int = 2, best: float = 0.3):
        self.toy = MultiParameterToy(GradientCorrelation.independent(p))
        self.x, self.w = self.toy.x, self.toy.measure.w
        self.theta = np.full(p, best)
        self._measured = np.linspace(0, len(self.x) - 1, n_data).round().astype(int)
        self.X = self.x[self._measured]
        self.setup = BiasLikelihood(self.X, self.x, self.w)

    def model(self, t: np.ndarray) -> np.ndarray:
        """f(X, t)."""
        return self.toy.clean.f(self.X, t)

    def gradient(self, t: np.ndarray) -> np.ndarray:
        """The exact gradient at t, on the points of mu."""
        return self.toy.exact.gradient(self.x, t)

    def draw_bias(self, psi: BiasHyperparameters, rng: np.random.Generator) -> np.ndarray:
        """A bias from the orthogonal prior at theta, on the points of mu."""
        R = SquaredExponentialKernel(psi.sd**2, psi.lengthscale)(self.x, self.x)
        lam, V = np.linalg.eigh(R)
        z = V @ (np.sqrt(np.maximum(lam, 0)) * rng.standard_normal(len(lam)))
        A = self.w[:, None] * self.gradient(self.theta)
        return z - R @ A @ np.linalg.solve(A.T @ R @ A, A.T @ z)

    def draw(self, psi: BiasHyperparameters, seed: int) -> np.ndarray:
        """One data set Y: model at theta, plus bias, plus noise."""
        rng = np.random.default_rng(seed)
        z = self.draw_bias(psi, rng)[self._measured]
        return self.model(self.theta) + z + psi.noise_sd * rng.standard_normal(len(z))

    def likelihood(self, Y: np.ndarray, t: np.ndarray, orthogonal: bool) -> LikelihoodAtT:
        """The likelihood of the hyperparameters at t, for either prior."""
        return self.setup.at(Y - self.model(t), self.gradient(t) if orthogonal else None)
