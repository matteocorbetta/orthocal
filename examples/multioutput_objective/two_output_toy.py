"""
A toy with two outputs that prefer different parameters
=======================================================

A heated pipe, very much simplified. x in [0, 1] is the operating point (the flow rate),
and t is one parameter that acts on both outputs, say the roughness of the wall:

    outlet temperature   f_1(x, t) = 300 + 80 (1 - exp(-t (1.5 - x)))     [K]
                         a faster flow has less time to heat up
    pressure drop        f_2(x, t) = 2 t x^2                              [bar]

One run, or one measurement, at x gives both outputs.

The true bias is DRAWN from the summed prior at theta = 1 (multi_output_core.py). So we
know the right answer, and can draw as many data sets as we like. Each output alone
would still prefer some other t: only the sum is balanced at theta.

By default both outputs have the same size and lengthscale of the bias, in scaled units.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from multi_output_core import (
    ConstraintRule,
    MultiOutputLikelihood,
    MultiOutputModel,
    OutputScales,
    ScaledLoss,
    StackedBiasPrior,
    SummedConstraint,
)

from section32_core import DiscreteMeasure, Kernel  # isort: skip
from two_parameter_core import SquaredExponentialKernel, uniform_measure  # isort: skip


class HeatedPipe(MultiOutputModel):
    """Two outputs, one parameter."""

    names = ("temperature", "pressure drop")
    units = ("K", "bar")

    def f(self, x, t):
        return np.column_stack([300 + 80 * (1 - np.exp(-t[0] * (1.5 - x))), 2 * t[0] * x**2])

    def gradient(self, x, t):
        dT = 80 * (1.5 - x) * np.exp(-t[0] * (1.5 - x))
        return np.column_stack([dT, 2 * x**2])[:, :, None]


class Waves(MultiOutputModel):
    """q outputs, p parameters: f_j(x, t) = sum_k t_k wave_jk(x). No physics, only used to
    see what happens when q grows."""

    def __init__(self, q: int, p: int = 1, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.names, self.units = tuple(f"output {j + 1}" for j in range(q)), ("-",) * q
        self._frequency = rng.uniform(1, 3, (q, p))
        self._phase = rng.uniform(0, 2 * np.pi, (q, p))

    def gradient(self, x, t):
        return np.sin(np.pi * self._frequency * x[:, None, None] + self._phase)

    def f(self, x, t):
        return self.gradient(x, t) @ t


class TwoOutputToy:
    """Model, truth and data sets. Bias and noise sizes are fractions of s_j.

    bias    (sd, lengthscale) of the true bias, one pair for each output
    model   another model, if we want more outputs than two
    rule    the conditions that the true bias satisfies at theta
    """

    BIAS_SD, LENGTHSCALE = 0.25, 0.2

    def __init__(self, n_data: int = 17, theta: tuple[float, ...] = (1.0,),
                 bias: tuple[tuple[float, float], ...] = ((BIAS_SD, LENGTHSCALE),) * 2,
                 model: MultiOutputModel | None = None,
                 rule: ConstraintRule = SummedConstraint()):
        self.model, self.rule = model or HeatedPipe(), rule
        self.theta = np.array(theta)
        self.kernels = [self._kernel(sd, v) for sd, v in bias]
        self.measure, self.measured = self._points(n_data)
        self.x = self.measure.xi
        self.X = self.x[self.measured]
        # From the model at theta, so that all data sets share the same scales. With real
        # data: OutputScales.typical_size(Y).
        self.scales = OutputScales.typical_size(self.model.f(self.x, self.theta))

    def _kernel(self, sd: float, lengthscale: float) -> Kernel:
        """The kernel of the bias of one output."""
        return SquaredExponentialKernel(sd**2, lengthscale)

    def _points(self, n_data: int) -> tuple[DiscreteMeasure, np.ndarray]:
        """The points that define theta, and which of them are measured."""
        measure = uniform_measure(0.0, 1.0, 81)
        return measure, np.linspace(0, len(measure.xi) - 1, n_data).round().astype(int)

    def prior(self, rule: ConstraintRule) -> StackedBiasPrior:
        """The prior the truth is drawn from (summed), or the same with another rule."""
        return StackedBiasPrior(self.kernels, rule, self.measure)

    def scaled_gradient(self, t: np.ndarray) -> np.ndarray:
        return self.scales.scaled(self.model.gradient(self.x, t))

    def draw_bias(self, rule: ConstraintRule, seeds: range) -> np.ndarray:
        """Scaled bias curves at theta, one per seed, shape (N, m, q)."""
        C = self.prior(rule).covariance(self.x, self.scaled_gradient(self.theta))
        lam, V = np.linalg.eigh(C)
        root = V * np.sqrt(np.maximum(lam, 0))
        z = [root @ np.random.default_rng([seed, 0]).standard_normal(len(lam)) for seed in seeds]
        return np.array(z).reshape(len(seeds), self.model.q, -1).transpose(0, 2, 1)

    def truths(self, seeds: range) -> np.ndarray:
        """True curves y, in their own units, shape (N, m, q)."""
        return (self.model.f(self.x, self.theta)
                + self.scales.s * self.draw_bias(self.rule, seeds))

    def measure_noisily(self, truths: np.ndarray, noise: tuple[float, ...], seeds: range
                        ) -> np.ndarray:
        """Y, shape (N, n, q). noise: the sd for each output, as a fraction of s_j."""
        e = np.array([np.random.default_rng([seed, 1]).standard_normal((len(self.X), self.model.q))
                      for seed in seeds])
        return truths[:, self.measured] + self.scales.s * np.array(noise) * e

    def loss(self, truth: np.ndarray) -> ScaledLoss:
        return ScaledLoss(self.model, truth, self.scales, self.measure)

    def scaled_residual(self, Y: np.ndarray, t: np.ndarray) -> np.ndarray:
        """(Y - f(X, t)) / s for N data sets, shape (N, n, q)."""
        return (Y - self.model.f(self.X, t)) / self.scales.s

    def likelihood(self, rule: ConstraintRule, noise: tuple[float, ...],
                   gradient: Callable[[np.ndarray], np.ndarray] | None = None
                   ) -> MultiOutputLikelihood:
        return MultiOutputLikelihood(self.model, self.X, self.scales, self.prior(rule),
                                     self.scales.s * np.array(noise), gradient)
