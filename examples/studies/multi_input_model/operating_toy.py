"""
A toy with two inputs
=====================

The heated pipe of multioutput_objective/, now with two operating conditions:

    x_1  flow rate           a faster flow has less time to heat up
    x_2  wall temperature    a hotter wall heats more

    outlet temperature  f(x, t) = 300 + (40 + 60 x_2) ( 1 - exp(-t (1.5 - x_1)) )   [K]

and one parameter t, the heat transfer coefficient. All inputs are scaled to [0, 1].

The plant is measured at a set of operating points. Two sets, both with the same number:

    spread       evenly over the region, as in a planned experiment
    clustered    most of them near one condition, where the plant usually runs, and a few
                 elsewhere, as in data from normal operation

The true bias is DRAWN from the prior that satisfies the condition over the REGION at
theta = 1. So the best parameter for the region is exactly 1. The best parameter for the
measured points is another number, different for each truth; we compute it.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from multi_input_core import KernelPerInput, OperatingRegion, equal_weights

from multi_output_core import (  # isort: skip
    ConstraintRule, MultiOutputLikelihood, MultiOutputModel, OutputScales, StackedBiasPrior,
    SummedConstraint)
from section32_core import DiscreteMeasure  # isort: skip


class HeatedPipe2(MultiOutputModel):
    """Two inputs, one parameter, one output."""

    names, units = ("temperature",), ("K",)

    @staticmethod
    def _parts(x: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        time = 1.5 - x[:, 0]
        return 40 + 60 * x[:, 1], time, np.exp(-t[0] * time)

    def f(self, x, t):
        wall, _, decay = self._parts(x, t)
        return (300 + wall * (1 - decay))[:, None]

    def gradient(self, x, t):
        wall, time, decay = self._parts(x, t)
        return (wall * time * decay)[:, None, None]


def spread_points(n: int, seed: int = 1) -> np.ndarray:
    return OperatingRegion(2).spread(n, seed)


def clustered_points(n: int, seed: int = 1) -> np.ndarray:
    """Three out of four near (slow flow, hot wall), the others anywhere."""
    rng, near = np.random.default_rng(seed), 3 * n // 4
    cluster = np.clip([0.25, 0.75] + 0.09 * rng.standard_normal((near, 2)), 0, 1)
    return np.vstack([cluster, OperatingRegion(2).spread(n - near, seed)])


DESIGNS: dict[str, Callable[[int], np.ndarray]] = {
    "spread": spread_points, "clustered": clustered_points}


class OperatingToy:
    """Truths, data and likelihoods for one set of operating points."""

    THETA = np.array([1.0])
    BIAS_SD, LENGTHSCALES, NOISE_SD = 0.3, (0.25, 0.6), 0.1     # sd in scaled units

    def __init__(self, X: np.ndarray, nodes: int = 256):
        self.model, self.X = HeatedPipe2(), X
        self.region = equal_weights(OperatingRegion(2).spread(nodes))
        self.points = equal_weights(X)
        self.scales = OutputScales.typical_size(self.model.f(self.region.xi, self.THETA))
        self.kernel = KernelPerInput(self.BIAS_SD, self.LENGTHSCALES)

    def between_nodes(self, x: np.ndarray) -> np.ndarray:
        """Matrix that turns the bias at the nodes into the bias at x: the GP's own smooth
        curve through those values. Shape (len(x), number of nodes)."""
        xi = self.region.xi
        R = self.kernel(xi, xi) + 1e-10 * np.eye(len(xi))
        return np.linalg.solve(R, self.kernel(xi, x)).T

    def bias(self, seeds: range, x: np.ndarray) -> np.ndarray:
        """The true bias of each seed at any points x, scaled, shape (N, len(x)).

        Drawn at the nodes of the region, where the condition is imposed, and continued
        smoothly in between. So it does not depend on where we measure.
        """
        xi = self.region.xi
        prior = StackedBiasPrior([self.kernel], SummedConstraint(), self.region)
        G = self.scales.scaled(self.model.gradient(xi, self.THETA))
        return self._draw(prior.covariance(xi, G), seeds, x)

    def _draw(self, covariance: np.ndarray, seeds: range, x: np.ndarray) -> np.ndarray:
        """Random curves with this covariance at the nodes, continued to the points x."""
        values, vectors = np.linalg.eigh(covariance)
        root = vectors * np.sqrt(np.clip(values, 0, None))
        e = np.array([np.random.default_rng([s, 0]).standard_normal(len(root)) for s in seeds])
        return e @ root.T @ self.between_nodes(x).T

    def truths(self, seeds: range, x: np.ndarray | None = None) -> np.ndarray:
        """The real plant at the points x (default: the measured ones), in K, (N, len(x))."""
        x = self.X if x is None else x
        return self.model.f(x, self.THETA)[:, 0] + self.scales.s * self.bias(seeds, x)

    def measure(self, at_X: np.ndarray, seeds: range) -> np.ndarray:
        """Noisy data, shape (N, n, 1)."""
        e = np.array([np.random.default_rng([s, 1]).standard_normal(len(self.X)) for s in seeds])
        return (at_X + self.scales.s * self.NOISE_SD * e)[:, :, None]

    def best_for_points(self, at_X: np.ndarray, T: np.ndarray) -> np.ndarray:
        """theta when only the measured points count: the minimum of the (noise-free) loss
        over the grid T, refined with a parabola."""
        f = np.array([self.model.f(self.X, np.array([t]))[:, 0] for t in T])
        L = np.mean((at_X[:, None, :] - f[None]) ** 2, axis=2)
        k = np.clip(np.argmin(L, axis=1), 1, len(T) - 2)
        a, b, c = (L[np.arange(len(L)), k + i] for i in (-1, 0, 1))
        return T[k] + 0.5 * (T[1] - T[0]) * (a - c) / (a - 2 * b + c)

    def likelihood(self, rule: ConstraintRule, mu: DiscreteMeasure,
                   lengthscale_factor: float = 1.0) -> MultiOutputLikelihood:
        """lengthscale_factor: what we believe, relative to the true lengthscales."""
        kernel = KernelPerInput(self.BIAS_SD, lengthscale_factor * np.array(self.LENGTHSCALES))
        return MultiOutputLikelihood(self.model, self.X, self.scales,
                                     StackedBiasPrior([kernel], rule, mu),
                                     self.NOISE_SD * self.scales.s)


class OwnPointsToy(OperatingToy):
    """The same plant, but theta = 1 is the best parameter for the MEASURED points.

    The condition is imposed there, on a bias that is free everywhere else:

        z(x) = z0(x) - Cov(z0(x), a) a / Var(a),      a = average of (gradient x z0) at X,

    with z0 a bias drawn without any condition. The correction makes a = 0, and what is left
    is a draw from the prior given a = 0, at the unseen x as well.

    lengthscales   the true ones, one per input
    """

    def __init__(self, X: np.ndarray, lengthscales: tuple[float, float]):
        self.LENGTHSCALES = lengthscales
        super().__init__(X)

    def bias(self, seeds, x):
        A = self.points.w[:, None] * self.scaled_gradient(self.THETA)
        free = self._draw(self.kernel(self.region.xi, self.region.xi), seeds,
                          np.vstack([self.X, x]))
        at_X, at_x = free[:, :len(self.X)], free[:, len(self.X):]
        H = A.T @ self.kernel(self.X, self.X) @ A
        return at_x - at_X @ A @ np.linalg.solve(H, A.T @ self.kernel(self.X, x))

    def scaled_gradient(self, t: np.ndarray) -> np.ndarray:
        """At the measured points, shape (n, p)."""
        return self.scales.scaled(self.model.gradient(self.X, t))[:, 0]

    def residual(self, Y: np.ndarray, t: np.ndarray) -> np.ndarray:
        """(Y - f(X, t)) / s, shape (N, n)."""
        return ((Y - self.model.f(self.X, t)) / self.scales.s)[:, :, 0]
