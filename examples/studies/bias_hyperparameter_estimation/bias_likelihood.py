"""
How likely are the data, for given bias hyperparameters?
========================================================

The measurements are explained by three things:

    Y  =  f(X, t)  +  bias z(X)  +  noise.

For one candidate t the model's part is known, so what is left to explain is the
residual e = Y - f(X, t). The bias is a GP, and it has three unknown numbers, the
HYPERPARAMETERS psi:

    sd            how large the bias is
    lengthscale   how fast it changes with x
    noise_sd      how large the measurement noise is

The probability of the residual, with the bias averaged out, is

    log p(Y | t, psi) = -1/2 e^T K^{-1} e  -  1/2 log|K|  -  n/2 log(2 pi),
    K = sd^2 C + noise_sd^2 I.

In words, a trade between two terms:
    e^T K^{-1} e   how badly psi explains the residual (a small K explains little)
    log|K|         how much psi would have explained (a large K could explain
                   anything, and is punished for it)
The best psi explains what we saw and not much more.

C is the prior's SHAPE: its covariance when sd = 1. For Kennedy & O'Hagan it is the
usual kernel r. For the orthogonal prior the bias may not look like the gradients g_k:

    C = R - h P h^T,      h_k(x) = <g_k, r(x, .)>,      P = H^{-1}.

So C depends on the lengthscale AND on t (through the gradients), but not on the two
sds. That gives a shortcut. Write C = Q diag(d) Q^T once. Then for EVERY pair of sds

    K = Q diag( sd^2 d + noise_sd^2 ) Q^T,

and the likelihood is a sum of n simple terms. A whole grid of psi costs one
decomposition per lengthscale.

    BiasHyperparameters   the three numbers
    HyperparameterRange   where we look for them
    BiasLikelihood        the data's side: where we measured, and the measure mu
    LikelihoodAtT         log p(Y | t, psi) for one t: at one psi, or on the grid
    MaximumLikelihood     the best psi
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import astuple, dataclass, replace
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.ndimage import maximum_filter
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gradient_study"))

from constraint_regularizer import ConstraintRegularizer, Constraints, HardConstraint  # noqa: E402
from section32_toy import Section32GradientToy  # noqa: E402, F401  (finds unified_formulation)

from two_parameter_core import SquaredExponentialKernel  # noqa: E402  isort: skip


@dataclass(frozen=True)
class BiasHyperparameters:
    """psi. All three are positive, so we always work with their logarithms: from
    0.1 to 0.2 is as big a step as from 1 to 2."""

    sd: float
    lengthscale: float
    noise_sd: float

    def to_log(self) -> np.ndarray:
        return np.log(astuple(self))

    @classmethod
    def from_log(cls, u: np.ndarray) -> BiasHyperparameters:
        return cls(*np.exp(u).tolist())


@dataclass(frozen=True)
class HyperparameterRange:
    """A box in log psi, and a grid on it.

    The defaults suit the toys, where x is in [0, 1] and outputs have size about 1. A
    lengthscale much longer than the range of x cannot be told from an even longer one.

    With many parameters the longest lengthscales must be left out for another reason: H
    becomes so close to singular that ordinary arithmetic runs out of digits. With 8
    parameters the error of C is about 1e-4 at a lengthscale of 0.3, but 0.02 at 0.4. See
    MANY_PARAMETERS below, and the test against 60-digit arithmetic.
    """

    low: BiasHyperparameters = BiasHyperparameters(0.01, 0.02, 0.01)
    high: BiasHyperparameters = BiasHyperparameters(5.0, 2.0, 2.0)
    #: grid points for sd, lengthscale, noise_sd
    size: tuple[int, int, int] = (32, 28, 26)

    @cached_property
    def axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The grid values of sd, lengthscale and noise_sd, evenly spaced in the log."""
        return tuple(np.geomspace(lo, hi, n) for lo, hi, n in
                     zip(astuple(self.low), astuple(self.high), self.size))

    def with_known_noise(self, noise_sd: float) -> HyperparameterRange:
        """The same range, for noise that has been measured: only two unknowns are left."""
        return HyperparameterRange(replace(self.low, noise_sd=noise_sd),
                                   replace(self.high, noise_sd=noise_sd), (*self.size[:2], 1))

    def with_rough_noise(self, noise_sd: float, factor: float = 2.0) -> HyperparameterRange:
        """The same range, for noise that is known only within a factor."""
        return HyperparameterRange(replace(self.low, noise_sd=noise_sd / factor),
                                   replace(self.high, noise_sd=noise_sd * factor),
                                   (*self.size[:2], 9))

    @property
    def free(self) -> np.ndarray:
        """Which of the three are unknown."""
        return self.high.to_log() > self.low.to_log()

    def at_edge(self, psi: BiasHyperparameters, tolerance: float = 1e-3) -> np.ndarray:
        """Which of the three sit on the edge of the range: the data did not decide them."""
        u = psi.to_log()
        return self.free & ((u - self.low.to_log() < tolerance)
                            | (self.high.to_log() - u < tolerance))


#: for up to 8 parameters of the wave toy; coarser, because each value takes longer
MANY_PARAMETERS = HyperparameterRange(high=BiasHyperparameters(5.0, 0.3, 2.0), size=(16, 11, 20))

#: gives the expected error E[Delta^T A Delta] of an estimated gradient, for a matrix A
GradientError = Callable[[np.ndarray], np.ndarray]


class BiasLikelihood:
    """Everything that does not depend on t: where we measured, and the measure mu.

    X      (n,)    inputs of the measurements; they need not belong to x
    x, w   (m,)    points and weights of mu, which defines the orthogonality
    """

    def __init__(self, X: np.ndarray, x: np.ndarray, w: np.ndarray):
        self.X, self.x, self.w = (np.asarray(a, dtype=float) for a in (X, x, w))
        #: r(X, X), r(X, x), r(x, x) for one lengthscale and sd = 1; kept, since every t
        #: needs the same ones
        self.kernels = lru_cache(maxsize=64)(self._kernels)
        #: without orthogonality the shape does not depend on t either
        self.plain_decompositions: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    def _kernels(self, lengthscale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = SquaredExponentialKernel(1.0, lengthscale)
        return r(self.X, self.X), r(self.X, self.x), r(self.x, self.x)

    def at(self, residual: np.ndarray, G: np.ndarray | None = None,
           regularizer: ConstraintRegularizer = HardConstraint(),
           gradient_error: GradientError | None = None) -> LikelihoodAtT:
        """The likelihood of psi for one t.

        residual   Y - f(X, t), shape (n,); or (N, n) for N data sets at once
        G          gradient of the model at t on the points x, shape (m, p), from any
                   source; None means no orthogonality (Kennedy & O'Hagan)
        gradient_error   how wrong G may be, if its source knows: needed for eta, and by
                   some regularizers. With a GradientProvider of gradient_study/ it is
                   lambda A: provider.expected_error(x, A, t)
        """
        return LikelihoodAtT(self, residual, G, regularizer, gradient_error)


class LikelihoodAtT:
    """log p(Y | t, psi) for one t, as a function of psi."""

    def __init__(self, setup: BiasLikelihood, residual: np.ndarray, G: np.ndarray | None,
                 regularizer: ConstraintRegularizer,
                 gradient_error: GradientError | None = None):
        self.setup, self.residual, self.G = setup, np.asarray(residual, dtype=float), G
        self.regularizer, self.gradient_error = regularizer, gradient_error
        self._decompositions = setup.plain_decompositions if G is None else {}

    def with_residual(self, residual: np.ndarray) -> LikelihoodAtT:
        """The same t and gradient, other data. Keeps the decompositions."""
        other = LikelihoodAtT(self.setup, residual, self.G, self.regularizer,
                              self.gradient_error)
        other._decompositions = self._decompositions
        return other

    def data_set(self, k: int) -> LikelihoodAtT:
        """Only the k-th of several data sets."""
        return self.with_residual(np.atleast_2d(self.residual)[k])

    def shape(self, lengthscale: float) -> np.ndarray:
        """C, shape (n, n): the covariance of the bias at X when sd = 1."""
        R, R_Xx, _ = self.setup.kernels(lengthscale)
        if self.G is None:
            return R
        h = R_Xx @ (self.setup.w[:, None] * self.G)
        c = self.constraints(lengthscale, self.regularizer.needs_error)
        C = R - h @ self.regularizer.weight(c) @ h.T
        return 0.5 * (C + C.T)

    def constraints(self, lengthscale: float, with_error: bool = True) -> Constraints:
        """The orthogonality constraints at this lengthscale, for sd = 1."""
        R_xx, w = self.setup.kernels(lengthscale)[2], self.setup.w[:, None]
        A = w * self.G
        error = None
        if with_error:
            if self.gradient_error is None:
                raise ValueError("this needs to know how wrong the gradient may be: "
                                 "pass gradient_error")
            error = self.gradient_error(w * R_xx * w.T)
        return Constraints(self.G.T @ A, A.T @ R_xx @ A, error)

    def _decompose(self, lengthscale: float) -> tuple[np.ndarray, np.ndarray]:
        """d and Q, with C = Q diag(d) Q^T."""
        if lengthscale not in self._decompositions:
            d, Q = np.linalg.eigh(self.shape(lengthscale))
            self._decompositions[lengthscale] = np.maximum(d, 0.0), Q       # rounding
        return self._decompositions[lengthscale]

    def __call__(self, psi: BiasHyperparameters) -> float | np.ndarray:
        """log p(Y | t, psi), straight from the formula. One value for each data set."""
        n = self.residual.shape[-1]
        K = psi.sd**2 * self.shape(psi.lengthscale) + psi.noise_sd**2 * np.eye(n)
        L = np.linalg.cholesky(K)
        z = solve_triangular(L, self.residual.T, lower=True)            # e^T K^-1 e = |z|^2
        value = (-0.5 * np.sum(z**2, axis=0) - np.sum(np.log(np.diag(L)))
                 - 0.5 * n * np.log(2 * np.pi))
        return float(value) if self.residual.ndim == 1 else value

    def on_grid(self, grid: HyperparameterRange) -> np.ndarray:
        """log p(Y | t, psi) at every point of the grid: [(data set,) sd, lengthscale,
        noise_sd]."""
        sds, lengthscales, noises = grid.axes
        out = np.empty((*self.residual.shape[:-1], *grid.size))
        for j, lengthscale in enumerate(lengthscales):
            d, Q = self._decompose(float(lengthscale))
            q = sds[:, None, None] ** 2 * d + noises[:, None] ** 2          # eigenvalues of K
            u2 = (self.residual @ Q) ** 2
            out[..., j, :] = (-0.5 * np.tensordot(u2, 1 / q, axes=(-1, -1))
                              - 0.5 * np.sum(np.log(2 * np.pi * q), axis=-1))
        return out

    def highest(self, grid: HyperparameterRange, fine: int = 9) -> float | np.ndarray:
        """The largest log p(Y | t, psi) on the grid, one value for each data set.

        The best grid point can be half a step away from the top, so a finer grid of the
        two sds is laid around it. The decomposition for its lengthscale is already there,
        so this is cheap. These are true values of the likelihood, at allowed psi: the
        result can be a little too low, never too high.
        """
        sds, lengthscales, noises = grid.axes
        residual = np.atleast_2d(self.residual)
        surface = self.on_grid(grid).reshape(len(residual), -1)
        i, j, k = np.unravel_index(np.argmax(surface, axis=1), grid.size)

        def around(values: np.ndarray, at: np.ndarray) -> np.ndarray:
            half = 0.5 * np.log(values[1] / values[0]) if len(values) > 1 else 0.0
            near = values[at][:, None] * np.exp(np.linspace(-half, half, fine))
            return np.clip(near, values[0], values[-1])

        out = np.empty(len(residual))
        for m in np.unique(j):
            rows = j == m
            d, Q = self._decompose(float(lengthscales[m]))
            q = (around(sds, i[rows])[:, :, None, None] ** 2 * d
                 + around(noises, k[rows])[:, None, :, None] ** 2)
            u2 = (residual[rows] @ Q)[:, None, None, :] ** 2
            out[rows] = np.max(-0.5 * np.sum(u2 / q + np.log(2 * np.pi * q), axis=-1), axis=(1, 2))
        return float(out[0]) if self.residual.ndim == 1 else out


@dataclass(frozen=True)
class FittedHyperparameters:
    """The best psi, its log-likelihood, and which of the three hit the range."""

    psi: BiasHyperparameters
    log_likelihood: float
    at_edge: np.ndarray


class MaximumLikelihood:
    """psi_hat = argmax log p(Y | t, psi): the best grid points, then a local search.

    The grid is not a luxury. With little data the likelihood can have several hills ("all
    noise" and "all bias"), and a search from one starting point may climb the wrong one.
    So we climb the highest few, and keep the best.
    """

    def __init__(self, search: HyperparameterRange = HyperparameterRange(), hills: int = 3):
        self.search, self.hills = search, hills

    def _starts(self, surface: np.ndarray) -> np.ndarray:
        """The highest local maxima of the grid, as log psi, one per row."""
        is_top = surface == maximum_filter(surface, size=3, mode="nearest")
        tops = np.argwhere(is_top)
        order = np.argsort(-surface[is_top])[:self.hills]
        return np.log([[axis[n] for axis, n in zip(self.search.axes, at)] for at in tops[order]])

    def fit(self, likelihood: LikelihoodAtT) -> FittedHyperparameters:
        surface = likelihood.on_grid(self.search)
        starts = self._starts(surface)
        low, high = self.search.low.to_log(), self.search.high.to_log()
        answers = [minimize(lambda u: -likelihood(BiasHyperparameters.from_log(u)), start,
                            method="L-BFGS-B", bounds=list(zip(low, high))) for start in starts]
        best = min(answers, key=lambda answer: answer.fun)
        u, value = (best.x, -best.fun) if -best.fun >= surface.max() else (
            starts[0], float(surface.max()))
        psi = BiasHyperparameters.from_log(u)
        return FittedHyperparameters(psi, float(value), self.search.at_edge(psi))
