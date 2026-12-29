"""
Calibration with q outputs: the math objects
============================================

One model run at t now returns q curves over the operating points x, one per output, in
different units:

    f(x, t) = ( f_1(x, t), ..., f_q(x, t) ),        for example  (kelvin, bar).

1. One loss, so one theta
-------------------------
There is ONE parameter vector for all the outputs, so we need ONE loss. Kelvin and bar
cannot be added, so each output is first divided by its typical size s_j:

    L(t) = sum_j  integral of ( (y_j(x) - f_j(x, t)) / s_j )^2  dmu(x).

theta is the t that minimises this SUM. It is a compromise: output 1 alone might prefer
a larger t, output 2 a smaller one. The scales s_j are part of the definition of theta:
other scales, other theta.

2. What orthogonality becomes
-----------------------------
At the minimum the slope of L is zero. From here on everything is divided by s_j. For
each parameter k, with g_jk = d f_j / d t_k:

    <g_1k, z_1> + <g_2k, z_2> + ... + <g_qk, z_q> = 0.               (summed)

That is p conditions, one per parameter, however many outputs there are. Each output
may pull on t, as long as the pulls CANCEL. This is weaker than asking

    <g_jk, z_j> = 0   for each output j separately,                  (separate)

which is q times as many conditions, and says that no output pulls at all: every output
would choose the same t if it were alone.

3. Nothing new for the GP: an output is one more input
------------------------------------------------------
Put the q curves one after the other in one long vector, the STACKED vector. The bias is
then one function of (x, j), "operating point and output number", and

    summed inner product  =  the ordinary inner product of stacked vectors.

So Plumlee's formula holds as it is. With R the prior covariance of the stacked bias and
the columns of A the coefficients of the conditions (condition c reads A[:, c] . z = 0):

    C = R - h H^{-1} h^T,       h = R A,       H = A^T R A.

Here the outputs are independent BEFORE conditioning, so R has one block per output and
zeros elsewhere. After the summed condition C is no longer like that: if output 1 pulls
up, output 2 has to pull down. The outputs have become correlated through the parameter
they share.

    MultiOutputModel    the q curves and their gradients
    OutputScales        the typical sizes s_j
    ScaledLoss          L(t), in total and for each output
    ConstraintRule      which conditions: NoConstraint (K&O'H), SeparateConstraints,
                        SummedConstraint
    StackedBiasPrior    C, for any rule
    MultiOutputLikelihood    J(t) = log p(Y | t)

Arrays: curves have shape (n, q), gradients (n, q, p), as in most BO packages. Stacked
vectors have shape (n q,): all x for output 1, then all x for output 2, ...
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag, solve_triangular

# The examples are scripts, not a package: make the sibling folder importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "unified_formulation"))

from section32_core import DiscreteMeasure, Kernel  # noqa: E402


def stack(curves: np.ndarray) -> np.ndarray:
    """(n, q) -> (n q,): one output after the other. Further axes are kept."""
    return np.concatenate(list(np.moveaxis(curves, 1, 0)))


# =============================================================================
# 1. The model, the scales, the loss
# =============================================================================
class MultiOutputModel(ABC):
    """A simulator with q outputs and p parameters."""

    #: name and unit of each output
    names: tuple[str, ...]
    units: tuple[str, ...]

    @property
    def q(self) -> int:
        return len(self.names)

    @abstractmethod
    def f(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """The q curves at t, shape (n, q)."""

    @abstractmethod
    def gradient(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """d f_j(x_i, t) / d t_k, shape (n, q, p)."""


@dataclass(frozen=True)
class OutputScales:
    """s_j: the typical size of each output. Dividing by it removes the units."""

    s: np.ndarray

    @classmethod
    def typical_size(cls, curves: np.ndarray) -> OutputScales:
        """How much each output VARIES over the operating points (its sd over x).

        Not the average value: 300 K is 27 C, and theta must not depend on which of the
        two we write down. Not suitable for an output that hardly changes with x.
        """
        return cls(np.std(curves, axis=0))

    def scaled(self, curves: np.ndarray) -> np.ndarray:
        """Divide curves (n, q) or gradients (n, q, p) by s."""
        return curves / self.s.reshape((1, -1) + (1,) * (curves.ndim - 2))


class ScaledLoss:
    """L(t) = sum_j weight_j * integral of ((y_j - f_j(., t)) / s_j)^2 dmu.

    The weights are 1 unless we want to see what happens when one output counts more.
    """

    def __init__(self, model: MultiOutputModel, truth: np.ndarray, scales: OutputScales,
                 measure: DiscreteMeasure):
        self.model, self.truth, self.scales, self.measure = model, truth, scales, measure

    def per_output(self, t: np.ndarray) -> np.ndarray:
        """The q terms of the sum, shape (q,)."""
        z = self.scales.scaled(self.truth - self.model.f(self.measure.xi, t))
        return self.measure.w @ z**2

    def __call__(self, t: np.ndarray, weights: np.ndarray | float = 1.0) -> float:
        return float(np.sum(weights * self.per_output(t)))


# =============================================================================
# 2. Which orthogonality conditions?
# =============================================================================
def log_density_at_zero(mean: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """log N(0; mean, covariance) without the constant, for many small Gaussians at once:
    mean (..., p), covariance (..., p, p).

    One coordinate at a time: p(a_1, a_2, ...) = p(a_1) p(a_2 | a_1) ... Each factor is a
    one-dimensional Gaussian, with mean m[k] and variance C[k][k] once the earlier
    coordinates are known to be 0. (This is a Cholesky factorisation, written so that numpy
    handles thousands of small matrices together.)
    """
    p = mean.shape[-1]
    m = [mean[..., k] for k in range(p)]
    C = [[covariance[..., i, j] for j in range(p)] for i in range(p)]
    total = 0.0
    for k in range(p):
        total = total + np.log(C[k][k]) + m[k] ** 2 / C[k][k]
        for i in range(k + 1, p):                       # what a_k = 0 says about the others
            slope = C[i][k] / C[k][k]
            m[i] = m[i] - slope * m[k]
            for j in range(k + 1, i + 1):
                C[i][j] = C[i][j] - slope * C[j][k]
    return -0.5 * total


@dataclass(frozen=True)
class Pulls:
    """The pull of one output on the parameters, a_j = <g_j, z_j>: a Gaussian p-vector.

    Used by output_hyperparameters.py. The leading axes are data sets, hyperparameters.
    """

    mean: np.ndarray            # given the data of this output, (..., p)
    covariance: np.ndarray      # given the data of this output, (..., p, p)
    prior: np.ndarray           # covariance before seeing any data, (..., p, p)

    def at(self, rows: np.ndarray, pick: np.ndarray) -> Pulls:
        """The hyperparameters number `pick` of each data set."""
        return Pulls(self.mean[rows, pick], self.covariance[pick], self.prior[pick])

    def along(self, V: np.ndarray) -> Pulls:
        """The pull along a few directions of t only, the columns of V."""
        return Pulls(self.mean @ V, V.T @ self.covariance @ V, V.T @ self.prior @ V)

    def log_plausibility_gain(self) -> np.ndarray:
        """log [ p(a = 0 | data) / p(a = 0) ]."""
        nothing = np.zeros(self.prior.shape[:-1])
        return (log_density_at_zero(self.mean, self.covariance)
                - log_density_at_zero(nothing, self.prior))


class ConstraintRule(ABC):
    """Turns the scaled gradient into the conditions imposed on the stacked bias."""

    name: str
    #: do the conditions tie the outputs to one another?
    couples_outputs: bool = False

    @abstractmethod
    def coefficients(self, G: np.ndarray, w: np.ndarray) -> np.ndarray:
        """A, shape (m q, number of conditions): condition c is  A[:, c] . z = 0.

        G   scaled gradient on the points of mu, shape (m, q, p)
        w   weights of mu, shape (m,)
        """

    @abstractmethod
    def log_correction(self, pulls: Sequence[Pulls]) -> np.ndarray | float:
        """log p(Y | conditions) - log p(Y) without them, from the pull of each output.
        The same information as coefficients(), see output_hyperparameters.py."""

    def relevant(self, pulls: Pulls) -> Pulls:
        """The part of a pull that the conditions look at."""
        return pulls


class NoConstraint(ConstraintRule):
    """Kennedy & O'Hagan: the bias of each output can be anything."""

    name = "K&O'H"

    def coefficients(self, G, w):
        m, q, _ = G.shape
        return np.empty((m * q, 0))

    def log_correction(self, pulls):
        return 0.0


class SummedConstraint(ConstraintRule):
    """The slope of the total loss is zero: p conditions. The pulls must cancel.

    directions   impose them only along these directions of t, the columns of a matrix
                 (p, number of directions). None: along every parameter. Used to leave out
                 directions along which no output moves (step 3).
    """

    name = "summed"
    couples_outputs = True

    def __init__(self, directions: np.ndarray | None = None):
        self.directions = directions

    def coefficients(self, G, w):
        A = stack(w[:, None, None] * G)
        return A if self.directions is None else A @ self.directions

    def log_correction(self, pulls):
        """Independent Gaussians: the means add up, and so do the covariances."""
        pulls = [self.relevant(a) for a in pulls]
        return Pulls(sum(a.mean for a in pulls), sum(a.covariance for a in pulls),
                     sum(a.prior for a in pulls)).log_plausibility_gain()

    def relevant(self, pulls):
        return pulls if self.directions is None else pulls.along(self.directions)


class SeparateConstraints(ConstraintRule):
    """The slope of every single loss is zero: q p conditions. No output pulls."""

    name = "separate"

    def coefficients(self, G, w):
        return block_diag(*[w[:, None] * G[:, j] for j in range(G.shape[1])])

    def log_correction(self, pulls):
        return sum(a.log_plausibility_gain() for a in pulls)


# =============================================================================
# 3. The prior on the stacked bias, and the likelihood
# =============================================================================
class StackedBiasPrior:
    """C, the covariance of the q bias curves (scaled), for any rule.

    kernels   one per output: the outputs are independent before conditioning
    """

    def __init__(self, kernels: Sequence[Kernel], rule: ConstraintRule,
                 measure: DiscreteMeasure):
        self.kernels, self.rule, self.measure = kernels, rule, measure
        self._saved: dict[tuple[bytes, bytes], np.ndarray] = {}

    def base(self, x: np.ndarray, x_prime: np.ndarray) -> np.ndarray:
        """R: one block per output, zeros between the outputs."""
        key = np.asarray(x).tobytes(), np.asarray(x_prime).tobytes()
        if key not in self._saved:                      # it is the same for every t
            self._saved[key] = block_diag(*[r(x, x_prime) for r in self.kernels])
        return self._saved[key]

    def covariance(self, x: np.ndarray, G: np.ndarray) -> np.ndarray:
        """C at the points x, shape (n q, n q), given the scaled gradient G on mu."""
        xi = self.measure.xi
        A = self.rule.coefficients(G, self.measure.w)
        R = self.base(x, x)
        if A.shape[1] == 0:
            return R
        h = self.base(x, xi) @ A
        H = A.T @ self.base(xi, xi) @ A
        return R - h @ np.linalg.solve(H, h.T)


class MultiOutputLikelihood:
    """J(t) = log p(Y | t), with the bias averaged out, in scaled units:

        stacked (Y - f(X, t)) / s   ~   N( 0,  C_t + diag(noise variances) ).

    noise_sd   one per output, in the units of that output, shape (q,)
    gradient   t -> scaled gradient on the points of mu, (m, q, p), from any source.
               None: the exact one, from the model
    """

    def __init__(self, model: MultiOutputModel, X: np.ndarray, scales: OutputScales,
                 prior: StackedBiasPrior, noise_sd: np.ndarray,
                 gradient: Callable[[np.ndarray], np.ndarray] | None = None):
        self.model, self.X, self.scales, self.prior = model, X, scales, prior
        self.gradient = gradient or (
            lambda t: scales.scaled(model.gradient(prior.measure.xi, t)))
        self._noise = np.repeat((np.asarray(noise_sd) / scales.s) ** 2, len(X))

    def __call__(self, Y: np.ndarray, t: np.ndarray) -> np.ndarray:
        """J at t for N data sets at once: Y has shape (N, n, q), the result (N,)."""
        K = self.prior.covariance(self.X, self.gradient(t)) + np.diag(self._noise)
        residual = np.moveaxis((Y - self.model.f(self.X, t)) / self.scales.s, 2, 1)
        residual = residual.reshape(len(Y), -1)                         # stacked
        L = np.linalg.cholesky(K)
        u = solve_triangular(L, residual.T, lower=True)
        return (-0.5 * np.sum(u**2, axis=0) - np.sum(np.log(np.diag(L)))
                - 0.5 * len(K) * np.log(2 * np.pi))
