"""
Plug-and-play model gradients for orthogonal calibration
========================================================

Plumlee's orthogonal prior needs one thing from the computer model besides its
output: how that output moves when a parameter moves,

    G[i, k] = d f(x_i, t) / d t_k            (n inputs x p parameters).

For a real simulator nobody hands us G. This module makes the gradient a part
you can swap, SEPARATE from the model:

    AnalyticGradient      a formula you supply (exact; the reference in toys)
    ForwardDifference     run the model at t and t + h,      p + 1 runs per t
    CentralDifference     run the model at t - h and t + h,  2p runs per t
    GPEmulatorGradient    fit a GP to runs you already have, differentiate it:
                          no extra runs

All of them answer the same call, provider.gradient(x, t) -> G. Code that uses
a gradient never knows where it came from.

Notation (as in unified_formulation/)
-------------------------------------
x    inputs, shape (n,)
t    ONE candidate parameter vector, shape (p,), also when p = 1
T    several of them, one per row, shape (N, p)
G    the gradient at one t, shape (n, p)

Assumption: one model RUN means one value of t, and returns the whole curve
f(., t). So we count distinct values of t, not values of x.

NOT to be confused with the gradient of the BO objective J(t): G is the
sensitivity of the model's OUTPUT, a curve over x for each parameter.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize


# =============================================================================
# 1. The parameter space and the simulator (a black box: no gradient here)
# =============================================================================
@dataclass(frozen=True)
class ParameterBox:
    """Theta: a box, low_k <= t_k <= high_k.

    Parameters can have very different units (a length in mm, a modulus in Pa).
    Steps and lengthscales are therefore expressed as a FRACTION of each range,
    i.e. in unit coordinates u = (t - low) / (high - low), between 0 and 1.
    """

    low: np.ndarray
    high: np.ndarray

    def __post_init__(self):
        low = np.atleast_1d(np.asarray(self.low, dtype=float))
        high = np.atleast_1d(np.asarray(self.high, dtype=float))
        if low.shape != high.shape or np.any(high <= low):
            raise ValueError("ParameterBox needs low < high for every parameter")
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)

    @property
    def p(self) -> int:
        return len(self.low)

    @property
    def width(self) -> np.ndarray:
        return self.high - self.low

    def to_unit(self, t: np.ndarray) -> np.ndarray:
        return (np.asarray(t, dtype=float) - self.low) / self.width

    def contains(self, t: np.ndarray) -> bool:
        return bool(np.all(t >= self.low) and np.all(t <= self.high))


class Simulator(ABC):
    """The expensive computer model f(x, t). It only knows how to be RUN."""

    box: ParameterBox

    @abstractmethod
    def f(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """The output curve at inputs x, shape (n,), for one parameter vector t."""


class ScalarModelSimulator(Simulator):
    """Adapter: a one-parameter model of unified_formulation/ as a Simulator.

    Those models take t as a plain number; here t is always a vector.
    """

    def __init__(self, model):
        self.model = model
        self.box = ParameterBox(*model.Theta)

    def f(self, x, t):
        return self.model.f(x, np.atleast_1d(t)[0])


class RunCounter(Simulator):
    """Wraps a simulator and counts its runs: the cost we want to keep low.

    Asking twice for the same t costs one run (you would have saved the
    output). So the run at t that J(t) needs anyway is not paid for again by
    a forward difference at t.
    """

    def __init__(self, simulator: Simulator):
        self.simulator = simulator
        self.box = simulator.box
        self._seen: set[tuple[float, ...]] = set()

    def f(self, x, t):
        self._seen.add(tuple(np.atleast_1d(t).tolist()))
        return self.simulator.f(x, t)

    @property
    def runs(self) -> int:
        return len(self._seen)

    def reset(self) -> None:
        self._seen.clear()


class NoisySimulator(Simulator):
    """Adds solver noise: small errors that change erratically with t.

    Real solvers stop at a tolerance, re-mesh, use random numbers... so two
    runs at almost the same t differ by a bit more than the physics says.
    The noise is REPEATABLE: the same t always gives the same output, as with
    a real deterministic code. sd is in units of the output.
    """

    def __init__(self, simulator: Simulator, sd: float, seed: int = 0):
        self.simulator = simulator
        self.box = simulator.box
        self.sd = sd
        self.seed = seed

    def f(self, x, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        rng = np.random.default_rng([self.seed, int.from_bytes(t.tobytes(), "little")])
        return self.simulator.f(x, t) + self.sd * rng.standard_normal(len(np.atleast_1d(x)))


# =============================================================================
# 2. The plug: one interface for every way of getting the gradient
# =============================================================================
class GradientProvider(ABC):
    """Anything that can answer: "how does the output curve move with each t_k?" """

    name: str

    @abstractmethod
    def gradient(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """G[i, k] = d f(x_i, t) / d t_k, shape (n, p)."""

    def gram_error(self, x: np.ndarray, w: np.ndarray, t: np.ndarray) -> np.ndarray | None:
        """How much the error of G is expected to add to  G^T diag(w) G, shape (p, p).

        For a direction v in parameter space, v^T (gram_error) v is the expected
        squared size of the error in the slope along v. None: this method does
        not know its own error.
        """
        return self.expected_error(x, np.diag(w), t)

    def expected_error(self, x: np.ndarray, A: np.ndarray, t: np.ndarray) -> np.ndarray | None:
        """E[ Delta^T A Delta ], shape (p, p), with Delta the error of G and A any
        (n, n) matrix. None: this method does not know its own error."""
        return None


class AnalyticGradient(GradientProvider):
    """The exact gradient, from a function (x, t) -> G that you supply.

    By hand, or by automatic differentiation if the model supports it.
    """

    name = "analytic"

    def __init__(self, function: Callable[[np.ndarray, np.ndarray], np.ndarray]):
        self.function = function

    def gradient(self, x, t):
        return self.function(np.atleast_1d(x), np.atleast_1d(t))

    def expected_error(self, x, A, t):
        p = len(np.atleast_1d(t))
        return np.zeros((p, p))


# =============================================================================
# 3. Finite differences: nudge one parameter at a time and run again
# =============================================================================
class FiniteDifferenceGradient(GradientProvider):
    """Slope between two runs that differ only in t_k:

        G[:, k]  ~  ( f(x, t_plus) - f(x, t_minus) ) / (distance between them).

    The step h_k = rel_step * (range of t_k) has to balance two errors:
      * too LARGE: the slope of a chord is not the slope of the curve;
      * too SMALL: the two outputs are almost equal, and their tiny difference
        is swamped by solver noise e. The slope error is about e / h.

    The model is never run outside Theta, where it may not be valid: at the
    edge the stencil becomes one-sided.
    """

    def __init__(self, simulator: Simulator, rel_step: float):
        if not 0 < rel_step <= 0.5:
            raise ValueError("rel_step is a fraction of the parameter range, in (0, 0.5]")
        self.simulator = simulator
        self.rel_step = rel_step

    @abstractmethod
    def _stencil(self, t_k: float, h: float, low: float, high: float) -> tuple[float, float]:
        """The two values of t_k to run, as (plus, minus)."""

    def gradient(self, x, t):
        x, t = np.atleast_1d(x), np.atleast_1d(np.asarray(t, dtype=float))
        box = self.simulator.box
        G = np.empty((len(x), box.p))
        for k in range(box.p):
            t_plus, t_minus = t.copy(), t.copy()
            t_plus[k], t_minus[k] = self._stencil(
                t[k], self.rel_step * box.width[k], box.low[k], box.high[k])
            rise = self.simulator.f(x, t_plus) - self.simulator.f(x, t_minus)
            G[:, k] = rise / (t_plus[k] - t_minus[k])
        return G


class ForwardDifference(FiniteDifferenceGradient):
    """Runs t and t + h. Chord error ~ h. Cost: p + 1 runs, one of which (at t)
    the calibration needs anyway. Steps backward where t + h would leave Theta."""

    name = "forward difference"

    def _stencil(self, t_k, h, low, high):
        return (t_k + h, t_k) if t_k + h <= high else (t_k, t_k - h)


class CentralDifference(FiniteDifferenceGradient):
    """Runs t - h and t + h. Chord error ~ h^2, much smaller. Cost: 2p runs, on
    top of the run at t. Near the edge of Theta one side is shortened, and the
    error is again ~ h there."""

    name = "central difference"

    def _stencil(self, t_k, h, low, high):
        return min(t_k + h, high), max(t_k - h, low)


# =============================================================================
# 4. The GP emulator: learn f from the runs we have, then differentiate it
# =============================================================================
class GPEmulator:
    """A GP for the map  t -> f(x_j, t),  one output per input x_j of the grid.

    In unit coordinates u, every output has the same squared-exponential kernel

        k(u, u') = exp( -1/2 sum_k (u_k - u'_k)^2 / l_k^2 ),

    with its own mean and variance s_j^2. A run returns the whole curve, so all
    outputs share the SAME runs, hence one N x N matrix K for all of them.

    Why its gradient is free: the prediction is a weighted sum of kernels,

        mean(u) = m + sum_i alpha_i k(u, u_i),

    and only k depends on u. Differentiating k (one line of algebra) gives the
    gradient, with no new model run:

        d k(u, u_i) / d u_k = -(u_k - u_ik) / l_k^2  k(u, u_i).

    A nugget on the diagonal of K absorbs solver noise. The lengthscales and
    the nugget are chosen by maximum likelihood.
    """

    #: Search limits, as natural logs. Lengthscales are fractions of the range;
    #: the nugget is a fraction of the output variance.
    LOG_LENGTHSCALE = (np.log(0.03), np.log(10.0))
    LOG_NUGGET = (np.log(1e-8), np.log(1e-1))

    def __init__(self, box: ParameterBox, x: np.ndarray):
        self.box = box
        self.x = np.atleast_1d(np.asarray(x, dtype=float))
        self.T = np.empty((0, box.p))
        self.F = np.empty((0, len(self.x)))

    # ---- data ---------------------------------------------------------------
    def add_runs(self, T: np.ndarray, F: np.ndarray) -> GPEmulator:
        """Add model runs (rows of T, and their output curves, rows of F), refit.

        In a BO loop: call this after each new run. Nothing is thrown away.
        """
        T, F = np.atleast_2d(T), np.atleast_2d(F)
        if T.shape != (len(F), self.box.p) or F.shape[1] != len(self.x):
            raise ValueError(f"expected T (N, {self.box.p}) and F (N, {len(self.x)}), "
                             f"got {T.shape} and {F.shape}")
        self.T, self.F = np.vstack([self.T, T]), np.vstack([self.F, F])
        if len(self.T) < 2:
            raise ValueError("the emulator needs at least 2 runs")
        self._fit()
        return self

    # ---- fitting ------------------------------------------------------------
    def _k(self, U: np.ndarray, V: np.ndarray, lengthscale: np.ndarray) -> np.ndarray:
        d = (U[:, None, :] - V[None, :, :]) / lengthscale
        return np.exp(-0.5 * np.sum(d**2, axis=-1))

    def _solve(self, log_params: np.ndarray):
        """Everything that follows from the lengthscales and the nugget."""
        lengthscale, nugget = np.exp(log_params[:-1]), np.exp(log_params[-1])
        K = self._k(self._U, self._U, lengthscale) + nugget * np.eye(len(self._U))
        L = np.linalg.cholesky(K)
        alpha = cho_solve((L, True), self._centred)
        # best variance of each output given K; the floor covers flat outputs
        s2 = np.maximum(np.mean(self._centred * alpha, axis=0), 1e-300)
        return lengthscale, L, alpha, s2

    def _negative_log_likelihood(self, log_params: np.ndarray) -> tuple[float, np.ndarray]:
        """Minus the GP log marginal likelihood, summed over the outputs (up to
        a constant), and its derivatives with respect to log_params.

        With s_j^2 at its best value, and alpha_j = K^{-1} y_j:

            log L       = -N/2 sum_j log s_j^2 - n/2 log |K|
            d log L     = 1/2 trace( [sum_j alpha_j alpha_j^T / s_j^2 - n K^{-1}] dK )
            dK/d log l_k    = k(u, u') (u_k - u'_k)^2 / l_k^2
            dK/d log nugget = nugget * I
        """
        try:
            lengthscale, L, alpha, s2 = self._solve(log_params)
        except np.linalg.LinAlgError:
            return 1e25, np.zeros_like(log_params)
        N, n = self._centred.shape
        nugget = np.exp(log_params[-1])
        value = 0.5 * N * np.sum(np.log(s2)) + n * np.sum(np.log(np.diag(L)))
        bracket = (alpha / s2) @ alpha.T - n * cho_solve((L, True), np.eye(N))
        weighted = bracket * self._k(self._U, self._U, lengthscale)
        slope = np.empty_like(log_params)
        for k, l_k in enumerate(lengthscale):
            u = self._U[:, k]
            slope[k] = 0.5 * np.sum(weighted * (u[:, None] - u[None, :]) ** 2) / l_k**2
        slope[-1] = 0.5 * nugget * np.trace(bracket)
        return float(value), -slope

    def _fit(self) -> None:
        self._U = self.box.to_unit(self.T)
        self.mean_ = self.F.mean(axis=0)
        self._centred = self.F - self.mean_
        limits = [self.LOG_LENGTHSCALE] * self.box.p + [self.LOG_NUGGET]
        # several starts, because the likelihood can have more than one hill
        starts = [np.append(np.full(self.box.p, np.log(ls)), np.log(g))
                  for ls in (0.1, 0.3, 1.0) for g in (1e-7, 1e-3)]
        fits = [minimize(self._negative_log_likelihood, s, jac=True, bounds=limits,
                         method="L-BFGS-B") for s in starts]
        self.log_params_ = min(fits, key=lambda fit: fit.fun).x
        self.lengthscale_, self._L, self._alpha, self.s2_ = self._solve(self.log_params_)
        self.nugget_ = float(np.exp(self.log_params_[-1]))
        # How the outputs vary together, (n, n); its diagonal is s2_. The errors at
        # neighbouring x are alike, because the output is a smooth curve.
        self.output_covariance_ = self._centred.T @ self._alpha / len(self.T)

    # ---- prediction ---------------------------------------------------------
    def _dk(self, t: np.ndarray) -> np.ndarray:
        """d k(u, u_i) / d u_k at one t, shape (p, N)."""
        d = self.box.to_unit(np.atleast_1d(t)) - self._U
        k = np.exp(-0.5 * np.sum((d / self.lengthscale_) ** 2, axis=1))
        return (-(d / self.lengthscale_**2) * k[:, None]).T

    def mean(self, t: np.ndarray) -> np.ndarray:
        """The emulated curve f(x, t), shape (n,)."""
        u = self.box.to_unit(np.atleast_1d(t))[None, :]
        return self.mean_ + (self._k(u, self._U, self.lengthscale_) @ self._alpha)[0]

    def gradient(self, t: np.ndarray) -> np.ndarray:
        """d mean / d t, shape (n, p). Dividing by the range undoes u = (t - low)/range."""
        return (self._dk(t) @ self._alpha).T / self.box.width

    def slope_covariance(self, t: np.ndarray) -> np.ndarray:
        """Covariance between the p slopes of one output, divided by its s_j^2, (p, p).

        Prior covariance of the slopes, diag(1 / l_k^2), minus what the runs
        taught us. The off-diagonal terms matter: the runs may pin down
        slope 1 + slope 2 while leaving slope 1 - slope 2 uncertain.
        """
        a = solve_triangular(self._L, self._dk(t).T, lower=True)       # (N, p)
        V = np.diag(1.0 / self.lengthscale_**2) - a.T @ a
        return V / np.outer(self.box.width, self.box.width)

    def gradient_sd(self, t: np.ndarray) -> np.ndarray:
        """How unsure the emulator is about each entry of the gradient, shape (n, p)."""
        v = np.clip(np.diag(self.slope_covariance(t)), 0.0, None)
        return np.sqrt(np.outer(self.s2_, v))


class GPEmulatorGradient(GradientProvider):
    """The gradient of a GP emulator, behind the common interface.

    The emulator knows f only at its own grid of x (the points of the measure
    mu), so the gradient can be asked for there and nowhere else.
    """

    name = "GP emulator"

    def __init__(self, emulator: GPEmulator):
        self.emulator = emulator

    @classmethod
    def from_runs(cls, simulator: Simulator, x: np.ndarray, T: np.ndarray) -> GPEmulatorGradient:
        """Run the simulator at every row of T and fit the emulator to the results."""
        T = np.atleast_2d(T)
        F = np.array([simulator.f(np.atleast_1d(x), t) for t in T])
        return cls(GPEmulator(simulator.box, x).add_runs(T, F))

    def _rows(self, x: np.ndarray) -> np.ndarray:
        """Where each requested x sits in the emulator's grid."""
        distance = np.abs(np.atleast_1d(x)[:, None] - self.emulator.x[None, :])
        if np.any(distance.min(axis=1) > 1e-9):
            raise ValueError("the emulator has no output at some of these x; "
                             "build it on the points of the measure")
        return distance.argmin(axis=1)

    def gradient(self, x, t):
        return self.emulator.gradient(t)[self._rows(x)]

    def gradient_sd(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Standard deviation of each entry of G: the emulator's own error bar."""
        return self.emulator.gradient_sd(t)[self._rows(x)]

    def expected_error(self, x, A, t):
        """The error of G at outputs i, j and slopes k, l has covariance S_ij C_kl,
        with S the covariance of the outputs and C that of the slopes. Summing
        over the outputs:  E[ Delta^T A Delta ] = (sum_ij A_ij S_ij) C."""
        rows = self._rows(x)
        S = self.emulator.output_covariance_[np.ix_(rows, rows)]
        return float(np.sum(A * S)) * self.emulator.slope_covariance(t)
