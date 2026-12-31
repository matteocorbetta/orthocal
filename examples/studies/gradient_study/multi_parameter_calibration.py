"""
Calibrating the p-parameter toy with any gradient
=================================================

CalibrationProblem
    A truth, noisy measurements of it, and the objective a BO would maximise:

        J(t) = log pi(t) + log p(Y | t),    Y | t ~ N( f(X, t), K_t + v I ),

    with K_t the orthogonal prior on the bias, built from the gradient at t.
    The prior pi(t) is uniform on Theta. A ConstraintRegularizer can change how
    the orthogonality constraints are imposed; by default all of them are, exactly.

    The truth is BUILT so that the best parameter is known. Pick theta, take a
    smooth bias, and remove from it everything that lies in the space of the
    gradients at theta. What is left satisfies the orthogonality condition, so
    theta is a stationary point of the loss: moving t cannot reduce the bias.

PosteriorComparison
    Compares posteriors when p is too large for a grid (steps 1-2 used a grid
    of 1201 points; with p = 8 that would be 1201^8). We draw ONE set of
    samples from a wide distribution q that covers the posteriors of interest,
    and give each sample t_i a weight

        w_i  proportional to  exp( J(t_i) ) / q(t_i).

    A different gradient changes J, hence the weights, but not the samples. The
    misplaced probability of step 2 becomes 1/2 sum_i |w_i - w'_i|.

    Limit: if a posterior sits where there are (almost) no samples, very few
    weights are not zero. The result is then close to 1 and only means "far
    away". effective_samples() tells how many samples really count.

Kept simple on purpose: the scale and lengthscale of the bias are fixed at
sensible values, not estimated. Only the gradient changes.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import multivariate_t

from constraint_regularizer import ConstraintRegularizer, Constraints, HardConstraint
from gradient_core import GradientProvider
from multi_parameter_toy import GradientCorrelation, MultiParameterToy

from two_parameter_core import SquaredExponentialKernel  # isort: skip


class CalibrationProblem:
    """Truth, data and objective J(t) for the toy with p parameters."""

    BIAS_SD = 0.3               # typical size of the bias (each wave has size about 1)
    NOISE_SD = 0.1              # measurement noise
    BEST = 0.3                  # every component of theta

    def __init__(self, p: int, correlation: np.ndarray | None = None,
                 bias_lengthscale: float = 0.1, solver_noise: float = 1e-3, seed: int = 3):
        C = GradientCorrelation.independent(p) if correlation is None else correlation
        self.toy = toy = MultiParameterToy(C, noise_sd=solver_noise)
        self.p = p
        self.xi, self.w = toy.x, toy.measure.w
        self.theta = np.full(p, self.BEST)
        self.bias = self._orthogonal_bias()
        self.truth = toy.clean.f(self.xi, self.theta) + self.bias

        self.X = self.xi[::2]                           # measured at every other point
        noise = np.random.default_rng(seed).standard_normal(len(self.X))
        self.Y = self.truth[::2] + self.NOISE_SD * noise

        # Kernel matrices that do not depend on t: computed once.
        kernel = SquaredExponentialKernel(self.BIAS_SD**2, bias_lengthscale)
        self._R_XX = kernel(self.X, self.X)
        self._R_Xxi = kernel(self.X, self.xi)
        self._R_xixi = kernel(self.xi, self.xi)

    def _orthogonal_bias(self) -> np.ndarray:
        """A trend plus a bump, minus its part in span(gradients at theta)."""
        z = (self.xi - 0.5) + 0.3 * np.exp(-((self.xi - 0.3) / 0.08) ** 2)
        z = z - self.w @ z
        G = self.toy.exact.gradient(self.xi, self.theta)
        WG = self.w[:, None] * G
        z = z - G @ np.linalg.lstsq(G.T @ WG, WG.T @ z, rcond=None)[0]
        return self.BIAS_SD * z / np.sqrt(self.w @ z**2)

    def H(self, G: np.ndarray) -> np.ndarray:
        """Prior covariance of ell = (<g_1, z>, ..., <g_p, z>), for gradients G."""
        A = self.w[:, None] * G
        return A.T @ self._R_xixi @ A

    def true_error(self, G: np.ndarray, G_hat: np.ndarray) -> Constraints:
        """The constraints with their ACTUAL error, which only a toy knows. For eta."""
        return Constraints(G.T @ (self.w[:, None] * G), self.H(G), self.H(G_hat - G))

    def constraints(self, provider: GradientProvider, t: np.ndarray, with_error: bool = True
                    ) -> tuple[np.ndarray, Constraints]:
        """The gradient at t, and the constraints with the error the provider EXPECTS."""
        G = provider.gradient(self.xi, t)
        error = None
        if with_error:
            WRW = self.w[:, None] * self._R_xixi * self.w
            error = provider.expected_error(self.xi, WRW, t)
        return G, Constraints(G.T @ (self.w[:, None] * G), self.H(G), error)

    def J(self, provider: GradientProvider | None, t: np.ndarray,
          regularizer: ConstraintRegularizer = HardConstraint()) -> float:
        """The objective at t, up to a constant. provider = None is K&O'H.

        Same formulas as OrthogonalKernel / ConditionedKernel, with the kernel
        matrices reused:  K_t = R - h P h^T, where P = H^{-1} unless the
        regularizer says otherwise.
        """
        t = np.asarray(t, dtype=float)
        if not self.toy.box.contains(t):
            return -np.inf
        return self.score(self.toy.clean.f(self.xi, t), provider, t, regularizer)

    def score(self, output: np.ndarray, provider: GradientProvider | None, t: np.ndarray,
              regularizer: ConstraintRegularizer = HardConstraint()) -> float:
        """J at t from an output curve we already have (on the grid xi): no model run."""
        K = self._R_XX + self.NOISE_SD**2 * np.eye(len(self.X))
        if provider is not None:
            G, c = self.constraints(provider, t, regularizer.needs_error)
            h = self._R_Xxi @ (self.w[:, None] * G)
            K = K - h @ regularizer.weight(c) @ h.T
        e = self.Y - output[::2]
        L = cho_factor(K, lower=True)
        return float(-0.5 * e @ cho_solve(L, e) - np.sum(np.log(np.diag(L[0]))))

    def expected_eta(self, provider: GradientProvider | None, t: np.ndarray,
                     regularizer: ConstraintRegularizer = HardConstraint()) -> float:
        """eta expected by the provider at t, for the constraints that are imposed.
        nan if there is no gradient, or if it does not know its own error."""
        if provider is None:
            return np.nan
        c = self.constraints(provider, t)[1]
        if c.error is None:
            return np.nan
        return regularizer.imposed(c).eta

    def best_t(self, provider: GradientProvider | None,
               regularizer: ConstraintRegularizer = HardConstraint()) -> np.ndarray:
        """The t that maximises J, searching from theta. Needs a smooth J."""
        with np.errstate(invalid="ignore"):     # a trial step may leave the box: J = -inf
            return minimize(lambda t: -self.J(provider, t, regularizer), self.theta,
                            method="BFGS", options={"gtol": 1e-4}).x

    def gaussian_at(self, provider: GradientProvider | None,
                    regularizer: ConstraintRegularizer = HardConstraint(),
                    widest_sd: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
        """Best t, and the covariance from the curvature of J there (Laplace).

        Along a redundant direction J is flat and the covariance infinite.
        widest_sd puts a limit on it.
        """
        m, step = self.best_t(provider, regularizer), 1e-3 * np.eye(self.p)

        def J(t):
            return self.J(provider, t, regularizer)

        curvature = np.array([[J(m + a + b) - J(m + a - b) - J(m - a + b) + J(m - a - b)
                               for b in step] for a in step]) / (4 * 1e-6)
        return m, np.linalg.inv(-curvature + np.eye(self.p) / widest_sd**2)


class PosteriorComparison:
    """Weighted samples shared by all the posteriors of one problem.

    The reference is the exact gradient with every constraint imposed. If some
    parameters are redundant, pass `exact_regularizer` to skip the constraints
    that are exactly 0 = 0, and `widest_sd` for the flat directions.
    """

    def __init__(self, problem: CalibrationProblem, n_samples: int = 1000, seed: int = 0,
                 exact_regularizer: ConstraintRegularizer = HardConstraint(),
                 widest_sd: float = np.inf):
        self.problem = problem
        rng = np.random.default_rng(seed)
        self.exact_gaussian = problem.gaussian_at(problem.toy.exact, exact_regularizer, widest_sd)
        self.koh_gaussian = problem.gaussian_at(None, widest_sd=widest_sd)
        # q: half around the exact posterior, half around K&O'H's, both made wider
        parts = [multivariate_t(m, 1.3 * C, df=8, seed=rng)
                 for m, C in (self.exact_gaussian, self.koh_gaussian)]
        self.samples = np.vstack([q.rvs(n_samples // 2).reshape(-1, problem.p) for q in parts])
        self._log_q = np.log(sum(q.pdf(self.samples) for q in parts))
        self.exact_weights = self.weights(problem.toy.exact, exact_regularizer)
        center = self.exact_weights @ self.samples
        self.exact_sd = np.sqrt(self.exact_weights @ (self.samples - center) ** 2)

    def weights(self, provider: GradientProvider | None,
                regularizer: ConstraintRegularizer = HardConstraint(),
                output: Callable[[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
        """`output` gives the model's curve at t; None: the model itself."""
        pb = self.problem
        log_w = np.array([
            pb.J(provider, t, regularizer) if output is None
            else pb.score(output(t), provider, t, regularizer) if pb.toy.box.contains(t)
            else -np.inf for t in self.samples]) - self._log_q
        w = np.exp(log_w - log_w.max())
        return w / w.sum()

    def misplaced(self, provider: GradientProvider | None,
                  regularizer: ConstraintRegularizer = HardConstraint(),
                  output: Callable[[np.ndarray], np.ndarray] | None = None) -> float:
        """Probability in the wrong place, compared with the exact gradient."""
        return float(0.5 * np.sum(np.abs(self.weights(provider, regularizer, output)
                                         - self.exact_weights)))

    @staticmethod
    def effective_samples(weights: np.ndarray) -> float:
        """1 / sum w_i^2: how many samples carry the result."""
        return float(1.0 / np.sum(weights**2))

    def shift(self, provider: GradientProvider | None) -> float:
        """Largest shift of the best t, in posterior standard deviations."""
        moved = self.problem.best_t(provider) - self.exact_gaussian[0]
        return float(np.max(np.abs(moved) / self.exact_sd))
