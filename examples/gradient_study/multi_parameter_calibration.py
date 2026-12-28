"""
Calibrating the p-parameter toy with any gradient
=================================================

CalibrationProblem
    A truth, noisy measurements of it, and the objective a BO would maximise:

        J(t) = log pi(t) + log p(Y | t),    Y | t ~ N( f(X, t), K_t + v I ),

    with K_t the orthogonal prior on the bias, built from the gradient at t.
    The prior pi(t) is uniform on Theta.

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

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import multivariate_t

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

    def J(self, provider: GradientProvider | None, t: np.ndarray) -> float:
        """The objective at t, up to a constant. provider = None is K&O'H.

        Same formulas as OrthogonalKernel / ConditionedKernel, with the
        kernel matrices reused:  K_t = R - h H^{-1} h^T.
        """
        t = np.asarray(t, dtype=float)
        if np.any(t < self.toy.box.low) or np.any(t > self.toy.box.high):
            return -np.inf
        K = self._R_XX + self.NOISE_SD**2 * np.eye(len(self.X))
        if provider is not None:
            G = provider.gradient(self.xi, t)
            h = self._R_Xxi @ (self.w[:, None] * G)
            K = K - h @ np.linalg.solve(self.H(G), h.T)
        e = self.Y - self.toy.clean.f(self.X, t)
        L = cho_factor(K, lower=True)
        return float(-0.5 * e @ cho_solve(L, e) - np.sum(np.log(np.diag(L[0]))))

    def best_t(self, provider: GradientProvider | None) -> np.ndarray:
        """The t that maximises J, searching from theta. Needs a smooth J."""
        return minimize(lambda t: -self.J(provider, t), self.theta, method="BFGS",
                        options={"gtol": 1e-4}).x

    def gaussian_at(self, provider: GradientProvider | None) -> tuple[np.ndarray, np.ndarray]:
        """Best t, and the covariance from the curvature of J there (Laplace)."""
        m, step = self.best_t(provider), 1e-3 * np.eye(self.p)
        curvature = np.array([[self.J(provider, m + a + b) - self.J(provider, m + a - b)
                               - self.J(provider, m - a + b) + self.J(provider, m - a - b)
                               for b in step] for a in step]) / (4 * 1e-6)
        return m, np.linalg.inv(-curvature)


class PosteriorComparison:
    """Weighted samples shared by all the posteriors of one problem."""

    def __init__(self, problem: CalibrationProblem, n_samples: int = 1000, seed: int = 0):
        self.problem = problem
        rng = np.random.default_rng(seed)
        self.exact_gaussian = problem.gaussian_at(problem.toy.exact)
        self.koh_gaussian = problem.gaussian_at(None)
        # q: half around the exact posterior, half around K&O'H's, both made wider
        parts = [multivariate_t(m, 1.3 * C, df=8, seed=rng)
                 for m, C in (self.exact_gaussian, self.koh_gaussian)]
        self.samples = np.vstack([q.rvs(n_samples // 2).reshape(-1, problem.p) for q in parts])
        self._log_q = np.log(sum(q.pdf(self.samples) for q in parts))
        self.exact_weights = self.weights(problem.toy.exact)
        center = self.exact_weights @ self.samples
        self.exact_sd = np.sqrt(self.exact_weights @ (self.samples - center) ** 2)

    def weights(self, provider: GradientProvider | None) -> np.ndarray:
        log_w = np.array([self.problem.J(provider, t) for t in self.samples]) - self._log_q
        w = np.exp(log_w - log_w.max())
        return w / w.sum()

    def misplaced(self, provider: GradientProvider | None) -> float:
        """Probability in the wrong place, compared with the exact gradient."""
        return float(0.5 * np.sum(np.abs(self.weights(provider) - self.exact_weights)))

    @staticmethod
    def effective_samples(weights: np.ndarray) -> float:
        """1 / sum w_i^2: how many samples carry the result."""
        return float(1.0 / np.sum(weights**2))

    def shift(self, provider: GradientProvider | None) -> float:
        """Largest shift of the best t, in posterior standard deviations."""
        moved = self.problem.best_t(provider) - self.exact_gaussian[0]
        return float(np.max(np.abs(moved) / self.exact_sd))
