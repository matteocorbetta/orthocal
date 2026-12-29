"""
A toy with as many parameters as we like, and a collinearity dial
=================================================================

The model
---------
A curve over x in [0, 1], made of p waves. Wave k makes k full cycles, and the
parameters shift the waves sideways: they set the PHASES.

    f(x, t) = sum_k  sqrt(2) sin( 2 pi k x + w s_k ),       s = B t,
                                                            t in [-1, 1]^p

With B = I, parameter k is simply the phase of wave k. (w = 1.5 rad: over its
range each parameter shifts its wave by about half a cycle.)

Why this model
--------------
1. The exact gradient is known. With B = I,

       g_k(x, t) = d f / d t_k = w sqrt(2) cos( 2 pi k x + w t_k ).

2. The gradient changes DIRECTION with t (the cosine slides along x). Only the
   direction matters for the orthogonal prior (step 2), so a model like
   t_k * wave_k(x), whose gradient only changes length, would be too easy.

3. Waves with different numbers of cycles are orthogonal: their product
   averages to zero over [0, 1], whatever their phases. So with B = I the
   gradients of different parameters are uncorrelated, for EVERY t.

The dial
--------
By the chain rule, mixing the parameters mixes the gradients: the new gradient
matrix is G B. Since the original columns are orthogonal with equal length w,

       (average over x of g_j g_k) / w^2  =  (B^T B)[j, k].

So to get any correlation matrix C between the gradients we only need a B with
B^T B = C. For two parameters with correlation rho:

       B = [ 1        rho         ]        s_1 = t_1 + rho t_2
           [ 0  sqrt(1 - rho^2)   ]        s_2 = sqrt(1 - rho^2) t_2

At rho = 1, t_2 loses its own effect: the model sees only t_1 + t_2, and no
data can tell the two apart. That is collinearity.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import qmc

from gradient_core import AnalyticGradient, NoisySimulator, ParameterBox, Simulator
from section32_toy import Section32GradientToy  # noqa: F401  (makes unified_formulation importable)

from section32_core import DiscreteMeasure  # isort: skip
from two_parameter_core import uniform_measure  # isort: skip


class GradientCorrelation:
    """Target correlation matrices C between the parameters' gradients."""

    @staticmethod
    def independent(p: int) -> np.ndarray:
        """No collinearity: every parameter has an effect of its own."""
        return np.eye(p)

    @staticmethod
    def pair(p: int, rho: float) -> np.ndarray:
        """Parameters 1 and 2 have correlation rho; the others are independent."""
        if p < 2:
            raise ValueError("a correlated pair needs p >= 2")
        C = np.eye(p)
        C[0, 1] = C[1, 0] = rho
        return C

    @staticmethod
    def hidden_triple(p: int) -> np.ndarray:
        """g_3 is proportional to g_1 + g_2: exactly redundant, yet no PAIR of
        parameters has a correlation above 1/sqrt(2) = 0.71."""
        if p < 3:
            raise ValueError("a redundant triple needs p >= 3")
        C = np.eye(p)
        C[0, 2] = C[2, 0] = C[1, 2] = C[2, 1] = 1 / np.sqrt(2)
        return C


class PhaseWaves(Simulator):
    """f(x, t) = sum_k sqrt(2) sin(2 pi k x + w (B t)_k),  with B^T B = C."""

    def __init__(self, correlation: np.ndarray, w: float = 1.5):
        C = np.atleast_2d(np.asarray(correlation, dtype=float))
        lam, V = np.linalg.eigh(C)
        if not np.allclose(C, C.T) or not np.allclose(np.diag(C), 1) or lam.min() < -1e-9:
            raise ValueError("correlation must be symmetric, with unit diagonal "
                             "and no negative eigenvalue")
        self.C, self.w = C, w
        self.p = len(C)
        self.box = ParameterBox(-np.ones(self.p), np.ones(self.p))
        # B: upper triangular with B^T B = C. A Cholesky factor, computed in a
        # way that still works when C is singular (perfect collinearity).
        root = np.sqrt(np.clip(lam, 0, None))[:, None] * V.T            # root^T root = C
        B = np.linalg.qr(root, mode="r")
        self.B = B * np.where(np.diag(B) < 0, -1.0, 1.0)[:, None]

    def _angles(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """2 pi k x_i + w s_k, shape (n, p)."""
        s = self.B @ np.atleast_1d(np.asarray(t, dtype=float))
        cycles = np.arange(1, self.p + 1)
        return 2 * np.pi * np.outer(np.atleast_1d(x), cycles) + self.w * s

    def f(self, x, t):
        return np.sqrt(2) * np.sin(self._angles(x, t)).sum(axis=1)

    def exact_gradient(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Chain rule: (gradient with respect to the phases s) times B, shape (n, p)."""
        return self.w * np.sqrt(2) * np.cos(self._angles(x, t)) @ self.B


class MultiParameterToy:
    """The simulator, its measure mu, and the exact gradient as the reference."""

    def __init__(self, correlation: np.ndarray, n_x: int = 65, noise_sd: float = 0.0):
        clean = PhaseWaves(correlation)
        #: what the methods are allowed to run (with solver noise, if any)
        self.simulator: Simulator = NoisySimulator(clean, noise_sd) if noise_sd > 0 else clean
        self.clean = clean              # the model without solver noise, for reference
        self.p = clean.p
        self.box = clean.box
        #: mu: every x in [0, 1] counts the same
        self.measure: DiscreteMeasure = uniform_measure(0.0, 1.0, n_x)
        self.x = self.measure.xi
        self.exact = AnalyticGradient(clean.exact_gradient)

    def random_t(self, n: int, seed: int) -> np.ndarray:
        """n parameter vectors, uniformly at random in Theta, shape (n, p)."""
        u = np.random.default_rng(seed).random((n, self.p))
        return self.box.low + u * self.box.width

    def spread_runs(self, n: int, seed: int) -> np.ndarray:
        """A Latin hypercube: n runs that cover every parameter's range evenly.
        The usual way to start a BO."""
        u = qmc.LatinHypercube(self.p, rng=seed).random(n)
        return self.box.low + u * self.box.width

    def points_near(self, centre: np.ndarray, n: int, seed: int, rel_sd: float = 0.1
                    ) -> np.ndarray:
        """n points scattered around `centre`, sd = rel_sd of each range, inside Theta."""
        z = np.random.default_rng(seed).standard_normal((n, self.p))
        return np.clip(centre + rel_sd * self.box.width * z, self.box.low, self.box.high)

    def clustered_runs(self, centre: np.ndarray, n: int, seed: int) -> np.ndarray:
        """Half the runs spread over Theta, half close to `centre`: a caricature
        of a BO that has started to exploit the optimum it found."""
        return np.vstack([self.spread_runs(n // 2, seed),
                          self.points_near(centre, n - n // 2, seed)])

    def subspace_angle(self, G: np.ndarray, H: np.ndarray) -> float:
        """Largest angle (degrees) between the spaces spanned by two gradient matrices.

        With one parameter it is the angle between two gradient curves. With p
        of them, the orthogonal prior forbids every bias in span(g_1 .. g_p):
        only that SPACE matters, not the individual columns. The angle is

            0   every direction of one space also lies in the other;
            90  some direction of one space is completely missed by the other.

        Computed in the inner product of mu, where the orthogonality lives.
        """
        root_w = np.sqrt(self.measure.w)[:, None]
        Q_G, _ = np.linalg.qr(root_w * G)
        Q_H, _ = np.linalg.qr(root_w * H)
        missed = Q_H - Q_G @ (Q_G.T @ Q_H)              # the part of H outside span(G)
        return float(np.degrees(np.arcsin(min(1.0, np.linalg.norm(missed, 2)))))

    def correlation_of(self, G: np.ndarray) -> np.ndarray:
        """Correlation between the columns of a gradient matrix, over x:

            rho_jk = <g_j, g_k> / (|g_j| |g_k|),    <a, b> = average of a b under mu.

        It compares the EFFECTS of two parameters on the output curve. It has
        nothing to do with how the values of t were sampled.
        """
        M = G.T @ (self.measure.w[:, None] * G)
        size = np.sqrt(np.diag(M))
        return M / np.outer(size, size)
