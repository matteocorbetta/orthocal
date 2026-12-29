"""
From data to theta, and then to the bias at an unseen x
=======================================================

Two stages, and the second never changes the first:

1. theta. The posterior of t uses the measured points only. The condition is "the average of
   gradient x bias over the measured points is zero", and the unknown hyperparameters are
   averaged out.

2. The bias elsewhere. For ONE value of t and of the hyperparameters, the bias is a GP and
   the residuals e = Y - f(X, t) are its noisy data. So at an unseen x, ordinary GP
   regression, with the kernel C that knows the condition:

       mean     = C(x, X) ( C(X, X) + noise^2 I )^-1 e
       variance = C(x, x) - C(x, X) ( C(X, X) + noise^2 I )^-1 C(X, x).

   We do not know t and the hyperparameters. So we draw many values from their posterior,
   predict with each, and average. The spread between the predictions is added to the
   uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from input_hyperparameters import InputRange, InputsOnGrid
from multi_input_core import KernelPerInput
from operating_toy import OwnPointsToy

from multi_output_core import SummedConstraint  # isort: skip


@dataclass(frozen=True)
class Prediction:
    """The bias at some x, for N data sets: mean and sd, scaled, shape (N, len(x))."""

    mean: np.ndarray
    sd: np.ndarray


class OwnPointsCalibration:
    """Posterior of t (one parameter, on a grid) and draws of the hyperparameters."""

    def __init__(self, toy: OwnPointsToy, grid: InputRange, Y: np.ndarray, T: np.ndarray,
                 draws: int = 40, seed: int = 0):
        self.toy, self.grid, self.Y, self.T = toy, grid, Y, T
        output, rng = InputsOnGrid(toy.X, toy.points, grid), np.random.default_rng(seed)
        J, picks = [], []
        for t in T:                             # at each t: J, and some hyperparameters
            t = np.array([t])
            e = output.at(toy.residual(Y, t), toy.scaled_gradient(t))
            log_w = e.log_likelihood + e.log_prior + SummedConstraint().log_correction([e.pulls])
            J.append(logsumexp(log_w, axis=1))
            cumulative = np.cumsum(np.exp(log_w - J[-1][:, None]), axis=1)
            picks.append([np.searchsorted(c, rng.random(draws) * c[-1]) for c in cumulative])
        p = np.exp(np.array(J).T - np.max(J, axis=0)[:, None])
        self.p = p / p.sum(axis=1, keepdims=True)
        # joint draws: t from its posterior, then hyperparameters drawn at that t
        self.t_number = np.array([rng.choice(len(T), draws, p=row) for row in self.p])
        rows, columns = np.arange(len(Y))[:, None], np.arange(draws)
        self.pick = np.array(picks)[self.t_number, rows, columns]

    def predict_bias(self, x: np.ndarray) -> Prediction:
        """Stage 2: the bias at the points x."""
        toy, X, n = self.toy, self.toy.X, len(self.toy.X)
        sd, vector, noise = self.grid.unpack(self.pick)
        kernels = [KernelPerInput(1.0, v) for v in self.grid.lengthscales.vectors]
        R = np.array([r(X, np.vstack([X, x])) for r in kernels])        # [L, n, n + len(x)]
        A = np.array([toy.points.w[:, None] * toy.scaled_gradient(np.array([t]))
                      for t in self.T])
        residual = np.array([toy.residual(self.Y, np.array([t])) for t in self.T])
        mean, variance = [], []
        for i in range(len(self.Y)):
            a, r = A[self.t_number[i]], R[vector[i]]                    # one row for each draw
            h = np.swapaxes(r, 1, 2) @ a                                # Cov(bias, condition)
            H = np.swapaxes(a, 1, 2) @ h[:, :n]
            half = np.linalg.solve(H, np.swapaxes(h, 1, 2))
            s2 = sd[i][:, None, None] ** 2
            C = s2 * (r - h[:, :n] @ half)
            K = C[:, :, :n] + noise[i][:, None, None] ** 2 * np.eye(n)
            weights = np.linalg.solve(K, C[:, :, n:])                   # [draw, n, len(x)]
            m = np.einsum("dnx,dn->dx", weights, residual[self.t_number[i], i])
            prior = s2[:, 0] * (1 - np.einsum("dxk,dkx->dx", h[:, n:], half[:, :, n:]))
            v = prior - np.einsum("dnx,dnx->dx", weights, C[:, :, n:])
            mean.append(m.mean(axis=0))
            variance.append(np.maximum(v, 0).mean(axis=0) + m.var(axis=0))
        return Prediction(np.array(mean), np.sqrt(variance))
