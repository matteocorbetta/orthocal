"""
How far can we trust the conditions, with q outputs and unknown hyperparameters?
================================================================================

The gradient is estimated, so each condition has an error. The summed conditions and their
error are sums over the outputs (stacked_gradient.py). Written out with the hyperparameters:

    size    H  =  sd_1^2 H_1(l_1) + ... + sd_q^2 H_q(l_q),
    error   D  =  sd_1^2 D_1(l_1) + ... + sd_q^2 D_q(l_q),

with H_j, D_j for a bias of size 1. The warning light eta is the worst ratio (error / size)
over all directions of t.

With ONE output the size sd cancels, and eta depends on the lengthscale only
(bias_hyperparameter_estimation/gradient_trust.py). With several it does NOT cancel: the
output with the largest bias dominates both sums, and if its gradient is poor, so is the
condition. So eta belongs to a COMBINATION (psi_1, ..., psi_q), not to a lengthscale.

Two tools:

    ConditionTrust   eta for any combination.
    soften()         the soft constraint: impose each condition only as well as it is known.
                     The pull we compute is the true one plus an error with covariance D_j,
                     so D_j is added to its covariance.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from multi_output_core import ConstraintRule, Pulls
from output_hyperparameters import HyperparameterRange, OutputEvidence
from stacked_gradient import PerOutputEmulator

from section32_core import DiscreteMeasure  # isort: skip
from two_parameter_core import SquaredExponentialKernel  # isort: skip


class ConditionError:
    """D_j, the expected error of the pull of each output, at every grid point.

    For a GP emulator it is a product: a number that depends on the hyperparameters, times
    a (p, p) matrix that depends on t (GPEmulatorGradient.expected_error). The numbers are
    computed once.
    """

    def __init__(self, provider: PerOutputEmulator, grids: Sequence[HyperparameterRange],
                 measure: DiscreteMeasure):
        self.provider, W = provider, np.outer(measure.w, measure.w)
        self._numbers = []
        for output, grid in zip(provider.outputs, grids):
            S = output.emulator.output_covariance_
            per_lengthscale = np.array([
                np.sum(W * SquaredExponentialKernel(1.0, v)(measure.xi, measure.xi) * S)
                for v in grid.axes[1]])
            number = grid.axes[0][:, None, None] ** 2 * per_lengthscale[None, :, None]
            self._numbers.append(np.broadcast_to(number, grid.size).ravel())

    def at(self, t: np.ndarray) -> list[np.ndarray]:
        """One array (M, p, p) for each output."""
        return [number[:, None, None] * output.emulator.slope_covariance(t)
                for number, output in zip(self._numbers, self.provider.outputs)]


def soften(outputs: Sequence[OutputEvidence], errors: Sequence[np.ndarray]
           ) -> list[OutputEvidence]:
    """The same evidence, with the error of the gradient added to the pulls."""
    return [replace(o, pulls=Pulls(o.pulls.mean, o.pulls.covariance + D, o.pulls.prior + D))
            for o, D in zip(outputs, errors)]


class ConditionTrust:
    """The warning light eta, for any combination of grid points."""

    def __init__(self, outputs: Sequence[OutputEvidence], errors: Sequence[np.ndarray],
                 rule: ConstraintRule):
        """outputs, errors: at one t, for example the best so far."""
        relevant = [rule.relevant(Pulls(o.pulls.mean, D, o.pulls.prior))
                    for o, D in zip(outputs, errors)]
        self._D, self._H = [a.covariance for a in relevant], [a.prior for a in relevant]

    def eta(self, pick: np.ndarray) -> np.ndarray:
        """The warning light. pick: grid point of each output, shape (..., q)."""
        H, D = (sum(m[pick[..., j]] for j, m in enumerate(part)) for part in (self._H, self._D))
        size = np.sqrt(np.einsum("...kk->...k", H))
        scale = size[..., None] * size[..., None, :]
        # The share of the error, D relative to H + D, stays between 0 and 1.
        L = np.linalg.cholesky((H + D) / scale + 1e-13 * np.eye(H.shape[-1]))
        half = np.linalg.solve(L, D / scale)
        share = np.linalg.eigvalsh(np.linalg.solve(L, np.swapaxes(half, -1, -2)))[..., -1]
        share = np.clip(share, 0, 1 - 1e-14)
        return np.sqrt(share / (1 - share))
