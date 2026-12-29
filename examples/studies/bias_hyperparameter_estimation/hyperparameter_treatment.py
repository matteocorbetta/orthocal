"""
Many candidates t, unknown hyperparameters psi: what do we use for J(t)?
========================================================================

A calibration compares candidates t through J(t) = log p(Y | t), but what we can
compute is log p(Y | t, psi), which also depends on the bias hyperparameters psi. Three
ways to get rid of psi:

    RefitAtEachT     J(t) = max over psi of log p(Y | t, psi)
                     every candidate is judged with the psi that suits it best
    SharedEstimate   find the best pair (t, psi) once, then keep that psi for all t:
                     J(t) = log p(Y | t, psi_hat)
                     every candidate is judged by the same rules
    AverageOver      J(t) = log of the average of p(Y | t, psi) over a prior on psi
                     every psi has a say, in proportion to how well it explains the data

    KnownHyperparameters   the reference: psi is given

The first two pick ONE psi and then act as if it were certain. Only the average
carries the uncertainty of psi into the posterior of t.

The prior of the average is flat in log psi over a HyperparameterRange. In words: every
order of magnitude is equally likely, within limits that we have to state. The limits
matter: with an unlimited range the average would not exist (see Sigma2Treatment in
unified_formulation/section32_core.py).

With an ESTIMATED gradient, average only over the lengthscales where the gradient can be
trusted: AverageOver(prior, keep=...), see step 3 and gradient_trust.py.

Noise that has been measured is not a separate treatment. It is a range with one value:
HyperparameterRange().with_known_noise(0.1). It works with all of them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from bias_likelihood import (
    BiasHyperparameters,
    HyperparameterRange,
    LikelihoodAtT,
    MaximumLikelihood,
)


class HyperparameterTreatment(ABC):
    """Turns log p(Y | t, psi) into J(t), up to a constant, for a list of candidates t."""

    name: str

    @abstractmethod
    def log_evidence(self, candidates: Sequence[LikelihoodAtT]) -> np.ndarray:
        """J at each candidate, shape (T,); (T, N) if each one holds N data sets."""


class KnownHyperparameters(HyperparameterTreatment):
    """psi is given."""

    name = "true hyperparameters"

    def __init__(self, psi: BiasHyperparameters):
        self.psi = psi

    def log_evidence(self, candidates):
        return np.array([likelihood(self.psi) for likelihood in candidates])


class RefitAtEachT(HyperparameterTreatment):
    """The best psi for each t. Also called the profile likelihood."""

    name = "refit at each t"

    def __init__(self, search: HyperparameterRange = HyperparameterRange()):
        self.search = search

    def log_evidence(self, candidates):
        return np.array([c.highest(self.search) for c in candidates])


class SharedEstimate(HyperparameterTreatment):
    """One psi for all t: the one that belongs to the best t."""

    name = "one shared estimate"

    def __init__(self, search: HyperparameterRange = HyperparameterRange()):
        self.search = search

    def estimate(self, candidates: Sequence[LikelihoodAtT]) -> list[BiasHyperparameters]:
        """psi_hat, one for each data set."""
        height = np.array([np.atleast_1d(c.highest(self.search)) for c in candidates])
        fit = MaximumLikelihood(self.search).fit
        return [fit(candidates[best].data_set(k)).psi
                for k, best in enumerate(np.argmax(height, axis=0))]

    def log_evidence(self, candidates):
        psi = self.estimate(candidates)
        J = np.array([[c.data_set(k)(p) for k, p in enumerate(psi)] for c in candidates])
        return J[:, 0] if candidates[0].residual.ndim == 1 else J


class AverageOver(HyperparameterTreatment):
    """The average over a prior that is flat in log psi on a range.

    keep: which lengthscales of the grid take part; None means all of them. Used to
    leave out those where an estimated gradient cannot be trusted (gradient_trust.py).
    """

    name = "average over them"

    def __init__(self, prior: HyperparameterRange = HyperparameterRange(),
                 keep: np.ndarray | None = None):
        self.prior = prior
        # trapezoidal rule: the first and last value of each axis count half
        ends = [np.where(np.isin(np.arange(n), (0, n - 1)) & (n > 1), 0.5, 1.0)
                for n in prior.size]
        w = ends[0][:, None, None] * ends[1][:, None] * ends[2]
        if keep is not None:
            w = w * np.asarray(keep, dtype=float)[:, None]
        self._w = w / w.sum()

    def log_evidence(self, candidates):
        return np.array([self.log_average(c.on_grid(self.prior)) for c in candidates])

    def log_average(self, surface: np.ndarray) -> np.ndarray:
        """The same from values already computed with on_grid(prior), shape (..., *size)."""
        top = surface.max(axis=(-3, -2, -1), keepdims=True)
        return top[..., 0, 0, 0] + np.log(
            np.sum(self._w * np.exp(surface - top), axis=(-3, -2, -1)))
