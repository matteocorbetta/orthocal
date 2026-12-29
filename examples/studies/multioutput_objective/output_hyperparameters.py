"""
Every output has its own bias size, lengthscale and noise
=========================================================

With one output there were three unknown hyperparameters psi = (sd, lengthscale, noise
sd), and we averaged over them on a grid of values (bias_hyperparameter_estimation/).
With q outputs there are 3 q. A grid with 15 values for each would need 15^(3q) points:
eleven million for 2 outputs, 10^14 for 4. Two ideas make it cheap again.

1. The outputs meet only in the pulls
-------------------------------------
Before we impose anything, the outputs are independent, and each depends on its own psi_j
only. The pull of output j on the parameters is a_j = <g_j, z_j>, p numbers. The summed
condition says a_1 + ... + a_q = 0. By Bayes' rule,

    p(Y | pulls cancel)  =  p(Y)  x  p(pulls cancel | Y) / p(pulls cancel).

In words: start with the K&O'H likelihood. Then multiply by how much MORE plausible "the
pulls cancel" has become after seeing the data. All three factors are easy:

    p(Y)                  =  product over j of p(Y_j | psi_j)          K&O'H, one by one
    p(pulls cancel | Y)   =  N( 0;  mu_1 + ... + mu_q,  V_1 + ... + V_q )
    p(pulls cancel)       =  N( 0;  0,                  H_1 + ... + H_q )

with  mu_j, V_j   mean and covariance of the pull a_j, given the data of output j
      H_j         covariance of the pull a_j before seeing any data.

So each output needs only its OWN grid of 3 numbers, with four things stored at each
point: log p(Y_j), mu_j, V_j, H_j. To combine outputs we add small p x p matrices. No
matrix of size n q is ever needed.

(The separate conditions, a_j = 0 for each j, fit in the same scheme: the correction is a
product over j as well, and the outputs do not meet at all.)

2. Average over combinations with samples
-----------------------------------------
What is left is an average over the combinations (psi_1, ..., psi_q). We draw S of them
from a guess, and give each a weight that corrects the guess (importance sampling):

    average  ~  1/S  sum_s  p(Y | psi_s) prior(psi_s) / guess(psi_s).

The guess must cover every combination that matters. At a good t it is enough to ask each
output what it believes by itself (K&O'H). At a wrong t it is not. The data then say
clearly that the pulls do NOT cancel, and one output has to give way: a larger noise, for
example, so that its data say less. So the guess is a mixture of q + 1 stories:

    story 0      nobody gives way: every output believes what it believes by itself
    story k      output k gives way first: its pull has to cancel those of the others.
                 Then the others adjust in turn to what is left (`sweeps` rounds)

Without the stories 1 to q, J at a wrong t can be wrong by hundreds of units (figure 2a).

The random numbers are the same for all t, so J(t) is a smooth curve and not a noisy one.
`effective_samples` tells how many combinations really count. If only a few do, do not
trust the result. (A large number is no proof: it cannot see a story that is missing.)

How far this goes, with 1024 combinations: for 2 outputs and 1 parameter J is right to
about 0.1. For up to 8 outputs and 4 parameters it is right to about 0.3 near the best t,
but only to 1 or 2 units at some wrong t, where J is already tens of units lower. More
combinations help.

    OutputOnGrid         one output, everything that does not depend on t
    OutputEvidence       log p(Y_j), mu_j, V_j, H_j on the grid, at one t
    MultiOutputTreatment    from these to J(t):
        OwnSets          each output has its own psi_j       (3 q unknowns)
        SharedSet        one psi for all, in scaled units    (3 unknowns)
        EveryPair        OwnSets without sampling, for 2 outputs: slow, to check it
    Combinations         the sampled combinations and their weights

Known hyperparameters are not a special case: they are a grid with one point.
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bias_hyperparameter_estimation"))

from bias_likelihood import BiasHyperparameters, HyperparameterRange  # noqa: E402

from multi_output_core import ConstraintRule, Pulls, log_density_at_zero  # noqa: E402

from section32_core import DiscreteMeasure, Kernel  # noqa: E402  isort: skip
from two_parameter_core import SquaredExponentialKernel  # noqa: E402  isort: skip

#: in units of the typical size of the output
DEFAULT_RANGE = HyperparameterRange(size=(16, 14, 14))


def known(psi: BiasHyperparameters) -> HyperparameterRange:
    """A grid with one point."""
    return HyperparameterRange(psi, psi, (1, 1, 1))


# =============================================================================
# 1. One output at a time
# =============================================================================
@dataclass(frozen=True)
class OutputEvidence:
    """What one output says at one t, at each of the M grid points, for N data sets."""

    log_likelihood: np.ndarray      # K&O'H, (N, M)
    pulls: Pulls                    # mean (N, M, p), covariance (M, p, p), prior (M, p, p)
    log_prior: np.ndarray           # weight of each grid point, (M,); they sum to 1


class OutputOnGrid:
    """One output: where it was measured, and the grid of its hyperparameters.

    As in BiasLikelihood, one decomposition per lengthscale serves all pairs of sds:
    K = sd^2 R + noise^2 I = Q diag(sd^2 d + noise^2) Q^T. Here it does not even depend on
    t, because the orthogonality enters later, through the pulls.
    """

    def __init__(self, X: np.ndarray, measure: DiscreteMeasure,
                 grid: HyperparameterRange = DEFAULT_RANGE):
        self.grid, self.w = grid, measure.w
        self._decompose(X, measure.xi, [SquaredExponentialKernel(1.0, v) for v in grid.axes[1]])

    def _decompose(self, X: np.ndarray, xi: np.ndarray, kernels: Sequence[Kernel]) -> None:
        """Everything that does not depend on t. One kernel, of size 1, per lengthscale."""
        sds, _, noises = self.grid.axes
        d, self._Q = np.linalg.eigh(np.array([r(X, X) for r in kernels]))
        self._R_Xxi = np.array([r(X, xi) for r in kernels])
        self._R_xixi = np.array([r(xi, xi) for r in kernels])
        # eigenvalues of K, [sd, lengthscale, noise, eigenvalue]
        k = sds[:, None, None, None] ** 2 * np.maximum(d, 0)[:, None] + noises[:, None] ** 2
        self._log_det = np.sum(np.log(2 * np.pi * k), axis=-1)
        #: 1 / k, as [lengthscale, (sd, noise), eigenvalue]
        self._inverse = np.swapaxes(1 / k, 0, 1).reshape(len(kernels), -1, len(X))

    @cached_property
    def log_prior(self) -> np.ndarray:
        """Flat in log psi. Trapezoidal rule: the ends of each axis count half."""
        ends = [np.where(np.isin(np.arange(n), (0, n - 1)) & (n > 1), 0.5, 1.0)
                for n in self.grid.size]
        w = (ends[0][:, None, None] * ends[1][:, None] * ends[2]).ravel()
        return np.log(w / w.sum())

    def at(self, residual: np.ndarray, g: np.ndarray) -> OutputEvidence:
        """residual   (Y_j - f_j(X, t)) / s_j for N data sets, shape (N, n)
        g          scaled gradient of output j on the points of mu, shape (m, p)"""
        A, p = self.w[:, None] * g, g.shape[1]
        h = np.swapaxes(self._Q, 1, 2) @ (self._R_Xxi @ A)          # Q^T h, [l, i, p]
        H = A.T @ (self._R_xixi @ A)                                 # [l, p, p]
        u = np.swapaxes(residual @ self._Q, 1, 2)                     # e^T Q, [l, i, N]
        sd2 = self.grid.axes[0][:, None, None] ** 2
        N, M = len(residual), len(self.log_prior)
        value = -0.5 * (self._over_eigenvalues(u**2) + self._log_det[..., None])
        mean = sd2[..., None] * self._over_eigenvalues(
            (u[:, :, :, None] * h[:, :, None, :]).reshape(*u.shape[:2], -1))
        value, mean = value.reshape(M, N).T, mean.reshape(M, N, p).swapaxes(0, 1)
        prior = np.broadcast_to(sd2[..., None, None] * H[None, :, None],
                                (*self.grid.size, p, p))
        hh = (h[:, :, :, None] * h[:, :, None, :]).reshape(*h.shape[:2], -1)
        covariance = prior - (sd2[..., None] ** 2 * self._over_eigenvalues(hh)
                              ).reshape(prior.shape)
        return OutputEvidence(value, Pulls(
            mean, covariance.reshape(M, p, p), prior.reshape(M, p, p)), self.log_prior)

    def _over_eigenvalues(self, v: np.ndarray) -> np.ndarray:
        """sum_i v[l, i, :] / k_i at every grid point: [sd, lengthscale, noise, :]."""
        a, l, c = self.grid.size
        return np.swapaxes((self._inverse @ v).reshape(l, a, c, -1), 0, 1)


# =============================================================================
# 2. All outputs together: from psi to J(t)
# =============================================================================
class MultiOutputTreatment(ABC):
    """Gets rid of the hyperparameters of all outputs."""

    name: str

    @abstractmethod
    def log_evidence(self, outputs: Sequence[OutputEvidence], rule: ConstraintRule
                     ) -> np.ndarray:
        """J at one t, for each of the N data sets."""


class SharedSet(MultiOutputTreatment):
    """The same psi for every output, in scaled units. A plain sum over one grid.

    All outputs must have been given the same grid.
    """

    name = "one set for all"

    def log_evidence(self, outputs, rule):
        total = sum(o.log_likelihood for o in outputs) + outputs[0].log_prior
        return logsumexp(total + rule.log_correction([o.pulls for o in outputs]), axis=1)


@dataclass(frozen=True)
class Combinations:
    """S combinations (psi_1, ..., psi_q) for each of N data sets, with their weights."""

    log_weights: np.ndarray         # (N, S)
    pick: np.ndarray                # grid point of each output, (N, S, q)

    def only(self, allowed: np.ndarray) -> Combinations:
        """Leave out the combinations that are not allowed, (N, S) of True and False."""
        return Combinations(np.where(allowed, self.log_weights, -np.inf), self.pick)

    def share(self, which: np.ndarray) -> np.ndarray:
        """Total probability of some of the combinations, for each data set."""
        return np.exp(logsumexp(np.where(which, self.log_weights, -np.inf), axis=1)
                      - logsumexp(self.log_weights, axis=1))

    @property
    def log_average(self) -> np.ndarray:
        return logsumexp(self.log_weights, axis=1) - np.log(self.log_weights.shape[1])

    @property
    def effective_samples(self) -> np.ndarray:
        """How many combinations carry the result, for each data set."""
        w = self.log_weights
        return np.exp(2 * logsumexp(w, axis=1) - logsumexp(2 * w, axis=1))

    def typical(self, grids: Sequence[HyperparameterRange]) -> np.ndarray:
        """Typical psi of each output given the data (average of the logs), (N, q, 3)."""
        w = np.exp(self.log_weights - logsumexp(self.log_weights, axis=1, keepdims=True))
        points = [np.log(np.stack(np.meshgrid(*g.axes, indexing="ij"), axis=-1)).reshape(-1, 3)
                  for g in grids]
        return np.exp(np.stack([np.einsum("Ns,Nsk->Nk", w, v[self.pick[..., j]])
                                for j, v in enumerate(points)], axis=1))


class OwnSets(MultiOutputTreatment):
    """Each output has its own psi_j.

    sweeps   rounds of adjustment in the stories 1 to q. 1: only the output that gives way
             changes, enough for 2 outputs and 1 parameter. 0: no such stories (bad idea).
    """

    name = "each its own"

    def __init__(self, samples: int = 1024, sweeps: int = 2, seed: int = 0):
        self.samples, self.sweeps, self.seed = samples, sweeps, seed
        self._draws: dict[int, np.ndarray] = {}

    def _uniform(self, dimension: int) -> np.ndarray:
        """S points in the unit cube, evenly spread, and the same at every t."""
        if dimension not in self._draws:
            self._draws[dimension] = qmc.Sobol(dimension, rng=self.seed).random(self.samples)
        return self._draws[dimension]

    def log_evidence(self, outputs, rule):
        if rule.couples_outputs:
            return self.combinations(outputs, rule).log_average
        return sum(logsumexp(o.log_likelihood + o.log_prior      # each output alone: exact
                             + rule.log_correction([o.pulls]), axis=1) for o in outputs)

    def combinations(self, outputs: Sequence[OutputEvidence], rule: ConstraintRule
                     ) -> Combinations:
        """Draw from the guess, and weight. For the summed rule."""
        N, relevant = len(outputs[0].log_likelihood), [rule.relevant(o.pulls) for o in outputs]
        log_w, pick = np.empty((N, self.samples)), np.empty((N, self.samples, len(outputs)), int)
        for n in range(N):
            pick[n], log_guess = self._draw(self._stories(outputs, relevant, n))
            log_w[n] = -log_guess + sum((o.log_likelihood[n] + o.log_prior)[pick[n, :, j]]
                                        for j, o in enumerate(outputs))
        rows = np.arange(N)[:, None]
        log_w += rule.log_correction([o.pulls.at(rows, pick[..., j])
                                      for j, o in enumerate(outputs)])
        return Combinations(log_w, pick)

    def _stories(self, outputs: Sequence[OutputEvidence], pulls: Sequence[Pulls], n: int
                 ) -> list[list[np.ndarray]]:
        """The q + 1 stories for data set n. Each one gives, for every output, a
        probability for each of its grid points."""
        q = len(outputs)
        plain = [o.log_likelihood[n] + o.log_prior for o in outputs]
        belief = [np.exp(v - logsumexp(v)) for v in plain]
        pull = [self._pull(b, own, n) for b, own in zip(belief, pulls)]
        stories = [belief]
        for k in range(q if self.sweeps else 0):
            b, a = list(belief), list(pull)
            turns = [k] if self.sweeps == 1 else [(k + i) % q for i in range(q)] * self.sweeps
            for j in turns:                     # output j has to cancel the pulls of the rest
                rest = [a[i] for i in range(q) if i != j]
                C = pulls[j].covariance + sum(cov for _, cov in rest)
                gap = pulls[j].mean[n] + sum(mean for mean, _ in rest)
                v = plain[j] + log_density_at_zero(gap, C)
                b[j] = np.exp(v - logsumexp(v))
                a[j] = self._pull(b[j], pulls[j], n)
            stories.append(b)
        return stories

    @staticmethod
    def _pull(belief: np.ndarray, pulls: Pulls, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Mean and covariance of the pull of one output, with psi averaged out."""
        mean = belief @ pulls.mean[n]
        d = pulls.mean[n] - mean
        return mean, np.einsum("m,mpr->pr", belief, pulls.covariance) + (belief[:, None] * d).T @ d

    def _draw(self, stories: list[list[np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
        """S combinations (S, q), and the log-probability of each under the mixture."""
        q = len(stories[0])
        U = self._uniform(q + 1)
        chosen = np.minimum((U[:, q] * len(stories)).astype(int), len(stories) - 1)
        pick = np.empty((self.samples, q), int)
        for i, story in enumerate(stories):
            mine = chosen == i
            for j, probability in enumerate(story):
                c = np.cumsum(probability)
                pick[mine, j] = np.searchsorted(c, U[mine, j] * c[-1])
        guess = np.mean([np.prod([v[pick[:, j]] for j, v in enumerate(story)], axis=0)
                         for story in stories], axis=0)
        return pick, np.log(guess)


class EveryPair(MultiOutputTreatment):
    """OwnSets for 2 outputs and 1 parameter, summed over ALL pairs of grid points: millions
    of them. No sampling, so this is the reference."""

    name = "every pair"

    def log_evidence(self, outputs, rule):
        first, second = outputs

        def table(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return a.reshape(-1, 1) + b.reshape(1, -1)

        V, H = (table(a, b) for a, b in ((first.pulls.covariance, second.pulls.covariance),
                                         (first.pulls.prior, second.pulls.prior)))
        gain = 0.5 * np.log(H / V) + table(first.log_prior, second.log_prior)
        return np.array([logsumexp(gain - 0.5 * table(m1, m2) ** 2 / V + table(v1, v2))
                         for m1, m2, v1, v2 in zip(first.pulls.mean, second.pulls.mean,
                                                   first.log_likelihood, second.log_likelihood)])
