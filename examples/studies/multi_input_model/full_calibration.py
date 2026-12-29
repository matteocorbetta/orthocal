"""
The complete calibration, for one data set
==========================================

The same two stages as bias_prediction.py, now for any number of outputs q, parameters p and
inputs d, and with any gradient:

1. theta. For each sample of t: the evidence of every output on the grid of its own
   hyperparameters, tied together by the summed condition
   (multioutput_objective/output_hyperparameters.py). The result is J(t), and a weight for
   each sample.
2. The bias at unseen x. Draw t and the hyperparameters of every output from the posterior,
   do GP regression with the conditioned kernel of the STACKED bias, and average. The outputs
   are predicted together, because the condition ties them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from bias_prediction import Prediction
from input_hyperparameters import InputRange, InputsOnGrid
from multi_input_core import KernelPerInput

from multi_output_core import StackedBiasPrior, SummedConstraint, stack  # isort: skip
from output_hyperparameters import Combinations, OwnSets  # isort: skip
from phase_toy import EmulatedToy  # isort: skip


@dataclass(frozen=True)
class Hyperparameters:
    """Of one output, in scaled units."""

    sd: float
    lengthscales: np.ndarray            # one per input
    noise_sd: float


class FullCalibration:
    """Posterior weights of the samples of t, for one data set.

    gradient     t -> scaled gradient at the measured points, (n, q, p), from any source
    rule         which directions of t to impose
    T, log_q     samples of t, and the log-density they were drawn from
    """

    AVERAGE = OwnSets(1024, sweeps=1)

    def __init__(self, toy: EmulatedToy, grids: Sequence[InputRange], Y: np.ndarray,
                 gradient: Callable[[np.ndarray], np.ndarray], rule: SummedConstraint,
                 T: np.ndarray, log_q: np.ndarray, outputs: Sequence[InputsOnGrid] | None = None):
        self.toy, self.grids, self.Y, self.rule, self.T = toy, grids, Y, rule, T
        self.gradient = gradient
        self.outputs = outputs or [InputsOnGrid(toy.X, toy.measure, g) for g in grids]
        self._combinations = [self._at(t) for t in T]
        J = np.array([c.log_average[0] for c in self._combinations])
        w = np.exp(J - log_q - np.max(J - log_q))
        self.weights = w / w.sum()

    def _at(self, t: np.ndarray) -> Combinations:
        e, G = self.toy.scaled_residual(self.Y, t), self.gradient(t)
        return self.AVERAGE.combinations(
            [o.at(e[:, :, j], G[:, j]) for j, o in enumerate(self.outputs)], self.rule)

    def interval(self, direction: np.ndarray, level: float = 0.9) -> tuple[float, float]:
        """Central interval of t . direction."""
        v = self.T @ direction
        order = np.argsort(v)
        below = np.cumsum(self.weights[order]) - 0.5 * self.weights[order]
        return tuple(np.interp([(1 - level) / 2, (1 + level) / 2], below, v[order]))

    def draw(self, size: int = 60, seed: int = 0) -> list[tuple[np.ndarray, list[Hyperparameters]]]:
        """Draws from the posterior: t, and the hyperparameters of every output."""
        rng, result = np.random.default_rng(seed), []
        for i in rng.choice(len(self.T), size, p=self.weights):
            c = self._combinations[i]
            w = np.exp(c.log_weights[0] - c.log_weights[0].max())
            pick = c.pick[0][rng.choice(len(w), p=w / w.sum())]
            psi = [g.unpack(k) for g, k in zip(self.grids, pick)]
            result.append((self.T[i], [
                Hyperparameters(sd, g.lengthscales.vectors[v], noise)
                for g, (sd, v, noise) in zip(self.grids, psi)]))
        return result

    def predict_bias(self, x: np.ndarray, draws: int = 60, seed: int = 0) -> Prediction:
        """The bias of every output at x: mean and sd of shape (len(x), q)."""
        toy, n, q = self.toy, len(self.toy.X), self.toy.model.q
        both = np.vstack([toy.X, x])
        known = (np.arange(len(both) * q) % len(both)) < n          # which rows are measured
        mean, variance = [], []
        for t, psi in self.draw(draws, seed):
            kernels = [KernelPerInput(h.sd, h.lengthscales) for h in psi]
            C = StackedBiasPrior(kernels, self.rule, toy.measure).covariance(
                both, self.gradient(t))
            noise = np.repeat([h.noise_sd**2 for h in psi], n)
            weights = np.linalg.solve(C[np.ix_(known, known)] + np.diag(noise),
                                      C[np.ix_(known, ~known)])
            mean.append(stack(toy.scaled_residual(self.Y, t)[0]) @ weights)
            variance.append(np.diag(C)[~known] - np.sum(weights * C[np.ix_(known, ~known)],
                                                        axis=0))
        sd = np.sqrt(np.maximum(np.mean(variance, axis=0), 0) + np.var(mean, axis=0))
        return Prediction(*(v.reshape(q, -1).T for v in (np.mean(mean, axis=0), sd)))
