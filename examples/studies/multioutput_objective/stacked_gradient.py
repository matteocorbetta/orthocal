"""
Estimated gradients for q outputs
=================================

gradient_study/ built several tools for one output and an estimated gradient:

    CollinearityDiagnostic   is there a direction of t along which the output does not move?
    DirectionProbe           check a suspect with a few model runs
    DropRedundant            do not impose the condition along such a direction
    Constraints.eta          warning light: error of a condition / size of the condition

None of them has to change for q outputs. They only see "a curve that depends on t", and
the q scaled outputs, one after the other, ARE one long curve (multi_output_core.py). All
the quantities they compute are averages over that curve, so the outputs simply add up:

    effect of a direction v      |G v|^2     =  |G_1 v|^2 + ... + |G_q v|^2
    size of the conditions       H           =  H_1 + ... + H_q
    error of the conditions      D           =  D_1 + ... + D_q

Two consequences, both good news:

1. A direction is redundant only if NO output moves along it. One output that reacts is
   enough. What one output cannot see, another one may.

2. The summed conditions are never less reliable than those of the worst output:

       eta^2  =  max over v of  (v.D_1 v + ... + v.D_q v) / (v.H_1 v + ... + v.H_q v)
              <=  the largest eta_j^2.

   A ratio of sums lies between the smallest and the largest of the single ratios.

The emulator: one GP per output, all fitted to the same runs. Each output can then have its
own smoothness and its own important parameters. Their errors are taken as independent.

    StackedModel          the model as one long curve, for the tools of gradient_study/
    PerOutputEmulator     one GP per output; behind the usual GradientProvider interface
    constraints_at()      H, D, and so eta: for the sum, or for one output

In this module "x" is a row number of the long curve: 0, 1, ..., m q - 1.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gradient_study"))

from constraint_regularizer import Constraints  # noqa: E402
from gradient_core import (  # noqa: E402
    GPEmulator,
    GPEmulatorGradient,
    GradientProvider,
    ParameterBox,
    Simulator,
)

from multi_output_core import (  # noqa: E402
    MultiOutputModel,
    OutputScales,
    StackedBiasPrior,
    stack,
)

from section32_core import DiscreteMeasure  # noqa: E402  isort: skip


class StackedModel(Simulator):
    """The q scaled outputs on the points of mu, as one curve with m q points."""

    def __init__(self, model: MultiOutputModel, scales: OutputScales, measure: DiscreteMeasure,
                 box: ParameterBox):
        self.model, self.scales, self.measure, self.box = model, scales, measure, box
        self.rows = np.arange(len(measure.xi) * model.q)
        #: weights of the long curve
        self.w = np.tile(measure.w, model.q)

    def f(self, x, t):
        return stack(self.scales.scaled(self.model.f(self.measure.xi, t)))[x]


class PerOutputEmulator(GradientProvider):
    """One GP emulator per output, fitted to the same model runs."""

    name = "one GP per output"

    def __init__(self, box: ParameterBox, T: np.ndarray, F: np.ndarray, q: int):
        """T   runs, shape (N, p).   F   long output curves, shape (N, m q)."""
        self.q, self.m = q, F.shape[1] // q
        grid = np.arange(self.m)
        self.outputs = [GPEmulatorGradient(GPEmulator(box, grid).add_runs(T, part))
                        for part in np.split(F, q, axis=1)]

    @classmethod
    def from_runs(cls, simulator: Simulator, rows: np.ndarray, T: np.ndarray, q: int
                  ) -> PerOutputEmulator:
        """Run the model at every row of T. One run gives all the outputs."""
        return cls(simulator.box, T, np.array([simulator.f(rows, t) for t in T]), q)

    def gradient(self, x, t):
        return np.vstack([o.emulator.gradient(t) for o in self.outputs])[x]

    def curves(self, t: np.ndarray) -> np.ndarray:
        """The scaled gradient as (m, q, p), for MultiOutputLikelihood."""
        return np.stack([o.emulator.gradient(t) for o in self.outputs], axis=1)

    def expected_error(self, x, A, t):
        """E[Delta^T A Delta]. The errors of two outputs are independent, so only the
        blocks of A on the diagonal count."""
        full = np.zeros((self.m * self.q,) * 2)
        full[np.ix_(x, x)] = A
        grid = np.arange(self.m)
        return sum(o.expected_error(grid, full[self._block(j), self._block(j)], t)
                   for j, o in enumerate(self.outputs))

    def _block(self, j: int) -> slice:
        return slice(j * self.m, (j + 1) * self.m)


def constraints_at(G: np.ndarray, prior: StackedBiasPrior, outputs: Sequence[int],
                   true_gradient: np.ndarray | None = None,
                   provider: PerOutputEmulator | None = None, t: np.ndarray | None = None
                   ) -> Constraints:
    """The summed conditions of some of the outputs: their size, and their error.

    G         gradient of the long curve, shape (m q, p)
    outputs   which ones take part: [0, 1] for the sum of two, [0] for the first alone
    The error comes from the true gradient (a toy's privilege), or from what the provider
    expects at t.
    """
    xi, w = prior.measure.xi, prior.measure.w
    q = len(prior.kernels)
    W = np.tile(w, q) * np.repeat(np.isin(np.arange(q), outputs), len(w))
    WRW = W[:, None] * prior.base(xi, xi) * W
    if true_gradient is not None:
        Delta = G - true_gradient
        error = Delta.T @ WRW @ Delta
        H = true_gradient.T @ WRW @ true_gradient
        return Constraints(true_gradient.T @ (W[:, None] * true_gradient), H, error)
    error = provider.expected_error(np.arange(len(W)), WRW, t) if provider else None
    return Constraints(G.T @ (W[:, None] * G), G.T @ WRW @ G, error)
