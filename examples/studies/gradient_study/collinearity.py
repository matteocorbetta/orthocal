"""
Which parameters are redundant? A diagnostic that needs no exact gradient
=========================================================================

Two parameters are collinear when they do the same thing to the output: you
can move one, compensate with the other, and nothing changes. In general there
may be a DIRECTION in parameter space, a mix of several parameters, along which
the output does not move. This module looks for such directions.

It only uses what is available in a real problem: a GradientProvider, normally
the GP emulator fitted to the runs a BO makes anyway.

The effect of a direction
-------------------------
Move the parameters along a direction v. To first order the output changes by
G v, a curve over x. Its average squared size is

    effect(v) = v^T M v,        M = average over t of  G^T diag(w) G.

First each parameter is rescaled so that its own effect is 1 (except very weak
ones: see SMALLEST_SIZE). Then M is the
matrix of the correlations rho between gradients, and its eigenvectors are the
directions to look at. The smallest eigenvalue is the effect of the weakest
direction: 0 means redundant, 1 means as strong as a typical parameter. Two
parameters with correlation rho give 1 - rho.

Looking at pairs of rho is not enough: see the hidden triple of step 3.

Signal and noise
----------------
We only have an estimate of G, with an error. The error has an effect of its
own, so an estimated eigenvalue is never exactly 0. The GP knows how large its
error is (gram_error), so for each direction we can split

    effect = signal + noise,    signal = v^T M_estimated v,
                                noise  = v^T M_error v,

and give one of THREE verdicts:

    redundant   effect < tolerance: even counting the possible error, moving
                along v does next to nothing;
    active      signal > 4 * noise: an effect more than twice its error bar;
    undecided   neither: the runs so far cannot tell.

"Undecided" is the important one. A method with only two answers would have to
guess, and would drop good parameters whenever the emulator is poor.

The probe
---------
Certainty about a direction takes many runs, because the emulator must learn f
everywhere. But the emulator names the right SUSPECT much earlier, and a
suspect is cheap to check: run the real model at a few pairs of points along
it and see if the output moves. That is DirectionProbe: 2 runs per pair.

Its two answers are not equally strong. "Redundant" was seen on the real model
(at the centres tried). "Active" only says that THIS direction matters: if the
emulator is still poor, the suspect may be slightly off, and the truly redundant
direction next to it is missed. That mistake is the safe one (nothing is
dropped), and it disappears when the check is repeated with more runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from gradient_core import GradientProvider, ParameterBox, Simulator


class Verdict(Enum):
    REDUNDANT = "redundant"
    UNDECIDED = "undecided"
    ACTIVE = "active"


@dataclass(frozen=True)
class Direction:
    """One direction in parameter space and what moving along it does."""

    #: How much each parameter moves, as a fraction of its range, for a step
    #: of size 1 in the rescaled parameters.
    move: np.ndarray
    signal: float
    noise: float
    verdict: Verdict

    @property
    def effect(self) -> float:
        return self.signal + self.noise

    def describe(self, names: list[str], smallest: float = 0.15) -> str:
        """For example "+1.00 t1  -0.98 t2": move t1 up and t2 down together.

        Scaled so that the largest move is 1; moves below `smallest` are left out.
        """
        m = self.move / self.move[np.argmax(np.abs(self.move))]
        return "  ".join(f"{v:+.2f} {name}" for v, name in zip(m, names) if abs(v) >= smallest)


@dataclass(frozen=True)
class CollinearityReport:
    """The answer of the diagnostic. Directions go from weakest to strongest."""

    correlation: np.ndarray         # rho between the estimated gradients, (p, p)
    directions: tuple[Direction, ...]
    error_known: bool               # False: noise was taken as 0, so do not trust "active"

    @property
    def weakest(self) -> Direction:
        return self.directions[0]

    @property
    def effect_matrix(self) -> np.ndarray:
        """M, shape (p, p): moving by du (fractions of each range) changes the output
        by du^T M du, mean square, the expected error of the gradient included."""
        inverse = np.linalg.inv(np.column_stack([d.move for d in self.directions]))
        return inverse.T @ np.diag([d.effect for d in self.directions]) @ inverse

    def count(self, verdict: Verdict) -> int:
        return sum(d.verdict is verdict for d in self.directions)

    def largest_pair(self) -> tuple[int, int, float]:
        """(j, k, rho) for the most correlated pair of parameters."""
        off = np.abs(np.triu(self.correlation, k=1))
        j, k = np.unravel_index(np.argmax(off), off.shape)
        return int(j), int(k), float(self.correlation[j, k])


class CollinearityDiagnostic:
    """Looks for redundant directions with an estimated gradient.

    tolerance   effect below which a direction counts as redundant. 0.01 means:
                moving along it changes the output 10 times less than moving a
                typical parameter (the effect is a square). For a pair, that is
                a correlation above 0.99.
    """

    #: Parameters weaker than this fraction of the strongest one are not scaled
    #: all the way up to 1: for a parameter that does nothing, that would only
    #: magnify noise. It then shows up as a weak direction of its own. With
    #: tolerance 0.01, a parameter is redundant by itself when it moves the
    #: output about 100 times less than the strongest one.
    SMALLEST_SIZE = 0.1
    #: "active" needs an effect of at least this many error bars.
    ERROR_BARS = 2.0

    def __init__(self, provider: GradientProvider, x: np.ndarray, w: np.ndarray,
                 box: ParameterBox, tolerance: float = 0.01):
        self.provider = provider
        self.x, self.w = x, w
        self.box = box
        self.tolerance = tolerance

    def examine(self, T: np.ndarray) -> CollinearityReport:
        """Diagnose over the parameter values in the rows of T.

        Values spread over Theta: is a direction redundant EVERYWHERE?
        A single value, or values near the optimum: is it redundant THERE?
        Collinearity can depend on t, so the two answers may differ.
        """
        T = np.atleast_2d(T)
        M = np.zeros((self.box.p, self.box.p))
        E, error_known = np.zeros_like(M), True
        to_range = np.outer(self.box.width, self.box.width)     # units: fractions of the range
        for t in T:
            G = self.provider.gradient(self.x, t)
            M += G.T @ (self.w[:, None] * G) * to_range / len(T)
            error = self.provider.gram_error(self.x, self.w, t)
            if error is None:
                error_known = False
            else:
                E += error * to_range / len(T)

        size = np.sqrt(np.diag(M + E))
        size = np.maximum(size, self.SMALLEST_SIZE * size.max())
        M, E = M / np.outer(size, size), E / np.outer(size, size)
        _, V = np.linalg.eigh(M + E)                            # weakest first
        directions = tuple(self._judge(v, M, E, size) for v in V.T)

        own = np.sqrt(np.maximum(np.diag(M), 1e-300))
        return CollinearityReport(M / np.outer(own, own), directions, error_known)

    def _judge(self, v: np.ndarray, M: np.ndarray, E: np.ndarray, size: np.ndarray
               ) -> Direction:
        signal, noise = float(v @ M @ v), max(float(v @ E @ v), 0.0)
        if signal + noise < self.tolerance:
            verdict = Verdict.REDUNDANT
        elif signal > self.ERROR_BARS**2 * noise:
            verdict = Verdict.ACTIVE
        else:
            verdict = Verdict.UNDECIDED
        return Direction(v / size, signal, noise, verdict)


class DirectionProbe:
    """Settles an undecided direction with a few runs of the real model.

    At each centre t it runs the model at t - step and t + step along the
    direction, and measures how much the output changed. The result is on the
    same scale as Direction.effect. Cost: 2 runs per centre.

    The step is large (10% of the range for the parameter that moves most):
    a direction that matters should show up clearly above the solver noise.
    Use several centres, so that one lucky t does not decide.
    """

    def __init__(self, simulator: Simulator, x: np.ndarray, w: np.ndarray,
                 rel_step: float = 0.1):
        self.simulator = simulator
        self.x, self.w = x, w
        self.rel_step = rel_step

    def endpoints(self, direction: Direction, t: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray, float]:
        """(t_minus, t_plus, step length), with t moved inside Theta if needed."""
        box = self.simulator.box
        h = self.rel_step / np.max(np.abs(direction.move))
        half = h * direction.move * box.width
        t = np.clip(t, box.low + np.abs(half), box.high - np.abs(half))
        return t - half, t + half, 2 * h

    def measure(self, direction: Direction, centres: np.ndarray) -> float:
        """Average over the centres of |change of the output|^2 / step^2."""
        effects = []
        for t in np.atleast_2d(centres):
            minus, plus, step = self.endpoints(direction, t)
            change = self.simulator.f(self.x, plus) - self.simulator.f(self.x, minus)
            effects.append(float(self.w @ change**2) / step**2)
        return float(np.mean(effects))

    def verdict(self, direction: Direction, centres: np.ndarray, tolerance: float) -> Verdict:
        """Keeps a clear verdict; replaces "undecided" with what the runs say."""
        if direction.verdict is not Verdict.UNDECIDED:
            return direction.verdict
        redundant = self.measure(direction, centres) < tolerance
        return Verdict.REDUNDANT if redundant else Verdict.ACTIVE

    def count_redundant(self, report: CollinearityReport, centres: np.ndarray,
                        tolerance: float) -> int:
        """How many of the weakest directions are redundant. Goes from the weakest
        up, and stops at the first one that matters."""
        for n, direction in enumerate(report.directions):
            if self.verdict(direction, centres, tolerance) is not Verdict.REDUNDANT:
                return n
        return len(report.directions)
