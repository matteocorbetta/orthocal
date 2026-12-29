"""
Search in better coordinates: remove redundant directions, whiten the rest
==========================================================================

Step 6 finds directions in parameter space along which the output does not
change. Step 7 stops imposing a constraint along them. But the search, and the
emulator, still work in all p parameters. This module changes the coordinates
they work in:

    t   the model's parameters, p of them, in the box Theta
    s   the search coordinates, m <= p of them:    s = S (t - centre)

    IdentityTransform   s = t (centred). Nothing changes.
    RemoveRedundant     one coordinate less for each redundant direction
    Whitening           the same, then rescale and mix the others until all of
                        them have the same effect and no correlation

Removing a direction, in words
------------------------------
Suppose the output does not change when t moves along v = (-0.7, -0.7, 1). Take
any t and slide it along v until t_3 is back at its central value. The output is
the same, and t_1, t_2 have absorbed what t_3 was doing:

    s_1 = t_1 + 0.7 t_3,        s_2 = t_2 + 0.7 t_3.

Two numbers instead of three, and still in the units of the parameters. Runs that
looked far apart in t can turn out to be close in s, so the runs we ALREADY have
teach the emulator more.

This is not the same as fixing t_3 and forgetting it. With t_3 fixed, t_1 + 0.7 t_3
could only move by the range of t_1; in Theta it can move further. So to run the
model at some s, we look for a t inside Theta on the line that belongs to s, and
use t_3 as well if we have to (to_model).

Whitening
---------
Let M be the effect matrix of step 6: moving by ds changes the output by
ds^T M ds (mean square). With s = M^(1/2) t this becomes |ds|^2: every direction
matters equally, and long thin valleys become round. Among all the coordinates
with this property, M^(1/2) is the one closest to the original parameters.

Whitening changes NOTHING in the constraints: they depend only on the space of
the gradients, and a change of coordinates does not touch it. It can only help
the emulators (of f, or of the objective J).

The price: the box
------------------
Theta is a box in t. In s it becomes a slanted shape. BO packages want a box, so
`box` is the smallest one that contains the shape, and `feasible(s)` tells whether
a point of it corresponds to any t in Theta. The search must reject the others.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.linalg import qr
from scipy.optimize import linprog

from collinearity import CollinearityReport
from gradient_core import GPEmulator, GPEmulatorGradient, GradientProvider, ParameterBox, Simulator


class ParameterTransform(ABC):
    """A linear change of coordinates between the model (t) and the search (s).

    A subclass provides three matrices, in the units of t:
        S     (m, p)   s = S (t - centre)
        A     (p, m)   one t for each s:  t = centre + A s          (S A = identity)
        null  (p, r)   directions that s ignores                     (S null = 0)
    """

    name: str

    def __init__(self, model_box: ParameterBox):
        self.model_box = model_box
        self.centre = 0.5 * (model_box.low + model_box.high)
        self.S, self.A, self.null = self._matrices()
        reach = np.abs(self.S) @ (0.5 * model_box.width)
        #: the smallest box that contains every s
        self.box = ParameterBox(-reach, reach)

    @abstractmethod
    def _matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """S, A and null."""

    @property
    def m(self) -> int:
        """Number of search coordinates."""
        return len(self.S)

    def to_search(self, T: np.ndarray) -> np.ndarray:
        """s for one t, shape (p,), or for several, one per row."""
        return (np.asarray(T, dtype=float) - self.centre) @ self.S.T

    def _slide(self, s: np.ndarray) -> np.ndarray | None:
        """How far to move along the null directions to be inside Theta: as little
        as possible. None: no t in Theta belongs to this s."""
        low = self.model_box.low - self.centre - self.A @ s
        high = self.model_box.high - self.centre - self.A @ s
        slack = 1e-9 * self.model_box.width
        r = self.null.shape[1]
        if np.all(low <= slack) and np.all(high >= -slack):
            return np.zeros(r)
        if r == 0:
            return None
        if r == 1:                              # an interval for the only unknown
            v = self.null[:, 0]
            moving = np.abs(v) > 1e-12 * np.abs(v).max()
            if np.any(low[~moving] > slack[~moving]) or np.any(high[~moving] < -slack[~moving]):
                return None
            ends = np.sort([low[moving] / v[moving], high[moving] / v[moving]], axis=0)
            first, last = ends[0].max(), ends[1].min()
            return np.array([np.clip(0.0, first, last)]) if first <= last + 1e-9 else None
        # several unknowns c: smallest sum |c| with low <= null c <= high; c = a - b, a, b >= 0
        N = np.hstack([self.null, -self.null])
        answer = linprog(np.ones(2 * r), np.vstack([N, -N]), np.append(high + slack, slack - low))
        return answer.x[:r] - answer.x[r:] if answer.success else None

    def feasible(self, s: np.ndarray) -> bool:
        """Does any t in Theta correspond to this s?"""
        return self._slide(np.asarray(s, dtype=float)) is not None

    def to_model(self, s: np.ndarray) -> np.ndarray:
        """A t inside Theta where the model gives the output that belongs to s."""
        s = np.asarray(s, dtype=float)
        slide = self._slide(s)
        if slide is None:
            raise ValueError("no parameter vector in the box corresponds to this s: "
                             "check feasible(s) first")
        t = self.centre + self.A @ s + self.null @ slide
        return np.clip(t, self.model_box.low, self.model_box.high)      # rounding only


class IdentityTransform(ParameterTransform):
    """Search in the model's own parameters."""

    name = "original parameters"

    def _matrices(self):
        p = self.model_box.p
        return np.eye(p), np.eye(p), np.zeros((p, 0))


class RemoveRedundant(ParameterTransform):
    """Take the redundant directions out; the other parameters keep their units.

    For each redundant direction, the parameter that takes the largest part in it
    is absorbed by the others.
    """

    name = "redundant directions removed"

    def __init__(self, report: CollinearityReport, n_redundant: int, model_box: ParameterBox):
        self.report, self.n_redundant = report, n_redundant
        super().__init__(model_box)

    def _matrices(self):
        p, r, width = self.model_box.p, self.n_redundant, self.model_box.width
        if r == 0:
            self.absorbed = np.array([], dtype=int)
            return np.eye(p), np.eye(p), np.zeros((p, 0))
        if r >= p:
            raise ValueError("at least one direction must remain")
        moves = np.column_stack([d.move for d in self.report.directions[:r]])   # range = 1
        order = qr(moves.T, mode="r", pivoting=True)[-1]
        #: the parameters that disappear from the search
        self.absorbed = np.sort(order[:r])
        kept = np.setdiff1d(np.arange(p), self.absorbed)
        null = moves * width[:, None]
        null = null @ np.linalg.inv(null[self.absorbed])        # moves each absorbed t_j by 1
        A = np.eye(p)[:, kept]
        S = A.T.copy()
        S[:, self.absorbed] = -null[kept]
        return S, A, null


class Whitening(RemoveRedundant):
    """Remove the redundant directions, then give all the others the same effect."""

    name = "removed and whitened"

    def _matrices(self):
        S, A, null = super()._matrices()
        # effect matrix of the coordinates that are left, from the diagnostic
        in_range = A / self.model_box.width[:, None]
        M = in_range.T @ self.report.effect_matrix @ in_range
        lam, V = np.linalg.eigh(M)
        lam = np.maximum(lam, 1e-12 * lam[-1])
        return (V * np.sqrt(lam)) @ V.T @ S, A @ (V / np.sqrt(lam)) @ V.T, null


# =============================================================================
# The transform as a plug: simulators and gradients in the new coordinates
# =============================================================================
class TransformedSimulator(Simulator):
    """The same model, asked for in the search coordinates: f(x, s) = f(x, t(s)).

    Everything that works on a Simulator (finite differences, emulators, a BO)
    can be pointed at this one.
    """

    def __init__(self, simulator: Simulator, transform: ParameterTransform):
        self.simulator, self.transform = simulator, transform
        self.box = transform.box

    def f(self, x, t):
        return self.simulator.f(x, self.transform.to_model(t))


class TransformedGradient(GradientProvider):
    """A gradient learned in s, given back in t by the chain rule:

        df/dt = (df/ds) S.

    Along a redundant direction it is exactly zero, by construction. So it must be
    used with a regularizer that skips those directions (DropRedundant).
    """

    def __init__(self, provider: GradientProvider, transform: ParameterTransform):
        self.provider, self.transform = provider, transform
        self.name = f"{provider.name}, {transform.name}"

    @classmethod
    def from_runs(cls, T: np.ndarray, F: np.ndarray, x: np.ndarray,
                  transform: ParameterTransform) -> TransformedGradient:
        """A GP emulator in s, from runs that were made in t. No new run."""
        emulator = GPEmulator(transform.box, x).add_runs(transform.to_search(T), F)
        return cls(GPEmulatorGradient(emulator), transform)

    def gradient(self, x, t):
        return self.provider.gradient(x, self.transform.to_search(t)) @ self.transform.S

    def expected_error(self, x, A, t):
        error = self.provider.expected_error(x, A, self.transform.to_search(t))
        return None if error is None else self.transform.S.T @ error @ self.transform.S
