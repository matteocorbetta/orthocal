"""
What to do with constraints that are redundant, or too faint to trust
=====================================================================

The orthogonal prior imposes p constraints on the bias z,

    ell_k = <g_k, z> = 0,        H = prior covariance of ell,

and turns the kernel r into

    r_t(x, x') = r(x, x') - h(x)^T H^{-1} h(x').

With an estimated gradient this can go wrong when H is nearly singular. Every
remedy studied here has the same form: put another matrix P where H^{-1} was.

    HardConstraint        P = H^{-1}: impose everything (do nothing special)
    PairwiseDrop          leave out one parameter of each pair with a large |rho|
    EigenvalueTruncation  leave out the mixes of constraints with a tiny variance
    SoftConstraint        P = (H + E)^{-1}: impose each constraint only as well
                          as we know it
    DropRedundant         leave out the directions that the collinearity
                          diagnostic (step 6) found to be redundant

So a remedy is a part you can swap: anything that turns a Constraints object
into a matrix P.

Where the soft constraint comes from
------------------------------------
Let the true gradient be G = G_hat + Delta, where Delta is our uncertainty
about it: zero mean, covariance given by the emulator. Then

    ell = G_hat^T W z + Delta^T W z.

The second term has zero mean and is uncorrelated with z(x), so

    Cov(ell, z(x)) = h(x),         as before,
    Var(ell)       = H + E,        E = E[ Delta^T W R W Delta ].

The usual conditioning formula, with these two, replaces H by H + E. (It is an
approximation: a product of two Gaussians is not Gaussian.) There is nothing to
tune. A constraint known well (E << H) stays hard; one that is mostly error
(E >> H) is ignored.

eta: is the gradient good enough for these constraints?
-------------------------------------------------------
Take a mix v of the constraints. Its own prior variance is v^T H v; the gradient
error contributes v^T D v, D = Delta^T W R W Delta. The worst case is

    eta^2 = max over v of  (v^T D v) / (v^T H v).

eta << 1: we impose the constraints we wanted. eta ~ 1 or more: at least one mix
is dominated by the error, and the prior forbids the wrong shape. Look at MIXES:
checked one at a time, the constraints can all look fine.

With the actual error D (known only in a toy) this is the true eta. With the
expected error E, which the GP provides, it is a warning light for real problems.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from collinearity import CollinearityReport
from gradient_core import ParameterBox


@dataclass(frozen=True)
class Constraints:
    """What a remedy may look at, for one candidate t. All matrices are (p, p)."""

    gram: np.ndarray                    # G^T W G: size and overlap of the gradients
    H: np.ndarray                       # prior covariance of the p numbers ell_k
    error: np.ndarray | None = None     # what the gradient error adds to H; None: unknown

    @property
    def size(self) -> np.ndarray:
        """Length of each gradient curve, to compare parameters with different units."""
        return np.sqrt(np.maximum(np.diag(self.gram), 1e-300))

    def error_ratios(self) -> np.ndarray:
        """sd of the error / sd of the constraint, for p independent mixes, largest first.

        Computed from the share of the error, m = D / (H + D), which stays
        between 0 and 1 also when H is singular:  ratio^2 = m / (1 - m).
        """
        if self.error is None:
            raise ValueError("this gradient method does not know its own error")
        s = np.outer(self.size, self.size)
        total = (self.H + self.error) / s
        total += 1e-14 * np.trace(total) * np.eye(len(total))
        share = np.clip(eigh(self.error / s, total, eigvals_only=True), 0.0, 1 - 1e-14)
        return np.sqrt(share / (1 - share))[::-1]

    def along(self, directions: np.ndarray) -> Constraints:
        """The constraints for a few directions only (columns, in the units of t)."""
        def restrict(M: np.ndarray) -> np.ndarray:
            return directions.T @ M @ directions
        return Constraints(restrict(self.gram), restrict(self.H),
                           None if self.error is None else restrict(self.error))

    @property
    def eta(self) -> float:
        """The largest of error_ratios(): see the top of this file."""
        return float(self.error_ratios()[0])


class ConstraintRegularizer(ABC):
    """Turns the constraints into the matrix P that replaces H^{-1}."""

    name: str
    #: True if the remedy needs Constraints.error
    needs_error = False

    @abstractmethod
    def weight(self, c: Constraints) -> np.ndarray:
        """P, shape (p, p)."""

    def imposed(self, c: Constraints) -> Constraints:
        """The constraints this remedy imposes (all, unless it leaves some out).
        Their eta tells how far to trust the result."""
        return c


class HardConstraint(ConstraintRegularizer):
    """Impose all p constraints exactly, as in the paper."""

    name = "impose all"

    def weight(self, c):
        return np.linalg.inv(c.H)


class PairwiseDrop(ConstraintRegularizer):
    """Go through the parameters in order; skip one if its gradient has a
    correlation above `threshold` with a parameter already kept."""

    name = "drop by pairs"

    def __init__(self, threshold: float = 0.9):
        self.threshold = threshold

    def weight(self, c):
        rho = np.abs(c.gram / np.outer(c.size, c.size))
        kept: list[int] = []
        for k in range(len(rho)):
            if all(rho[k, j] < self.threshold for j in kept):
                kept.append(k)
        P = np.zeros_like(c.H)
        P[np.ix_(kept, kept)] = np.linalg.inv(c.H[np.ix_(kept, kept)])
        return P


class EigenvalueTruncation(ConstraintRegularizer):
    """The textbook cure for a nearly singular matrix: leave out the
    eigenvectors of H whose eigenvalue is below `tolerance` times the largest.

    With a tolerance near the rounding error (1e-12) it only removes exact
    redundancies: a pseudo-inverse.
    """

    name = "cut eigenvalues of H"

    def __init__(self, tolerance: float = 1e-2):
        self.tolerance = tolerance

    def weight(self, c):
        lam, V = np.linalg.eigh(c.H / np.outer(c.size, c.size))
        V = V[:, lam > self.tolerance * lam[-1]] / c.size[:, None]
        return V @ np.diag(1 / lam[lam > self.tolerance * lam[-1]]) @ V.T


class SoftConstraint(ConstraintRegularizer):
    """Impose each constraint only as well as the gradient is known."""

    name = "soft constraint"
    needs_error = True

    def weight(self, c):
        if c.error is None:
            raise ValueError("SoftConstraint needs a gradient that knows its own error, "
                             "such as GPEmulatorGradient")
        s = np.outer(c.size, c.size)
        A = (c.H + c.error) / s
        # tiny floor, for a mix with neither variance nor error
        return np.linalg.inv(A + 1e-12 * np.trace(A) * np.eye(len(A))) / s


class DropRedundant(ConstraintRegularizer):
    """Leave out the directions along which the MODEL does nothing (step 6).

    If moving the parameters along v does not change the output, then G v = 0
    and the constraint <G v, z> = 0 says nothing. With an estimated gradient it
    says something wrong: G_hat v is pure error. So impose the constraints only
    along the directions that remain.

    The decision is made ONCE, by the diagnostic and the probe, and is the same
    for every t. It never looks at the bias prior: a constraint that is faint
    because the prior is smooth is kept.
    """

    name = "drop diagnosed directions"

    def __init__(self, report: CollinearityReport, n_redundant: int, box: ParameterBox):
        kept = report.directions[n_redundant:]
        if not kept:
            raise ValueError("at least one direction must remain")
        self.n_redundant = n_redundant
        #: columns: the directions we keep, in the units of t, shape (p, p - n_redundant)
        self.kept = np.column_stack([d.move * box.width for d in kept])

    def weight(self, c):
        if self.n_redundant == 0:
            return np.linalg.inv(c.H)
        return self.kept @ np.linalg.solve(self.imposed(c).H, self.kept.T)

    def imposed(self, c):
        return c.along(self.kept)
