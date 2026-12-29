"""
A two-parameter toy: orthogonalise some parameters, not others
==============================================================

The math objects for step 6 (and later). Section 3.2 has one parameter and
two inputs; with two parameters and two inputs the orthogonal prior would
have rank n - p = 0. So this toy uses a continuous input x in [0, 4].

The toy
-------
    reality      zeta(x)  = 1 + 0.65 x / (1 + x/2)       (bends: it saturates)
    model        f(x, t)  = t1 + t2 x                     (a straight line)
    gradient     grad_t f = (1, x)

    t1  an OFFSET: a tuning knob with no physical meaning. Its value is
        DEFINED by the loss, so it is orthogonalised (it is in S_perp).
    t2  a SLOPE with a physical meaning: the initial slope of reality,
        zeta'(0) = 0.65. The loss would pick a smaller slope, because a
        straight line fitted over [0, 4] must compromise with the bend.
        So t2 is "physical": it is NOT orthogonalised.

Notation (as in section32_core.py, with a vector parameter)
-----------------------------------------------------------
t = (t1, t2)            a candidate parameter vector, p = 2
theta                   the minimiser of the loss over BOTH parameters
S_perp                  the orthogonalisation mask: the parameters whose value
                        the loss defines. Here S_perp = {t1}.
theta_perp(t_phys)      the best value of the masked parameters when the
                        physical ones are held at t_phys: a CONDITIONAL best fit.
mu                      the measure of the loss: uniform on [0, 4]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from section32_core import BiasScaleLikelihood, DiscreteMeasure, Kernel, Sigma2Treatment


# =============================================================================
# 1. The computer model, now with a parameter VECTOR t
# =============================================================================
class VectorComputerModel(ABC):
    """A simulator f(x, t) with a parameter vector t = (t_1, ..., t_p).

    As in the scalar case, calibration needs only the output and the
    gradient. The gradient is now a p-vector at every x, so on n inputs it
    is an n x p matrix G with G[i, k] = d f(x_i, t) / d t_k.
    """

    #: Parameter names, in order (used for plot labels).
    names: tuple[str, ...]

    #: True if f is linear in t (then the gradient, and the prior, ignore t).
    LINEAR_IN_T: bool = False

    @property
    def p(self) -> int:
        return len(self.names)

    @abstractmethod
    def f(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Model output at inputs x (shape (n,)) for one parameter vector t (shape (p,))."""

    @abstractmethod
    def gradient(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """G[i, k] = d f(x_i, t) / d t_k, shape (n, p)."""


class StraightLineModel(VectorComputerModel):
    """f(x, t) = t1 + t2 x.

    The gradient (1, x) does not depend on t: the model is LINEAR in its
    parameters. Consequence for later: the orthogonal kernel is the same for
    every candidate t. (A nonlinear model would give each t its own kernel.)
    """

    names = ("t1 (offset)", "t2 (slope)")

    #: The gradient does not depend on t, so neither does the prior on z.
    #: Used only as a computational shortcut (one kernel for all candidates).
    LINEAR_IN_T = True

    def f(self, x, t):
        return t[0] + t[1] * np.asarray(x)

    def gradient(self, x, t):
        x = np.atleast_1d(x)
        return np.column_stack([np.ones_like(x), x])


# =============================================================================
# 2. Reality: a function zeta(x) we can evaluate anywhere (for the toy)
# =============================================================================
@dataclass(frozen=True)
class SaturatingReality:
    """zeta(x) = offset + slope0 * x / (1 + x / scale).

    At x = 0 it starts at `offset` with slope `slope0`; for large x it
    flattens out. The straight-line model can match it only near x = 0.
    """

    offset: float = 1.0
    slope0: float = 0.65
    scale: float = 2.0

    def __call__(self, x):
        x = np.asarray(x)
        return self.offset + self.slope0 * x / (1.0 + x / self.scale)

    def derivative(self, x):
        x = np.asarray(x)
        return self.slope0 / (1.0 + x / self.scale) ** 2

    def physical_parameters(self) -> np.ndarray:
        """The line TANGENT to reality at x = 0: t = (zeta(0), zeta'(0))."""
        return np.array([self.offset, self.slope0])


def uniform_measure(a: float, b: float, n: int = 401) -> DiscreteMeasure:
    """mu = uniform on [a, b], as a quadrature rule (trapezoid weights).

    Integrals against mu become weighted sums:
        int g(x) dmu(x)  ~  sum_j w_j g(xi_j).
    The weights sum to 1 (mu is a probability measure), so the loss is the
    AVERAGE squared discrepancy over [a, b].
    """
    xi = np.linspace(a, b, n)
    w = np.full(n, 1.0)
    w[[0, -1]] = 0.5
    return DiscreteMeasure(xi=xi, w=w / w.sum())


# =============================================================================
# 3. The loss, the mask, and the (conditional) best fits
# =============================================================================
@dataclass(frozen=True)
class ParameterMask:
    """S_perp: which parameters are orthogonalised (True) and which are physical (False).

    Default in the package will be all True (pure Plumlee).
    """

    orthogonal: tuple[bool, ...]

    @property
    def perp(self) -> np.ndarray:
        return np.array(self.orthogonal)

    @property
    def phys(self) -> np.ndarray:
        return ~self.perp


class L2Loss:
    """L(t) = int ( zeta(x) - f(x, t) )^2 dmu(x) = sum_j w_j z_t(xi_j)^2.

    Its gradient is -2 sum_j w_j grad_t f(xi_j, t) z_t(xi_j), so a stationary
    point satisfies, for EVERY component k of t,

        m_k(t) = sum_j w_j  d f(xi_j, t)/d t_k  z_t(xi_j)  =  0:

    p orthogonality conditions, one per parameter. If we minimise over only
    some parameters (the masked ones), we get only THEIR conditions.
    """

    def __init__(self, model: VectorComputerModel, reality: SaturatingReality,
                 measure: DiscreteMeasure):
        self.model = model
        self.reality = reality
        self.measure = measure

    def bias(self, t: np.ndarray) -> np.ndarray:
        """z_t(xi_j) = zeta(xi_j) - f(xi_j, t) at the points of the measure."""
        xi = self.measure.xi
        return self.reality(xi) - self.model.f(xi, t)

    def __call__(self, t: np.ndarray) -> float:
        z = self.bias(t)
        return float(np.sum(self.measure.w * z**2))

    def mismatch(self, t: np.ndarray) -> np.ndarray:
        """m(t) = sum_j w_j grad_t f(xi_j, t) z_t(xi_j), a p-vector (= -1/2 grad L)."""
        G = self.model.gradient(self.measure.xi, t)
        return G.T @ (self.measure.w * self.bias(t))

    def best_fit(self, t_start: np.ndarray, free: np.ndarray | None = None,
                 n_iter: int = 50) -> np.ndarray:
        """Minimise L over the parameters marked `free`; keep the others at t_start.

        Gauss-Newton: linearise f around t, f(t + d) ~ f(t) + G d, and solve
        the weighted least-squares problem for the step d. Its normal equations

            (G_F^T W G_F) d = G_F^T W z_t          (F = the free columns)

        are the orthogonality conditions of the linearised problem. For a
        model linear in t (our straight line) one step is exact.
        """
        t = np.array(t_start, dtype=float)
        free = np.ones(self.model.p, bool) if free is None else free
        W = self.measure.w
        for _ in range(n_iter):
            G = self.model.gradient(self.measure.xi, t)[:, free]
            z = self.bias(t)
            d = np.linalg.solve(G.T @ (W[:, None] * G), G.T @ (W * z))
            t[free] += d
            if np.max(np.abs(d)) < 1e-12:
                break
        return t

    def theta(self) -> np.ndarray:
        """theta = argmin over ALL of t: what pure Plumlee (S_perp = all) targets."""
        return self.best_fit(np.zeros(self.model.p))

    def theta_perp(self, t_phys: float | np.ndarray, mask: ParameterMask) -> np.ndarray:
        """theta_perp(t_phys): best masked parameters with the physical ones held fixed.

        Returns the full vector t, with t[phys] = t_phys and t[perp] optimised.
        This is how the loss defines the masked parameters once the physical
        ones are given.
        """
        t = np.zeros(self.model.p)
        t[mask.phys] = t_phys
        return self.best_fit(t, free=mask.perp)


# =============================================================================
# 4. The prior on z: condition a base GP on LINEAR FUNCTIONALS
# =============================================================================
#
# The package's single promise: "condition the discrepancy on linear
# functionals". A linear functional takes a whole function z and returns a
# number, linearly: ell(a z + b z') = a ell(z) + b ell(z'). Examples:
#     ell(z) = int g(x) z(x) dmu(x)      orthogonality to g (Plumlee)
#     ell(z) = z(x0)                     a point value      (user knowledge)
#     ell(z) = z'(x0)                    a derivative       (user knowledge)
# Under a GP prior every such ell(z) is Gaussian, jointly with z, so we can
# condition on "ell(z) = 0" with the ordinary Gaussian formula. Plumlee's
# eq. (6) is the special case where the functionals are the orthogonality
# conditions.
# =============================================================================
class SquaredExponentialKernel(Kernel):
    """r(x, x') = sigma2 * exp( -(x - x')^2 / (2 lengthscale^2) ).

    A smooth GP: samples are smooth curves; values closer than about one
    lengthscale are strongly correlated. sigma2 is the bias variance at any x.
    """

    def __init__(self, sigma2: float = 0.1, lengthscale: float = 1.5):
        self.sigma2 = sigma2
        self.lengthscale = lengthscale

    def __call__(self, x, x_prime):
        d = np.atleast_1d(x)[:, None] - np.atleast_1d(x_prime)[None, :]
        return self.sigma2 * np.exp(-0.5 * (d / self.lengthscale) ** 2)

    # A GP's derivative is again Gaussian, and its covariances are derivatives
    # of the kernel: Cov(z(x), z'(x0)) = d r(x, x0) / d x0, and
    # Cov(z'(x0), z'(x1)) = d^2 r(x0, x1) / (d x0 d x1).
    def d_dxprime(self, x, x0):
        """d r(x, x0) / d x0 = r(x, x0) (x - x0) / lengthscale^2, shape (len(x), len(x0))."""
        d = np.atleast_1d(x)[:, None] - np.atleast_1d(x0)[None, :]
        return self(x, x0) * d / self.lengthscale**2

    def d2_dx_dxprime(self, x0, x1):
        """d^2 r(x0, x1) / (d x0 d x1) = r (1 - (x0 - x1)^2 / l^2) / l^2."""
        d = np.atleast_1d(x0)[:, None] - np.atleast_1d(x1)[None, :]
        l2 = self.lengthscale**2
        return self(x0, x1) * (1.0 - d**2 / l2) / l2


class LinearFunctional(ABC):
    """ell(z): a linear map from a function z to one number.

    To condition a GP with kernel r on ell(z), two covariances are needed:
        Cov(z(x), ell(z))       -- one column of h
        Cov(ell(z), ell'(z))    -- one entry of H
    Each concrete functional knows how to compute them for a given kernel.
    """

    label: str

    @abstractmethod
    def cov_with_values(self, kernel: Kernel, x: np.ndarray) -> np.ndarray:
        """Cov(z(x_i), ell(z)) for every x_i, shape (n,)."""

    @abstractmethod
    def cov_with(self, kernel: Kernel, other: LinearFunctional) -> float:
        """Cov(ell(z), other(z))."""

    @abstractmethod
    def __call__(self, z_values: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Apply ell to functions given by their values on the grid x (one per row)."""


class WeightedSum(LinearFunctional):
    """ell(z) = sum_j a_j z(xi_j): a weighted sum of point values.

    An integral int g(x) z(x) dmu(x) is one of these after quadrature, with
    a_j = w_j g(xi_j). Then, by linearity of covariance:
        Cov(z(x), ell(z))    = sum_j a_j r(x, xi_j)
        Cov(ell(z), ell'(z)) = sum_j sum_k a_j a'_k r(xi_j, xi'_k)
    """

    def __init__(self, xi: np.ndarray, a: np.ndarray, label: str):
        self.xi, self.a, self.label = xi, a, label

    def cov_with_values(self, kernel, x):
        return kernel(x, self.xi) @ self.a

    def cov_with(self, kernel, other):
        if not isinstance(other, WeightedSum):
            return other.cov_with(kernel, self)
        return float(self.a @ kernel(self.xi, other.xi) @ other.a)

    def __call__(self, z_values, x):
        # z must be known at xi: we evaluate on the same grid as the measure
        idx = [int(np.argmin(np.abs(x - p))) for p in self.xi]
        return z_values[..., idx] @ self.a


class Derivative(LinearFunctional):
    """ell(z) = z'(x0): the slope of the discrepancy at one input.

    User knowledge such as "the model's slope is exact at x0" is the
    statement z'(x0) = 0. It is linear in z (the derivative of a sum is the
    sum of the derivatives), so it conditions a GP like any other functional.
    Its covariances are derivatives of the kernel, so the kernel must
    provide them (SquaredExponentialKernel does).
    """

    def __init__(self, x0: float, label: str):
        self.x0, self.label = x0, label

    def cov_with_values(self, kernel, x):
        return kernel.d_dxprime(x, self.x0)[:, 0]

    def cov_with(self, kernel, other):
        if isinstance(other, Derivative):
            return float(kernel.d2_dx_dxprime(self.x0, other.x0)[0, 0])
        if isinstance(other, WeightedSum):   # sum_j a_j Cov(z(xi_j), z'(x0))
            return float(other.a @ kernel.d_dxprime(other.xi, self.x0)[:, 0])
        return other.cov_with(kernel, self)

    def __call__(self, z_values, x):
        # finite differences on the grid (2nd order, also at the boundary)
        i = int(np.argmin(np.abs(x - self.x0)))
        return np.gradient(z_values, x, axis=-1, edge_order=2)[..., i]


def orthogonality_functionals(model: VectorComputerModel, measure: DiscreteMeasure,
                              t: np.ndarray, mask: ParameterMask) -> list[LinearFunctional]:
    """Plumlee's constraints for candidate t, ONLY for the masked parameters:

        ell_k(z) = int  d f(x, t)/d t_k  z(x) dmu(x),      k in S_perp.

    With mask = all parameters this is pure Plumlee (p functionals); with
    S_perp = {t1} it is a single functional. The physical parameters
    contribute nothing here: their identification is left to the user.
    """
    G = model.gradient(measure.xi, t)
    return [WeightedSum(measure.xi, measure.w * G[:, k], f"ℓ{k + 1}(z) = ∫ ∂f/∂t{k + 1} · z dμ")
            for k in np.flatnonzero(mask.perp)]


class ConditionedKernel(Kernel):
    """The base kernel conditioned on ell_1(z) = ... = ell_q(z) = 0:

        r_c(x, x') = r(x, x') - h(x) H^{-1} h(x')^T,
        h(x)[k]  = Cov(z(x), ell_k(z))        (1 x q)
        H[k, l]  = Cov(ell_k(z), ell_l(z))    (q x q)

    Same formula as eq. (6), with the functionals stacked. With no
    functionals it is the base kernel itself (Kennedy & O'Hagan).
    """

    def __init__(self, base: Kernel, functionals: list[LinearFunctional]):
        self.base = base
        self.functionals = functionals

    def h(self, x: np.ndarray) -> np.ndarray:
        return np.column_stack([ell.cov_with_values(self.base, x) for ell in self.functionals])

    def H(self) -> np.ndarray:
        F = self.functionals
        return np.array([[a.cov_with(self.base, b) for b in F] for a in F])

    def __call__(self, x, x_prime):
        if not self.functionals:
            return self.base(x, x_prime)
        h_x, h_xp = self.h(x), self.h(x_prime)
        return self.base(x, x_prime) - h_x @ np.linalg.solve(self.H(), h_xp.T)


# =============================================================================
# 5. The confounding report: how much of the discrepancy looks like a parameter change
# =============================================================================
class ConfoundingReport:
    """For each parameter: how far the discrepancy prior alone could move its best fit.

    Work in the mu inner product <a, b>_mu = int a b dmu, at a candidate t:
        g_k = d f(., t) / d t_k               the direction parameter k moves the model
        M   = [<g_j, g_k>_mu]                 (p x p, Gram matrix of the gradients)
        ell(z) = [<g_k, z>_mu]_k              (the orthogonality functionals, a p-vector)
        H   = Var(ell(z)) under the prior     (p x p)

    If reality changes by z, the best fit moves (one Gauss-Newton step) by

        delta_t = M^{-1} ell(z),        Cov(delta_t) = M^{-1} H M^{-1}.

    The report is sd(delta_t_k), in parameter units: "a discrepancy drawn
    from this prior can move the best fit of t_k by about +- sd". It uses
    the prior only, no data. The other parameters are re-fitted, so
    overlapping gradients are handled correctly, and a parameter can
    inherit confounding from another one through M.

    (A "share of variance along g_k" is NOT used: with overlapping gradients
    it counts variance that a re-fit of the other parameters would absorb.)
    """

    def __init__(self, model: VectorComputerModel, measure: DiscreteMeasure, t: np.ndarray,
                 prior: Kernel):
        xi, w = measure.xi, measure.w
        G = model.gradient(xi, t)
        A = w[:, None] * G                      # ell(z) = A^T z on the grid
        self.M = G.T @ A
        self.H = A.T @ prior(xi, xi) @ A

    def shift_cov(self) -> np.ndarray:
        """Cov(delta_t) = M^{-1} H M^{-1}."""
        Mi = np.linalg.inv(self.M)
        return Mi @ self.H @ Mi

    def shift_sd(self) -> np.ndarray:
        """sd(delta_t_k), one per parameter: the confounding report."""
        return np.sqrt(np.clip(np.diag(self.shift_cov()), 0, None))

    def shift_corr(self) -> np.ndarray:
        """Correlation of the shifts: +-1 means one parameter inherits the other's."""
        C, s = self.shift_cov(), self.shift_sd()
        return C / np.outer(s, s).clip(1e-30)


# =============================================================================
# 6. The posterior of t = (t1, t2) on a grid
# =============================================================================
class GridPosterior2D:
    """pi(t1, t2 | Y) on a grid of candidates, uniform prior on the grid box.

    For each candidate t (exactly as in step 5, now with two parameters):

        Y | t, sigma^2  ~  N( f(X, t),  sigma^2 C_t + v I ),

    with C_t the prior shape of z_t at the data inputs (kernel / sigma2_ref).
    sigma^2 is removed by a Sigma2Treatment (profile, integrate, ...), and

        log pi(t | Y) = const + log p(Y | t).

    The prior on z enters ONLY through C_t: K&O'H, masked, user knowledge,
    all differ in which functionals the base kernel is conditioned on.
    """

    def __init__(self, toy: TwoParameterToy, kernel_for, treatment: Sigma2Treatment,
                 t1: np.ndarray, t2: np.ndarray):
        self.t1, self.t2 = t1, t2
        X, Y, v = toy.X, toy.Y, toy.NOISE_SD**2
        sigma2_ref = toy.base_kernel.sigma2

        def eigen(t):
            lam, V = np.linalg.eigh(kernel_for(t)(X, X) / sigma2_ref)
            return np.clip(lam, 0.0, None), V

        if toy.model.LINEAR_IN_T:          # one prior shape for every candidate
            lam, V = eigen(np.zeros(2))
        log_ev = np.empty((len(t2), len(t1)))
        for i, b in enumerate(t2):
            for j, a in enumerate(t1):
                t = np.array([a, b])
                if not toy.model.LINEAR_IN_T:
                    lam, V = eigen(t)
                a2 = (V.T @ (Y - toy.model.f(X, t))) ** 2
                log_ev[i, j] = treatment.log_evidence(BiasScaleLikelihood.from_parts(lam, a2, v))
        self.log_evidence = log_ev
        w = np.exp(log_ev - log_ev.max())
        self.cell = (t1[1] - t1[0]) * (t2[1] - t2[0])
        self.density = w / (w.sum() * self.cell)      # rows: t2, columns: t1

    def marginal(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """(grid, density) of the marginal posterior of t_k (k = 0 or 1)."""
        if k == 0:
            return self.t1, self.density.sum(axis=0) * (self.t2[1] - self.t2[0])
        return self.t2, self.density.sum(axis=1) * (self.t1[1] - self.t1[0])

    def mode(self) -> np.ndarray:
        i, j = np.unravel_index(np.argmax(self.density), self.density.shape)
        return np.array([self.t1[j], self.t2[i]])

    def summary(self, k: int, level: float = 0.95) -> tuple[float, float, float, float]:
        """(mean, sd, lower, upper) of the marginal of t_k, equal-tailed interval."""
        g, d = self.marginal(k)
        p = d / d.sum()
        mean = float(p @ g)
        sd = float(np.sqrt(p @ (g - mean) ** 2))
        c = np.cumsum(p)
        lo, hi = np.interp([(1 - level) / 2, (1 + level) / 2], c, g)
        return mean, sd, float(lo), float(hi)

    def hpd_levels(self, masses=(0.95, 0.5)) -> list[float]:
        """Density thresholds whose super-level sets hold the given posterior mass."""
        d = np.sort(self.density.ravel())[::-1]
        c = np.cumsum(d) * self.cell
        return sorted(float(d[np.searchsorted(c, m)]) for m in masses)


# =============================================================================
# 7. The toy, wired together
# =============================================================================
class TwoParameterToy:
    """All objects of the two-parameter toy, built once and shared by the step scripts."""

    #: Observation noise standard deviation (our choice for the toy).
    NOISE_SD = 0.03

    def __init__(self, seed: int = 7, x_first: float = 0.5, lengthscale: float = 1.5):
        """x_first: the first observation input (8 inputs, evenly spaced up to 4).
        None at x = 0 on purpose: knowledge about x = 0 has to come from the user.
        lengthscale: of the base kernel. Both decide how far the user knowledge
        at x = 0 "reaches" the data (step 6d compares two settings).
        """
        self.X = np.linspace(x_first, 4.0, 8)
        self.model = StraightLineModel()
        self.reality = SaturatingReality()
        self.measure = uniform_measure(0.0, 4.0)
        self.loss = L2Loss(self.model, self.reality, self.measure)
        self.mask = ParameterMask(orthogonal=(True, False))   # S_perp = {t1}

        self.theta = self.loss.theta()                         # pure Plumlee target
        self.t_physical = self.reality.physical_parameters()   # tangent line at 0
        # masked target: physical slope, offset defined by the loss given that slope
        self.theta_masked = self.loss.theta_perp(self.t_physical[self.mask.phys], self.mask)

        rng = np.random.default_rng(seed)
        self.Y = self.reality(self.X) + self.NOISE_SD * rng.standard_normal(len(self.X))

        self.base_kernel = SquaredExponentialKernel(sigma2=0.1, lengthscale=lengthscale)

    #: The three ways of handling the parameters, as masks (None = no constraint).
    MASKS = {
        "K&O'H  (no constraint)": None,
        "masked  (S⊥ = {t1})": ParameterMask((True, False)),
        "pure Plumlee  (S⊥ = {t1, t2})": ParameterMask((True, True)),
    }

    #: User knowledge: "the model's slope is exact at x = 0", i.e. z'(0) = 0.
    #: It does not depend on t: the same statement for every candidate.
    USER_KNOWLEDGE = (Derivative(0.0, "z'(0)"),)

    def prior_kernel(self, mask: ParameterMask | None, t: np.ndarray,
                     user: tuple[LinearFunctional, ...] = ()) -> ConditionedKernel:
        """The prior on z_t for candidate t: base kernel conditioned on

            the orthogonality functionals of the masked parameters (depend on t)
          + the user's functionals (do not depend on t).
        """
        functionals = [] if mask is None else orthogonality_functionals(
            self.model, self.measure, t, mask)
        return ConditionedKernel(self.base_kernel, functionals + list(user))

    def posterior_priors(self) -> dict[str, tuple[ParameterMask | None, tuple]]:
        """The four priors compared in the posterior: name -> (mask, user functionals).

        Pure Plumlee + z'(0) = 0 is left out on purpose: it defines t2 twice,
        with two definitions that disagree (orthogonality_condition.md, sec. 10).
        """
        masked = ParameterMask((True, False))
        return {
            "K&O'H": (None, ()),
            "masked  (S⊥ = {t1})": (masked, ()),
            "masked + z'(0) = 0": (masked, self.USER_KNOWLEDGE),
            "K&O'H + z'(0) = 0": (None, self.USER_KNOWLEDGE),
        }

    def posterior(self, mask: ParameterMask | None, user: tuple,
                  treatment: Sigma2Treatment, t1: np.ndarray, t2: np.ndarray
                  ) -> GridPosterior2D:
        return GridPosterior2D(self, lambda t: self.prior_kernel(mask, t, user),
                               treatment, t1, t2)
