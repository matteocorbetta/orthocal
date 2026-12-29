"""
Plumlee (2017), Section 3.2 -- the shared math objects
======================================================

This module holds only the mathematical building blocks of the example.
Each step of the example is a separate script that imports from here:

    step1_losses.py             losses, best parameters, orthogonality
    step2_orthogonal_prior.py   the prior on the bias: K&O'H vs eq. (6)
    step3_figure2.py            Figure 2: (Y1, Y2) given theta
    step4_fit_sigma2.py         fitting sigma^2 by maximum likelihood
    step5_posterior_theta.py    the posterior pi(t | Y), three ways to handle sigma^2
    orthogonality_condition.py  runs all steps in order

Companion notes (same folder):
    orthogonality_condition.md   -- plain-language version of step 1
    orthogonal_gp_regression.md  -- the math in GP-regression language

Reference
---------
M. Plumlee (2017). "Bayesian calibration of inexact computer models."
Journal of the American Statistical Association, 112(519), 1274-1285.

Notation (same as the paper)
----------------------------
x           an input (here only two possible inputs: x1 = 1, x2 = 2)
t           a *generic* value of the calibration parameter, t in Theta
theta       the *best* value of the parameter: the t that minimises a chosen loss
Theta       the parameter space, here [-pi, pi]
y(x)        the true (noise-free) response of the real system
f(x, t)     the computer model
z_theta(x)  the bias (model discrepancy) at the best parameter:
                z_theta(x) := y(x) - f(x, theta)
D^(0,1) f   the gradient of f with respect to its 2nd argument, df/dt
mu          the weighting measure of the loss: points xi_j with weights w_j
r(x, x')    the base kernel (prior covariance) of the bias, sigma^2 included
ell_t(z)    sum_j w_j df/dt(xi_j, t) z(xi_j): how much of z points along the
            gradient direction (a "linear functional" of z)
h_t, H_t    Cov(ell_t(z), z(x)) and Var(ell_t(z)) under the base prior
r_t(x, x')  Plumlee's orthogonal kernel, eq. (6): r - h_t H_t^{-1} h_t

The big idea in one paragraph
-----------------------------
The model is wrong: no t makes f(x, t) equal y(x) everywhere. So "the true
parameter" does not exist until we *define* it. Plumlee defines theta as the
minimiser of a loss L{y(.) - f(., t)}. Once theta is defined like that, the
bias z_theta is no longer free: at a minimum the derivative of the loss is
zero, and for squared-error losses that derivative is (up to a constant)

        sum_i  mu_i * df/dt(x_i, theta) * z_theta(x_i)  =  0.

In words: the bias is ORTHOGONAL to the model's gradient df/dt. A prior on
z_theta that ignores this (Kennedy & O'Hagan) puts probability on biases that
are impossible once theta is defined, and the result is an over-wide,
poorly identified posterior.

"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FIGURE_DIR = Path(__file__).parent / "figures"

# Colours: one fixed colour per loss (identity), used in every figure.
COLOR_KOH = "#257de0"     # blue   -- Kennedy & O'Hagan RKHS-norm loss
COLOR_LOSS1 = "#f47230"   # orange -- loss #1
COLOR_LOSS2 = "#00b894"   # aqua   -- loss #2
COLOR_MODEL = "#666666"   # grey   -- the computer-model curve
COLOR_TEXT = "#191919"


# =============================================================================
# 1. The computer model  f(x, t)
# =============================================================================
class ComputerModel(ABC):
    """A deterministic simulator f(x, t) with a scalar parameter t.

    Two things are all calibration needs from the model:
      * f(x, t)       -- its output, and
      * df/dt(x, t)   -- its sensitivity to the parameter, D^(0,1) f.
    The gradient is what the orthogonality condition is built on.
    """

    #: The parameter space Theta, as (lower, upper).
    Theta: tuple[float, float]

    @abstractmethod
    def f(self, x: np.ndarray | float, t: np.ndarray | float) -> np.ndarray:
        """Model output f(x, t). Broadcasts over x and t."""

    @abstractmethod
    def df_dt(self, x: np.ndarray | float, t: np.ndarray | float) -> np.ndarray:
        """Gradient of f with respect to the parameter, D^(0,1) f(x, t)."""


class PlumleeToyModel(ComputerModel):
    """The model of Section 3.2:

        f(x, t)     = t/4 + 2x + sin(t x),        t in Theta = [-pi, pi]
        df/dt(x, t) = 1/4 + x cos(t x)
    """

    Theta = (-np.pi, np.pi)

    def f(self, x, t):
        return t / 4.0 + 2.0 * x + np.sin(t * x)

    def df_dt(self, x, t):
        return 0.25 + x * np.cos(t * x)


# =============================================================================
# 2. The real system, observed at the inputs
# =============================================================================
@dataclass(frozen=True)
class TrueSystem:
    """The true response y(x), known here only at the input points.

    Section 3.2:  x = (1, 2),  y(x) = (2.3, 3.9).
    There is no t with f(1, t) = 2.3 AND f(2, t) = 3.9, so the model is biased.
    """

    x: np.ndarray
    y: np.ndarray

    def bias(self, model: ComputerModel, t: float) -> np.ndarray:
        """z_t(x_i) = y(x_i) - f(x_i, t): what the model misses at parameter t."""
        return self.y - model.f(self.x, t)


# =============================================================================
# 3. Two building blocks: the measure mu and the base kernel r
# =============================================================================
@dataclass(frozen=True)
class DiscreteMeasure:
    """mu = sum_j w_j * delta_{xi_j}: points xi_j, each with a weight w_j.

    It answers "how much does each input count?". Two objects use it:
      * the loss, to define theta:     L(t) = sum_j w_j (y(xi_j) - f(xi_j, t))^2
      * the orthogonal kernel, to say which orthogonality the prior enforces.
    They must share the SAME measure: the prior has to encode the first-order
    condition of the loss that actually defines theta. Passing one object to
    both makes a mismatch impossible.

    Here the points are the two inputs, xi = (1, 2).
    """

    xi: np.ndarray
    w: np.ndarray


class Kernel(ABC):
    """A covariance function k(x, x') of a Gaussian process.

    Calling it on two sets of inputs returns the matrix [k(x_i, x'_j)].
    A GP with zero mean and kernel k says: for any inputs x_1..x_n, the values
    (z(x_1), ..., z(x_n)) are jointly Gaussian with covariance [k(x_i, x_j)].
    """

    @abstractmethod
    def __call__(self, x: np.ndarray, x_prime: np.ndarray) -> np.ndarray:
        """Matrix [k(x_i, x'_j)] of shape (len(x), len(x_prime))."""


class TwoPointKernel(Kernel):
    """The paper's base prior on the bias (Section 3.2):

        k(x, x') = sigma2          if x == x'
                   sigma2 * rho    otherwise,        sigma2 = 1/25, rho = 0.75

    On the two inputs this is the matrix (1/25) [[1, 0.75], [0.75, 1]]:
    each bias value has standard deviation 1/5, and the two are correlated.
    It is sigma^2 r(x, x') in the paper's notation (sigma^2 included).

    Kennedy & O'Hagan use this prior for EVERY candidate t. Plumlee uses it
    only as the starting point r of eq. (6).
    """

    def __init__(self, sigma2: float = 1 / 25, rho: float = 0.75):
        self.sigma2 = sigma2
        self.rho = rho

    def __call__(self, x, x_prime):
        x, x_prime = np.atleast_1d(x), np.atleast_1d(x_prime)
        same_point = np.isclose(x[:, None], x_prime[None, :])
        return self.sigma2 * np.where(same_point, 1.0, self.rho)


class MatrixKernel(Kernel):
    """A kernel on a finite set of points, given directly as a matrix.

    Used only to draw the covariances printed in Section 3.2 of the paper.
    """

    def __init__(self, points: np.ndarray, matrix: np.ndarray):
        self.points = np.asarray(points, dtype=float)
        self.matrix = np.asarray(matrix, dtype=float)

    def _index(self, x):
        return [int(np.argmin(np.abs(self.points - xi))) for xi in np.atleast_1d(x)]

    def __call__(self, x, x_prime):
        return self.matrix[np.ix_(self._index(x), self._index(x_prime))]


# =============================================================================
# 4. Losses: each one is a different DEFINITION of the "best" parameter theta
# =============================================================================
class CalibrationLoss(ABC):
    """A squared-error loss L{y(.) - f(., t)}. Its minimiser over Theta *is* theta.

    This is assumption (iii) of the paper: theta is defined only through a
    loss. A different loss gives a different theta, and a different
    constraint on the bias.

    Every loss in this example is a squared length of the bias vector,
    measured with some inner product  <a, b>_W = a^T W b:

        L(t) = < z_t, z_t >_W ,         z_t = y(x) - f(x, t).

    The matrix W says how errors are measured; each subclass chooses it.

    Where orthogonality comes from (chain rule, W symmetric):

        dL/dt = 2 < dz_t/dt, z_t >_W = -2 < df/dt(x, t), z_t >_W

    because dz_t/dt = -df/dt. So "slope = 0 at theta" IS the statement

        < df/dt(x, theta), z_theta >_W = 0,

    i.e. the bias is orthogonal (in the W inner product) to the model's
    gradient. Nothing extra is assumed: orthogonality is just what the
    first-order optimality condition looks like for a squared-error loss.
    """

    name: str
    color: str

    def __init__(self, model: ComputerModel, system: TrueSystem):
        self.model = model
        self.system = system

    @property
    @abstractmethod
    def W(self) -> np.ndarray:
        """The matrix of the inner product <a, b>_W = a^T W b."""

    def inner_product(self, a: np.ndarray, b: np.ndarray) -> float:
        """<a, b>_W = a^T W b."""
        return float(a @ self.W @ b)

    def __call__(self, t: float) -> float:
        """L(t) = <z_t, z_t>_W: the squared W-length of the bias at t."""
        z = self.system.bias(self.model, t)
        return self.inner_product(z, z)

    def mismatch(self, t: float) -> float:
        """m(t) = <df/dt(x, t), z_t>_W  =  -(1/2) dL/dt.

        How much of the bias at t still points along the direction the model
        can move by changing t. It is zero exactly where the slope of L is
        zero -- at theta, and also at every other stationary point of L.
        """
        z = self.system.bias(self.model, t)
        return self.inner_product(self.model.df_dt(self.system.x, t), z)

    def orthogonal_to(self, theta: float) -> np.ndarray:
        """The vector W df/dt(x, theta).

        <df/dt, z>_W = (W df/dt) . z, so the bias z_theta is perpendicular,
        in the ordinary Euclidean sense, to this vector. Used for plotting.
        """
        return self.W @ self.model.df_dt(self.system.x, theta)

    def pull_toward_optimum(self, p: np.ndarray) -> np.ndarray:
        """Direction in OUTPUT space that lowers the loss fastest.

        Seen as a function of a model output point p = (f(x1), f(x2)), the loss
        is L(p) = (y - p)^T W (y - p), and -1/2 grad_p L = W (y - p).
          * loss #2 (W = I):        arrows point straight at the truth y
          * loss #1 (W = diag(1,0)): arrows are horizontal, toward p1 = y1
          * K&O'H  (W = Sigma^-1):  arrows are tilted by the prior
        Used for the background vector field of Figure 2 (our reading of its
        caption: "vectors oriented toward the optimum"). p has shape (..., 2).
        """
        return (self.system.y - p) @ self.W.T

    def best_theta(self, n_grid: int = 200_001) -> float:
        """theta = argmin_{t in Theta} L(t).

        Found by brute force on a dense grid (spacing ~3e-5). Not efficient,
        but it is obviously correct, and it finds the global minimum.
        """
        t_grid = np.linspace(*self.model.Theta, n_grid)
        values = np.array([self(t) for t in t_grid])
        return float(t_grid[np.argmin(values)])


class WeightedSquaredLoss(CalibrationLoss):
    """Discrete L2(mu) loss, the finite-input version of eq. (3)-(4):

        L(t) = sum_j w_j * ( y(xi_j) - f(xi_j, t) )^2,        W = diag(w).

    The measure mu (points xi_j = the inputs, weights w_j) says how much we
    care about each input.
      * loss #1:  w = (1, 0)  -> only x1 counts
      * loss #2:  w = (1, 1)  -> both inputs count equally (plain dot product)

    Orthogonality (from the base class) reads

        sum_j w_j * df/dt(xi_j, theta) * z_theta(xi_j) = 0,

    which is Theorem 1 of the paper, for two points.
    """

    def __init__(self, model, system, measure: DiscreteMeasure, name, color):
        super().__init__(model, system)
        self.measure = measure
        self.name = name
        self.color = color

    @property
    def W(self):
        return np.diag(self.measure.w)


class RKHSNormLoss(CalibrationLoss):
    """Kennedy & O'Hagan-type definition of theta (Section 2.2, eq. (7)):

        L(t) = z_t^T  Sigma^{-1}  z_t,        W = Sigma^{-1},

    where Sigma = kernel(x, x) is the PRIOR covariance of the bias. With
    Sigma = (1/25) [[1, 0.75], [0.75, 1]] this is, up to a positive constant,

        z1^2 - 1.5 z1 z2 + z2^2          (exactly eq. (7) in the paper).

    It also gives an orthogonality condition, but in the Sigma^{-1} metric,
    so the "best" theta depends on the prior: the circularity Plumlee
    criticises (the prior on the bias defines the parameter the bias
    depends on). Note that this class takes the prior's KERNEL as input.
    """

    name = "Kennedy & O'Hagan (RKHS norm)"
    color = COLOR_KOH

    def __init__(self, model, system, kernel: Kernel):
        super().__init__(model, system)
        self.kernel = kernel

    @property
    def W(self):
        return np.linalg.inv(self.kernel(self.system.x, self.system.x))


# =============================================================================
# 5. The prior on the bias: Plumlee's orthogonal kernel and the GP
# =============================================================================
class OrthogonalKernel(Kernel):
    """Plumlee's kernel, eq. (6), for ONE candidate value t of the parameter.

        r_t(x, x') = r(x, x') - h_t(x) H_t^{-1} h_t(x')

    Where it comes from (orthogonal_gp_regression.md, sections 4-5):

    * ell_t(z) = sum_j w_j * df/dt(xi_j, t) * z(xi_j)
      takes a whole function z and returns how much of it points along the
      gradient direction. "t is the best parameter" means ell_t(z_t) = 0.

    * Because ell_t is a weighted sum of z values, it is jointly Gaussian
      with z under any GP prior. Under the base kernel r:
          h_t(x) = Cov(ell_t(z), z(x)) = sum_j w_j df/dt(xi_j, t) r(x, xi_j)
          H_t    = Var(ell_t(z))       = sum_j sum_k w_j w_k df/dt(xi_j, t)
                                                     df/dt(xi_k, t) r(xi_j, xi_k)

    * Conditioning the base GP on the "observation" ell_t(z) = 0 with the
      ordinary Gaussian formula gives exactly r_t above. Every sample of the
      conditioned GP satisfies ell_t(z) = 0: it is orthogonal by construction.

    The parameter is a scalar here (p = 1), so h_t(x) is a number and H_t is
    a 1x1 "matrix". For p parameters they become a p-vector and a p x p matrix.

    The kernel depends on t only through the gradient df/dt(., t): each
    candidate t gets a prior built from its own gradient.
    """

    def __init__(self, base: Kernel, model: ComputerModel,
                 measure: DiscreteMeasure, t: float):
        self.base = base
        self.model = model
        self.measure = measure
        self.t = t

    def gradient(self) -> np.ndarray:
        """g_t(xi_j) = df/dt(xi_j, t) at the points of the measure."""
        return self.model.df_dt(self.measure.xi, self.t)

    def _weighted_gradient(self) -> np.ndarray:
        """w_j * g_t(xi_j): the coefficients of the weighted sum ell_t."""
        return self.measure.w * self.gradient()

    def ell(self, z_at_xi: np.ndarray) -> np.ndarray:
        """ell_t(z) = sum_j w_j g_t(xi_j) z(xi_j).

        On a finite set of points, a function IS the vector of its values
        there, so z is passed as its values at xi. Works on many functions
        at once (one per row).
        """
        return np.sum(self._weighted_gradient() * z_at_xi, axis=-1)

    def h(self, x: np.ndarray) -> np.ndarray:
        """h_t(x) = Cov(ell_t(z), z(x)) = sum_j w_j g_t(xi_j) r(x, xi_j)."""
        return self.base(x, self.measure.xi) @ self._weighted_gradient()

    def H(self) -> float:
        """H_t = Var(ell_t(z)) under the base prior: how far from orthogonal
        the base prior lets z be."""
        a = self._weighted_gradient()
        return float(a @ self.base(self.measure.xi, self.measure.xi) @ a)

    def __call__(self, x, x_prime):
        """r_t(x, x') = r(x, x') - h_t(x) H_t^{-1} h_t(x')."""
        return self.base(x, x_prime) - np.outer(self.h(x), self.h(x_prime)) / self.H()


class GaussianProcessPrior:
    """The discrepancy model: z ~ GP(0, kernel).

    On finitely many inputs X it is a multivariate normal:
        (z(x_1), ..., z(x_n)) ~ N(0, K),     K = kernel(X, X).
    Swap the kernel and you swap the prior: TwoPointKernel gives Kennedy &
    O'Hagan's prior, OrthogonalKernel gives Plumlee's.
    """

    def __init__(self, kernel: Kernel):
        self.kernel = kernel

    def covariance(self, X: np.ndarray) -> np.ndarray:
        """K = [k(x_i, x_j)]."""
        return self.kernel(X, X)

    def sample(self, X: np.ndarray, n_samples: int,
               rng: np.random.Generator) -> np.ndarray:
        """Draw functions z, as their values at X (one sample per row).

        z = V sqrt(Lambda) eps, with K = V Lambda V^T and eps ~ N(0, I).
        We avoid the usual Cholesky factor because the orthogonal K is
        singular ON PURPOSE (rank n - p): it puts zero variance along the
        direction it forbids.
        """
        lam, V = np.linalg.eigh(self.covariance(X))
        lam = np.clip(lam, 0.0, None)            # remove round-off negatives
        eps = rng.standard_normal((n_samples, len(X)))
        return (eps * np.sqrt(lam)) @ V.T

    def ellipse_2d(self, X: np.ndarray, level: float = 0.95,
                   n_points: int = 200) -> np.ndarray:
        """Boundary of the `level` credible region of (z(x_1), z(x_2)).

        For N(0, K) in 2-D it is the ellipse  z^T K^{-1} z = c,  with
        c = -2 log(1 - level) (the chi-square quantile with 2 dof). It is the
        unit circle stretched by sqrt(c * Lambda) along the eigenvectors V.
        If K has rank 1, one axis has length 0: the ellipse becomes a segment.
        Returns an array of shape (2, n_points).
        """
        return Gaussian2D(np.zeros(2), self.covariance(X)).ellipse(level, n_points)


@dataclass(frozen=True)
class Gaussian2D:
    """A 2-D normal N(mean, cov). Used to draw and measure credible regions."""

    mean: np.ndarray
    cov: np.ndarray

    @staticmethod
    def _radius2(level: float) -> float:
        """c = -2 log(1 - level): the chi-square quantile with 2 dof."""
        return -2.0 * np.log(1.0 - level)

    def ellipse(self, level: float = 0.95, n_points: int = 200) -> np.ndarray:
        """Boundary {u : (u - mean)^T cov^{-1} (u - mean) = c}, shape (2, n_points).

        The unit circle stretched by sqrt(c * Lambda) along the eigenvectors V
        of cov. If cov has rank 1, one axis has length 0: a segment.
        """
        lam, V = np.linalg.eigh(self.cov)
        lam = np.clip(lam, 0.0, None)
        angle = np.linspace(0.0, 2.0 * np.pi, n_points)
        circle = np.vstack([np.cos(angle), np.sin(angle)])
        return self.mean[:, None] + np.sqrt(self._radius2(level)) * V @ (
            np.sqrt(lam)[:, None] * circle)

    def area(self, level: float = 0.95) -> float:
        """Area of the credible ellipse: pi * c * sqrt(det cov)."""
        return float(np.pi * self._radius2(level) * np.sqrt(max(np.linalg.det(self.cov), 0.0)))


class DataGivenTheta:
    """The distribution of the observations Y = (Y_1, ..., Y_n) given a parameter t.

    Each observation is  Y_i = f(x_i, t) + z_t(x_i) + eps_i,  with
    z_t ~ GP(0, K_z) (the prior on the bias) and eps_i ~ N(0, v) (noise).
    Adding the two independent Gaussians gives

        Y | t  ~  N( f(x, t),  K_z + v I ).

    This is the likelihood p(Y | t) in pi(t | Y) (paper Section 3.1; see
    orthogonal_gp_regression.md, Section 2.3). K&O'H and Plumlee differ ONLY
    in K_z. Figure 2 draws its 95% region at t = theta.
    """

    def __init__(self, model: ComputerModel, prior: GaussianProcessPrior,
                 X: np.ndarray, noise_var: float, t: float):
        self.model = model
        self.prior = prior
        self.X = X
        self.noise_var = noise_var
        self.t = t

    def mean(self) -> np.ndarray:
        """f(x, t): the model prediction."""
        return self.model.f(self.X, self.t)

    def covariance(self) -> np.ndarray:
        """K_z + v I: bias uncertainty plus noise."""
        return self.prior.covariance(self.X) + self.noise_var * np.eye(len(self.X))

    def log_likelihood(self, Y: np.ndarray) -> float:
        """log p(Y | t) = -1/2 r^T K^{-1} r - 1/2 log det(2 pi K),   r = Y - f(x, t)."""
        K, r = self.covariance(), Y - self.mean()
        return float(-0.5 * r @ np.linalg.solve(K, r)
                     - 0.5 * np.linalg.slogdet(2 * np.pi * K)[1])

    def region(self) -> Gaussian2D:
        """The 2-D normal of (Y_1, Y_2), for drawing (two inputs only)."""
        return Gaussian2D(self.mean(), self.covariance())


class ScaledKernel(Kernel):
    """k(x, x') = scale * base(x, x'): changes sigma^2, keeps the shape."""

    def __init__(self, base: Kernel, scale: float):
        self.base = base
        self.scale = scale

    def __call__(self, x, x_prime):
        return self.scale * self.base(x, x_prime)


class BiasScaleLikelihood:
    """log p(Y | t, sigma^2) as a function of the bias scale sigma^2 alone.

    Every prior in this example has covariance sigma^2 * C with a FIXED shape
    C (its covariance at sigma^2 = 1). This holds for eq. (6) too: h_t and H_t
    both scale with sigma^2, so h_t H_t^{-1} h_t does as well. Hence

        Y | t, sigma^2  ~  N( f(x, t),  sigma^2 C + v I ).

    Rotate into the eigenbasis of C (C = V Lambda V^T). The components
    a_k = V_k^T (Y - f(x, t)) are independent, a_k ~ N(0, sigma^2 lambda_k + v):

        log p = -1/2 sum_k [ a_k^2 / (sigma^2 lambda_k + v)
                             + log 2 pi (sigma^2 lambda_k + v) ].

    A direction with lambda_k = 0 -- one the orthogonal prior forbids -- does
    not depend on sigma^2 at all: only noise can explain the residual there.
    """

    def __init__(self, data: DataGivenTheta, Y: np.ndarray, sigma2_ref: float):
        C = data.prior.covariance(data.X) / sigma2_ref
        lam, V = np.linalg.eigh(C)
        self.lam = np.clip(lam, 0.0, None)
        self.a2 = (V.T @ (Y - data.mean())) ** 2
        self.v = data.noise_var

    @classmethod
    def from_parts(cls, lam: np.ndarray, a2: np.ndarray, v: float) -> BiasScaleLikelihood:
        """Build it directly from the eigenvalues lam of C, the squared rotated
        residuals a2, and the noise variance v (when C is shared by many t)."""
        obj = cls.__new__(cls)
        obj.lam, obj.a2, obj.v = lam, a2, v
        return obj

    def __call__(self, sigma2: np.ndarray | float) -> np.ndarray:
        """log p(Y | t, sigma^2), vectorised over sigma^2."""
        s = np.atleast_1d(sigma2)[:, None] * self.lam[None, :] + self.v
        return np.sum(-0.5 * (self.a2 / s + np.log(2 * np.pi * s)), axis=1)

    def mle(self, sigma2_grid: np.ndarray | None = None) -> float:
        """sigma^2 that maximises log p, by brute force on a log-spaced grid."""
        grid = np.logspace(-5, 1, 6001) if sigma2_grid is None else sigma2_grid
        return float(grid[np.argmax(self(grid))])

    def mle_rank1(self) -> float:
        """Closed form when C has exactly one non-zero eigenvalue lambda.

        Only the term with lambda > 0 depends on sigma^2. With s = sigma^2
        lambda + v, maximising -1/2 [a^2 / s + log s] gives s = a^2, so

            sigma^2_hat = max(0, (a^2 - v) / lambda):

        the variance along the allowed line is the squared residual along
        that line, minus the part the noise already explains.
        """
        k = int(np.argmax(self.lam))
        return float(max(0.0, (self.a2[k] - self.v) / self.lam[k]))


# =============================================================================
# 6. Handling the bias scale sigma^2, and the posterior of t
# =============================================================================
def logsumexp(a: np.ndarray) -> float:
    """log(sum(exp(a))), computed without overflow."""
    m = float(np.max(a))
    return m + float(np.log(np.sum(np.exp(a - m))))


class Sigma2Treatment(ABC):
    """How the bias scale sigma^2 is removed from p(Y | t, sigma^2).

    The posterior of t needs p(Y | t), with no sigma^2 in it. Two ways:
      * integrate sigma^2 out against a prior (fully Bayesian):
            p(Y | t) = integral of p(Y | t, sigma^2) pi(sigma^2) d sigma^2
      * plug in an estimate of sigma^2 (profile, type-II ML style).

    Integrals are done on a grid in u = log sigma^2, where the integrand is
    smooth and spans many orders of magnitude: d sigma^2 = sigma^2 du, so a
    density pi(sigma^2) becomes pi(e^u) e^u in u.

    Why NOT the plain Jeffreys prior pi(sigma^2) ~ 1/sigma^2 on (0, inf):
    with noise v > 0, p(Y | t, sigma^2) tends to the noise-only likelihood,
    a positive constant, as sigma^2 -> 0. Against 1/sigma^2 that integral
    diverges (like log sigma^2) for EVERY t: the posterior is improper, and
    any cut-off eps -> 0 makes it forget the bias prior altogether.
    """

    name: str     # short key, used on the command line
    label: str    # for plots and printouts

    #: Grid in u = log sigma^2 used by the integrating treatments.
    U_GRID = np.linspace(np.log(1e-6), np.log(1e2), 4001)

    @abstractmethod
    def log_evidence(self, likelihood: BiasScaleLikelihood) -> float:
        """log p(Y | t), with sigma^2 removed. `likelihood` is for one t."""

    def _integrate(self, likelihood: BiasScaleLikelihood, log_prior_u: np.ndarray,
                   u: np.ndarray) -> float:
        """log of  sum_i p(Y | t, e^{u_i}) pi_u(u_i) du  on an evenly spaced u grid."""
        du = u[1] - u[0]
        return logsumexp(likelihood(np.exp(u)) + log_prior_u) + float(np.log(du))


class LogUniformSigma2(Sigma2Treatment):
    """Jeffreys' 1/sigma^2, restricted to a range [low, high] so it is proper:

        pi(sigma^2) = 1 / (sigma^2 log(high / low)),    low <= sigma^2 <= high.

    In u = log sigma^2 this is simply UNIFORM on [log low, log high]: every
    order of magnitude of sigma^2 is equally likely a priori. The range is a
    modelling choice and is stated explicitly.
    """

    name = "loguniform"

    def __init__(self, low: float = 1e-3, high: float = 10.0):
        self.low, self.high = low, high
        self.label = f"log-uniform σ² on [{low:g}, {high:g}]"

    def log_evidence(self, likelihood):
        u = np.linspace(np.log(self.low), np.log(self.high), 2001)
        log_prior_u = np.full_like(u, -np.log(np.log(self.high / self.low)))
        return self._integrate(likelihood, log_prior_u, u)


class InverseGammaSigma2(Sigma2Treatment):
    """A proper inverse-gamma prior on sigma^2:

        pi(sigma^2) = beta^alpha / Gamma(alpha) (sigma^2)^(-alpha-1) exp(-beta / sigma^2).

    The factor exp(-beta / sigma^2) vanishes fast as sigma^2 -> 0, which
    removes the Jeffreys divergence. Defaults: alpha = 2, beta = 3/25, so the
    prior's mode beta / (alpha + 1) is the paper's sigma^2 = 1/25 and its mean
    beta / (alpha - 1) is 3/25: centred on Section 3.2 but wide.
    """

    name = "invgamma"

    def __init__(self, alpha: float = 2.0, beta: float = 3 / 25):
        self.alpha, self.beta = alpha, beta
        self.label = f"inverse-gamma σ² (α = {alpha:g}, β = {beta:g})"

    def log_evidence(self, likelihood):
        u = self.U_GRID
        # log of pi(e^u) e^u
        log_prior_u = (self.alpha * np.log(self.beta) - math.lgamma(self.alpha)
                       - self.alpha * u - self.beta * np.exp(-u))
        return self._integrate(likelihood, log_prior_u, u)


class ProfileSigma2(Sigma2Treatment):
    """Plug in the maximum-likelihood sigma^2 for each candidate t:

        log p(Y | t)  ~  max over sigma^2 of  log p(Y | t, sigma^2).

    No prior on sigma^2; this is how GP hyperparameters are usually fitted
    (type-II ML, as in step 4). It ignores the uncertainty in sigma^2.
    """

    name = "profile"
    label = "profile σ² (ML for each t)"

    def log_evidence(self, likelihood):
        sigma2 = np.exp(self.U_GRID)
        return float(np.max(likelihood(sigma2)))


class ParameterPosterior:
    """pi(t | Y) on a grid of candidates t, with a uniform prior on Theta:

        log pi(t | Y) = const + log p(Y | t).

    For each candidate t: build the prior on the bias for that t, form
    p(Y | t, sigma^2), remove sigma^2 with the chosen treatment, then
    normalise over the grid so the density integrates to 1.
    """

    def __init__(self, example: Section32Example,
                 prior_for: Callable[[float], GaussianProcessPrior],
                 treatment: Sigma2Treatment, t_grid: np.ndarray):
        self.t = t_grid
        self.treatment = treatment
        ex = example
        self.log_evidence = np.array([
            treatment.log_evidence(BiasScaleLikelihood(
                ex.data_given_theta(prior_for(t), t), ex.observation, ex.sigma2_ref))
            for t in t_grid])
        w = np.exp(self.log_evidence - self.log_evidence.max())
        self.density = w / np.trapezoid(w, t_grid)

    def _cdf(self) -> np.ndarray:
        dt = np.diff(self.t)
        c = np.concatenate([[0.0], np.cumsum(0.5 * (self.density[1:] + self.density[:-1]) * dt)])
        return c / c[-1]

    def mode(self) -> float:
        return float(self.t[np.argmax(self.density)])

    def mean(self) -> float:
        return float(np.trapezoid(self.t * self.density, self.t))

    def sd(self) -> float:
        return float(np.sqrt(np.trapezoid((self.t - self.mean()) ** 2 * self.density, self.t)))

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        """Equal-tailed credible interval."""
        c = self._cdf()
        lo, hi = (1 - level) / 2, (1 + level) / 2
        return float(np.interp(lo, c, self.t)), float(np.interp(hi, c, self.t))


# =============================================================================
# 7. The example of Section 3.2, wired together
# =============================================================================
class Section32Example:
    """All the objects of Section 3.2, built once and shared by every step script."""

    #: Candidate parameter values shown in step 2b (theta of loss #2 is added).
    CANDIDATES = (-0.5, -0.25, 0.15, 0.3, 0.5)

    #: Standard deviation of the observation noise eps. ASSUMED: the value in
    #: the Figure 2 caption was not legible in our copy of the paper.
    NOISE_SD = 0.05

    def __init__(self):
        self.model = PlumleeToyModel()
        self.system = TrueSystem(x=np.array([1.0, 2.0]), y=np.array([2.3, 3.9]))
        x = self.system.x

        # The base prior on the bias: K&O'H use it for every t.
        self.base_kernel = TwoPointKernel(sigma2=1 / 25, rho=0.75)
        self.koh_prior = GaussianProcessPrior(self.base_kernel)

        # Losses. Each weighted loss owns the measure its orthogonal prior will use.
        self.loss_koh = RKHSNormLoss(self.model, self.system, self.base_kernel)
        self.loss_1 = WeightedSquaredLoss(
            self.model, self.system, DiscreteMeasure(xi=x, w=np.array([1.0, 0.0])),
            name="Loss #1 (only x1)", color=COLOR_LOSS1)
        self.loss_2 = WeightedSquaredLoss(
            self.model, self.system, DiscreteMeasure(xi=x, w=np.array([1.0, 1.0])),
            name="Loss #2 (x1 and x2)", color=COLOR_LOSS2)
        self.losses = [self.loss_koh, self.loss_1, self.loss_2]
        self.thetas = {loss.name: loss.best_theta() for loss in self.losses}

        # The covariances printed in Section 3.2 of the paper, for comparison.
        # The loss #2 matrix is printed WITHOUT the 1/25 factor; we assume it
        # was dropped: with it, all three covariances in Section 3.2 have the
        # same total variance (trace) 2/25.
        self.paper_priors = {
            self.loss_1.name: GaussianProcessPrior(MatrixKernel(
                x, (1 / 25) * np.array([[0.0, 0.0], [0.0, 2.0]]))),
            self.loss_2.name: GaussianProcessPrior(MatrixKernel(
                x, (1 / 25) * np.array([[1.528, -0.849], [-0.849, 0.472]]))),
        }

        # One noisy observation of the truth: the star of Figure 2.
        rng = np.random.default_rng(2017)
        self.observation = self.system.y + self.NOISE_SD * rng.standard_normal(2)

    def data_given_theta(self, prior: GaussianProcessPrior, t: float) -> DataGivenTheta:
        """Y | t ~ N(f(x, t), K_z + v I) for a given prior on the bias."""
        return DataGivenTheta(self.model, prior, self.system.x, self.NOISE_SD**2, t)

    def orthogonal_kernel(self, loss: WeightedSquaredLoss, t: float) -> OrthogonalKernel:
        """Plumlee's kernel r_t for candidate t, using the SAME measure as the loss."""
        return OrthogonalKernel(self.base_kernel, self.model, loss.measure, t)

    def orthogonal_prior(self, loss: WeightedSquaredLoss, t: float) -> GaussianProcessPrior:
        """Plumlee's prior on z_t for candidate t: z_t ~ GP(0, r_t)."""
        return GaussianProcessPrior(self.orthogonal_kernel(loss, t))

    @property
    def sigma2_ref(self) -> float:
        """The bias scale used in Section 3.2: sigma^2 = 1/25."""
        return self.base_kernel.sigma2

    def with_sigma2(self, prior: GaussianProcessPrior, sigma2: float) -> GaussianProcessPrior:
        """The same prior shape, rescaled from sigma^2 = 1/25 to `sigma2`."""
        return GaussianProcessPrior(ScaledKernel(prior.kernel, sigma2 / self.sigma2_ref))

    @staticmethod
    def fmt_matrix(M: np.ndarray) -> str:
        """Format a 2x2 matrix multiplied by 25, to compare with the paper's (1/25)(...)."""
        M = 25 * M
        return f"(1/25) [[{M[0, 0]: .3f}, {M[0, 1]: .3f}], [{M[1, 0]: .3f}, {M[1, 1]: .3f}]]"

