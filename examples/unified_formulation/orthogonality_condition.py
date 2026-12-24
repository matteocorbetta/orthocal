"""
Orthogonality condition in Bayesian calibration -- Plumlee (2017), Section 3.2
==============================================================================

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

This script is built in steps:
    Step 1 (this version): the computer model, the data, the three losses,
            the three "best" thetas, and a numerical check of orthogonality.
    Step 2 (next):         the kernel / Gaussian-process prior on z_theta.
    Step 3 (next):         the orthogonal kernel, eq. (6), and Figure 2.

Run with:   uv run --group examples python examples/unified_formulation/orthogonality_condition.py
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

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
# 3. Losses: each one is a different DEFINITION of the "best" parameter theta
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

        L(t) = sum_i mu_i * ( y(x_i) - f(x_i, t) )^2,        W = diag(mu).

    The weights mu_i say how much we care about each input.
      * loss #1:  mu = (1, 0)  -> only x1 counts
      * loss #2:  mu = (1, 1)  -> both inputs count equally (plain dot product)

    Orthogonality (from the base class) reads

        sum_i mu_i * df/dt(x_i, theta) * z_theta(x_i) = 0,

    which is Theorem 1 of the paper, for two points.
    """

    def __init__(self, model, system, mu, name, color):
        super().__init__(model, system)
        self.mu = np.asarray(mu, dtype=float)
        self.name = name
        self.color = color

    @property
    def W(self):
        return np.diag(self.mu)


class RKHSNormLoss(CalibrationLoss):
    """Kennedy & O'Hagan-type definition of theta (Section 2.2, eq. (7)):

        L(t) = z_t^T  Sigma^{-1}  z_t,        W = Sigma^{-1},

    where Sigma is the PRIOR covariance of the bias. With
    Sigma = (1/25) [[1, 0.75], [0.75, 1]] this is, up to a positive constant,

        z1^2 - 1.5 z1 z2 + z2^2          (exactly eq. (7) in the paper).

    It also gives an orthogonality condition, but in the Sigma^{-1} metric,
    so the "best" theta depends on the prior: the circularity Plumlee
    criticises (the prior on the bias defines the parameter the bias
    depends on).
    """

    name = "Kennedy & O'Hagan (RKHS norm)"
    color = COLOR_KOH

    def __init__(self, model, system, Sigma):
        super().__init__(model, system)
        self.Sigma = np.asarray(Sigma, dtype=float)

    @property
    def W(self):
        return np.linalg.inv(self.Sigma)


# =============================================================================
# 4. Pictures
# =============================================================================
class Step1Plots:
    """Figures for step 1: the losses over Theta, and the model in output space."""

    def __init__(self, model: ComputerModel, system: TrueSystem,
                 losses: list[CalibrationLoss], thetas: dict[str, float]):
        self.model = model
        self.system = system
        self.losses = losses
        self.thetas = thetas

    def losses_over_theta(self) -> Figure:
        """One panel per loss: L(t) for t in Theta, with its minimiser theta."""
        t_grid = np.linspace(*self.model.Theta, 2001)
        fig, axes = plt.subplots(1, len(self.losses), figsize=(13, 3.8),
                                 sharex=True, constrained_layout=True)
        for ax, loss in zip(axes, self.losses):
            theta = self.thetas[loss.name]
            ax.plot(t_grid, [loss(t) for t in t_grid], color=loss.color, lw=2)
            ax.axvline(theta, color=loss.color, lw=1, ls=":")
            ax.plot(theta, loss(theta), "o", color=loss.color, ms=8,
                    mec="white", mew=2, zorder=3)
            ax.annotate(f"θ ≈ {theta:.3f}", (theta, loss(theta)),
                        xytext=(14, 45), textcoords="offset points",
                        color=COLOR_TEXT, fontsize=10)
            ax.set_title(loss.name, fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("t")
            ax.set_ylim(bottom=0)
        axes[0].set_ylabel("L(t)")
        fig.suptitle("Step 1a - Three losses, three definitions of the best parameter θ",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    def output_space(self) -> Figure:
        """The model as a CURVE in the (y(x1), y(x2)) plane.

        Each t gives one point (f(x1, t), f(x2, t)). Sweeping t over Theta
        traces the dashed curve: every output pair the model can produce.
        The truth (star) is off the curve -- that gap is the bias.
        Each loss picks a different point on the curve as "closest".
        """
        t_grid = np.linspace(*self.model.Theta, 2001)
        x1, x2 = self.system.x
        curve = self.model.f(x1, t_grid), self.model.f(x2, t_grid)

        fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(12, 5.4),
                                               constrained_layout=True)
        for ax in (ax_full, ax_zoom):
            ax.plot(*curve, ls="--", color=COLOR_MODEL, lw=1.5,
                    label="model curve  t ↦ (f(x1,t), f(x2,t))")
            ax.plot(*self.system.y, "*", color=COLOR_TEXT, ms=14,
                    label="truth  (y(x1), y(x2)) = (2.3, 3.9)", zorder=4)
            for loss in self.losses:
                theta = self.thetas[loss.name]
                p = self.model.f(self.system.x, theta)
                ax.plot(*p, "o", color=loss.color, ms=9, mec="white", mew=2,
                        zorder=5, label=f"{loss.name}:  θ ≈ {theta:.3f}")
            ax.set_xlabel("output at x1 = 1")
            ax.set_ylabel("output at x2 = 2")
            ax.set_aspect("equal")

        # Mark a few t values along the curve so the parametrisation is visible.
        for t in (-3, -2, -1, 0, 1, 2, 3):
            p = self.model.f(self.system.x, t)
            ax_full.plot(*p, ".", color=COLOR_MODEL, ms=6)
            ax_full.annotate(f"t={t}", p, xytext=(5, -10), textcoords="offset points",
                             fontsize=8, color=COLOR_MODEL)
        ax_full.set_title("Whole parameter space Θ = [-π, π]", fontsize=11)

        # Zoom on the data. For each theta draw:
        #   * the bias vector z_theta, from f(., theta) to the truth (arrow), and
        #   * the vector W df/dt(x, theta) (thick short bar, unit length).
        # Plain df/dt = (df/dt(x1), df/dt(x2)) is the TANGENT of the model
        # curve: moving t a little moves the output along it. Since
        # <df/dt, z>_W = (W df/dt) . z, orthogonality means: every arrow is
        # perpendicular to its own bar.
        half_length = 0.12
        for loss in self.losses:
            theta = self.thetas[loss.name]
            p = self.model.f(self.system.x, theta)
            ax_zoom.annotate("", xy=self.system.y, xytext=p,
                             arrowprops=dict(arrowstyle="->", color=loss.color, lw=1.5))
            d = loss.orthogonal_to(theta)
            d = half_length * d / np.linalg.norm(d)
            ax_zoom.plot([p[0] - d[0], p[0] + d[0]], [p[1] - d[1], p[1] + d[1]],
                         color=loss.color, lw=4, alpha=0.45, solid_capstyle="round")
        ax_zoom.set_xlim(1.65, 2.75)
        ax_zoom.set_ylim(3.45, 4.75)
        ax_zoom.set_title("Zoom.  Arrow: bias z_θ = y − f(·,θ).   Bar: W ∂f/∂t(x,θ)",
                          fontsize=11)
        fig.legend(*ax_zoom.get_legend_handles_labels(), loc="outside lower center",
                   ncol=3, fontsize=9, frameon=False)
        ax_zoom.text(1.68, 4.72,
                     "Every arrow is perpendicular to its bar.\n"
                     "Loss #2: W = I, bar = curve tangent (closest point)\n"
                     "Loss #1: W = diag(1,0), bar horizontal  → z_θ(x1) = 0\n"
                     "K&O'H:  W = Σ⁻¹, bar tilted by the prior",
                     va="top", fontsize=8.5, color=COLOR_TEXT)
        fig.suptitle("Step 1b - The model is a curve in output space; the truth is off it",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    def mismatch_over_theta(self) -> Figure:
        """m(t) = <df/dt(x,t), z_t>_W for every t, next to -(1/2) dL/dt.

        The solid line is the orthogonality mismatch, computed from its
        formula. The hollow markers are the slope of the loss, computed
        by finite differences of L only, with no knowledge of df/dt.
        They lie on top of each other: "slope = 0" and "orthogonal" are the
        same equation.

        m(t) = 0 at every stationary point of L (minima AND maxima), so
        orthogonality is necessary for theta, not sufficient: theta is the
        zero crossing that is the global minimum of L.
        """
        t_grid = np.linspace(*self.model.Theta, 2001)
        t_marks = t_grid[::50]
        h = 1e-5
        fig, axes = plt.subplots(1, len(self.losses), figsize=(13, 4.2),
                                 sharex=True, constrained_layout=True)
        for ax, loss in zip(axes, self.losses):
            theta = self.thetas[loss.name]
            m = np.array([loss.mismatch(t) for t in t_grid])
            half_slope = np.array([-(loss(t + h) - loss(t - h)) / (4 * h) for t in t_marks])

            ax.axhline(0, color=COLOR_MODEL, lw=0.8)
            ax.plot(t_grid, m, color=loss.color, lw=2,
                    label="m(t) = ⟨∂f/∂t, z_t⟩_W")
            ax.plot(t_marks, half_slope, "o", ms=5, mfc="none", mec=COLOR_TEXT, mew=1,
                    label="−½ dL/dt  (finite differences)")

            # All zero crossings = all stationary points of L.
            crossings = np.where(np.diff(np.sign(m)) != 0)[0]
            t_zero = t_grid[crossings]
            ax.plot(t_zero, np.zeros_like(t_zero), "x", color=COLOR_MODEL, ms=7, mew=1.5,
                    label="other stationary points")
            ax.plot(theta, 0, "o", color=loss.color, ms=10, mec="white", mew=2, zorder=5,
                    label="θ  (the zero crossing that is the global min of L)")

            ax.set_title(f"{loss.name}:  θ ≈ {theta:.3f}", fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("t")
        axes[0].set_ylabel("orthogonality mismatch")
        fig.legend(*axes[-1].get_legend_handles_labels(), loc="outside lower center",
                   ncol=4, fontsize=9, frameon=False)
        fig.suptitle("Step 1c - The mismatch ⟨∂f/∂t, z_t⟩_W is −½ the slope of L: "
                     "it crosses zero at θ", fontsize=12, color=COLOR_TEXT)
        return fig


# =============================================================================
# 5. Run step 1
# =============================================================================
def main() -> None:
    model = PlumleeToyModel()
    system = TrueSystem(x=np.array([1.0, 2.0]), y=np.array([2.3, 3.9]))
    Sigma_prior = (1 / 25) * np.array([[1.0, 0.75], [0.75, 1.0]])

    loss_koh = RKHSNormLoss(model, system, Sigma_prior)
    loss_1 = WeightedSquaredLoss(model, system, mu=[1, 0],
                                 name="Loss #1 (only x1)", color=COLOR_LOSS1)
    loss_2 = WeightedSquaredLoss(model, system, mu=[1, 1],
                                 name="Loss #2 (x1 and x2)", color=COLOR_LOSS2)
    losses = [loss_koh, loss_1, loss_2]
    thetas = {loss.name: loss.best_theta() for loss in losses}

    # ---- Numbers to compare against the paper ------------------------------
    print("Best parameter under each loss   (paper: -0.108, 0.241, 0.022)")
    for loss in losses:
        print(f"  {loss.name:32s} theta = {thetas[loss.name]: .4f}")

    # ---- The orthogonality condition, checked numerically ------------------
    print("\nOrthogonality check:  <df/dt(x, theta), z_theta>_W  for each loss")
    for loss in losses:
        theta = thetas[loss.name]
        z = system.bias(model, theta)
        g = model.df_dt(system.x, theta)
        print(f"  {loss.name}")
        print(f"    z_theta      = ({z[0]: .4f}, {z[1]: .4f})")
        print(f"    df/dt        = ({g[0]: .4f}, {g[1]: .4f})"
              + ("      paper: (1.249, 2.248)" if loss is loss_2 else ""))
        print(f"    <df/dt, z>_W = {loss.mismatch(theta): .2e}   (zero up to grid resolution)")

    # The KOH bias is orthogonal in ITS metric (Sigma^-1), not in the plain one:
    theta = thetas[loss_koh.name]
    z = system.bias(model, theta)
    g = model.df_dt(system.x, theta)
    print(f"  ... but for {loss_koh.name}, the plain dot product df/dt . z = {g @ z: .3f}")

    # ---- Figures ------------------------------------------------------------
    FIGURE_DIR.mkdir(exist_ok=True)
    plots = Step1Plots(model, system, losses, thetas)
    plots.losses_over_theta().savefig(FIGURE_DIR / "step1a_losses.png", dpi=150)
    plots.output_space().savefig(FIGURE_DIR / "step1b_output_space.png", dpi=150)
    plots.mismatch_over_theta().savefig(FIGURE_DIR / "step1c_mismatch.png", dpi=150)
    print(f"\nFigures saved to {FIGURE_DIR}")
    plt.show()


if __name__ == "__main__":
    main()
