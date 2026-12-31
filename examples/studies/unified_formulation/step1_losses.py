"""
Step 1 - Losses, best parameters, and where orthogonality comes from
====================================================================

The model is wrong, so "the true parameter" only exists once we DEFINE it:
theta is the minimiser of a chosen loss. Three losses, three thetas:

    Kennedy & O'Hagan  L(t) = z_t^T Sigma^{-1} z_t   (uses the prior on the bias)
    Loss #1            L(t) = (y(x1) - f(x1, t))^2
    Loss #2            L(t) = (y(x1) - f(x1, t))^2 + (y(x2) - f(x2, t))^2

At a minimum the slope of L is zero, and for a squared-error loss that slope
is (up to -2) the inner product <df/dt, z_t>_W. So at theta the bias is
orthogonal to the model's gradient. Figures:

    step1a  each loss over Theta, with its minimiser
    step1b  the model as a curve in output space; the bias arrow at theta is
            perpendicular to the curve (in the loss's metric W)
    step1c  the mismatch <df/dt, z_t>_W next to -1/2 dL/dt: the same function

Plain-language companion: orthogonality_condition.md

Run with:   uv run --group examples python examples/studies/unified_formulation/step1_losses.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from section32_core import (
    COLOR_MODEL,
    COLOR_TEXT,
    FIGURE_DIR,
    CalibrationLoss,
    Section32Example,
)


class Step1:
    """Step 1: the losses over Theta, the model in output space, the mismatch."""

    def __init__(self, example: Section32Example):
        self.ex = example
        self.model = example.model
        self.system = example.system
        self.losses: list[CalibrationLoss] = example.losses
        self.thetas = example.thetas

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
                             arrowprops={"arrowstyle": "->", "color": loss.color, "lw": 1.5})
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

    def run(self) -> None:
        """Print the numbers and save the figures of step 1."""
        ex = self.ex
        model, system, loss_koh, loss_2 = ex.model, ex.system, ex.loss_koh, ex.loss_2
        print("=" * 78 + "\nSTEP 1 - Losses, best parameters, orthogonality\n" + "=" * 78)
        print("Best parameter under each loss   (paper: -0.108, 0.241, 0.022)")
        for loss in ex.losses:
            print(f"  {loss.name:32s} theta = {ex.thetas[loss.name]: .4f}")

        print("\nOrthogonality check:  <df/dt(x, theta), z_theta>_W  for each loss")
        for loss in ex.losses:
            theta = ex.thetas[loss.name]
            z = system.bias(model, theta)
            g = model.df_dt(system.x, theta)
            print(f"  {loss.name}")
            print(f"    z_theta      = ({z[0]: .4f}, {z[1]: .4f})")
            print(f"    df/dt        = ({g[0]: .4f}, {g[1]: .4f})"
                  + ("      paper: (1.249, 2.248)" if loss is loss_2 else ""))
            print(f"    <df/dt, z>_W = {loss.mismatch(theta): .2e}   (zero up to grid resolution)")

        # The KOH bias is orthogonal in ITS metric (Sigma^-1), not in the plain one.
        theta = ex.thetas[loss_koh.name]
        z = system.bias(model, theta)
        g = model.df_dt(system.x, theta)
        print(f"  ... but for {loss_koh.name}, the plain dot product df/dt . z = {g @ z: .3f}")

        self.losses_over_theta().savefig(FIGURE_DIR / "step1a_losses.png", dpi=150)
        self.output_space().savefig(FIGURE_DIR / "step1b_output_space.png", dpi=150)
        self.mismatch_over_theta().savefig(FIGURE_DIR / "step1c_mismatch.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step1(Section32Example()).run()
    plt.show()


if __name__ == "__main__":
    main()
