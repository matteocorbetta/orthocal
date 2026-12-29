"""
Step 2 - The prior on the bias: Kennedy & O'Hagan vs Plumlee's eq. (6)
======================================================================

The bias z_t = y - f(., t) is unknown, so Bayesian calibration puts a GP
prior on it, one prior per candidate t.

    Kennedy & O'Hagan:  z_t ~ GP(0, r)      the same prior for every t
    Plumlee:            z_t ~ GP(0, r_t)    r_t = r - h_t H_t^{-1} h_t   (eq. 6)

r_t is the base GP conditioned on ell_t(z) = 0, where ell_t(z) measures how
much of z points along the gradient df/dt(., t). Every sample of GP(0, r_t)
is orthogonal to the gradient. Figures:

    step2a  the prior at theta, in the (z(x1), z(x2)) plane: K&O'H keep a full
            2-D cloud, Plumlee squashes it onto the line perpendicular to
            W df/dt (eq. (6) and the paper's printed matrices overlaid)
    step2b  loss #2: each candidate t gets its own line; only at t = theta
            does the bias that t leaves lie on it

Math companion: orthogonal_gp_regression.md, sections 2, 4 and 5.

Run with:   uv run --group examples python examples/studies/unified_formulation/step2_orthogonal_prior.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from section32_core import (
    COLOR_KOH,
    COLOR_MODEL,
    COLOR_TEXT,
    FIGURE_DIR,
    Section32Example,
)


class Step2:
    """Step 2: the prior on the bias, drawn in the (z(x1), z(x2)) plane.

    Every point of this plane is a possible bias vector. A prior is a cloud
    of plausible points; we draw its 95% region and some samples from it.
    """

    def __init__(self, example: Section32Example):
        self.ex = example
        self.X = example.system.x

    def _axes_style(self, ax, lim):
        ax.axhline(0, color=COLOR_MODEL, lw=0.6)
        ax.axvline(0, color=COLOR_MODEL, lw=0.6)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xlabel("bias at x1,  z(x1)")
        ax.set_ylabel("bias at x2,  z(x2)")

    def _koh_ellipse(self, ax):
        ax.plot(*self.ex.koh_prior.ellipse_2d(self.X), ls="--", color=COLOR_KOH, lw=1.5,
                label="K&O'H prior, 95% (the same for every t)")

    def _gradient_and_line(self, ax, direction, lim):
        """Arrow along W df/dt, and the line of biases perpendicular to it."""
        d = direction / np.linalg.norm(direction)
        perp = np.array([-d[1], d[0]])
        s = np.array([-2 * lim, 2 * lim])
        ax.plot(perp[0] * s, perp[1] * s, ":", color=COLOR_TEXT, lw=1,
                label="biases with ℓ_t(z) = 0  (perpendicular to W ∂f/∂t)")
        ax.annotate("", xy=0.3 * lim * d, xytext=(0, 0),
                    arrowprops={"arrowstyle": "->", "color": COLOR_TEXT, "lw": 1.5})
        ax.annotate("W ∂f/∂t", 0.3 * lim * d, xytext=(4, 4), textcoords="offset points",
                    fontsize=9, color=COLOR_TEXT)

    def priors_at_theta(self) -> Figure:
        """One panel per loss: the prior on the bias at its own theta."""
        ex, X, lim = self.ex, self.X, 0.85
        rng = np.random.default_rng(0)
        fig, axes = plt.subplots(1, 3, figsize=(15, 7.2), constrained_layout=True)

        # Kennedy & O'Hagan: the base prior, a full 2-D cloud.
        ax = axes[0]
        theta = ex.thetas[ex.loss_koh.name]
        S = ex.koh_prior.sample(X, 300, rng)
        ax.plot(S[:, 0], S[:, 1], ".", color=COLOR_KOH, ms=3, alpha=0.5,
                label="300 samples from the prior")
        self._koh_ellipse(ax)
        ax.plot(*ex.system.bias(ex.model, theta), "*", color=COLOR_TEXT, ms=13,
                label="actual bias z_θ = y − f(·, θ)")
        ax.set_title(f"{ex.loss_koh.name}\nθ ≈ {theta:.3f}:  prior r, full 2-D",
                     fontsize=10.5)

        # Plumlee: the orthogonal prior (eq. 6) for losses #1 and #2.
        for ax, loss in zip(axes[1:], (ex.loss_1, ex.loss_2)):
            theta = ex.thetas[loss.name]
            prior = ex.orthogonal_prior(loss, theta)
            S = prior.sample(X, 300, rng)
            self._koh_ellipse(ax)
            self._gradient_and_line(ax, loss.orthogonal_to(theta), lim)
            ax.plot(*ex.paper_priors[loss.name].ellipse_2d(X), color=loss.color, lw=9,
                    alpha=0.2, solid_capstyle="round",
                    label="paper's §3.2 covariance, 95%")
            ax.plot(*prior.ellipse_2d(X), color=loss.color, lw=4, alpha=0.8,
                    solid_capstyle="round", label="orthogonal prior r_θ, eq. (6), 95%")
            ax.plot(S[:, 0], S[:, 1], ".", color=COLOR_TEXT, ms=3, alpha=0.5,
                    label="300 samples from r_θ")
            ax.plot(*ex.system.bias(ex.model, theta), "*", color=COLOR_TEXT, ms=13,
                    label="actual bias z_θ = y − f(·, θ)")
            ax.set_title(f"{loss.name}\nθ ≈ {theta:.3f}:  prior r_θ, squashed onto a line",
                         fontsize=10.5)

        for ax in axes:
            self._axes_style(ax, lim)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8,
                      frameon=False)
        fig.suptitle("Step 2a - The prior on the bias at θ:  K&O'H keep the full cloud; "
                     "Plumlee keeps only biases orthogonal to the gradient",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    def each_candidate_gets_its_own_prior(self, candidates) -> Figure:
        """Loss #2. One panel per candidate t: Plumlee's prior for that t,
        and the bias that t would actually leave, z_t = y - f(., t)."""
        ex, X, lim = self.ex, self.X, 1.2
        loss = ex.loss_2
        theta = ex.thetas[loss.name]
        fig, axes = plt.subplots(2, 3, figsize=(14, 10), constrained_layout=True)
        for ax, t in zip(axes.flat, candidates):
            prior = ex.orthogonal_prior(loss, t)
            z = ex.system.bias(ex.model, t)
            self._koh_ellipse(ax)
            self._gradient_and_line(ax, loss.orthogonal_to(t), lim)
            ax.plot(*prior.ellipse_2d(X), color=loss.color, lw=4, alpha=0.8,
                    solid_capstyle="round", label="Plumlee prior r_t for this t, 95%")
            ax.annotate("", xy=z, xytext=(0, 0),
                        arrowprops={"arrowstyle": "->", "color": COLOR_MODEL, "lw": 1})
            ax.plot(*z, "o", color=COLOR_TEXT, ms=8, label="bias left by t:  z_t = y − f(·, t)")
            is_theta = np.isclose(t, theta)
            ax.set_title(f"t = {t:+.3f}{'  = θ' if is_theta else ''}\n"
                         f"ℓ_t(z_t) = {ex.orthogonal_kernel(loss, t).ell(z):+.3f}",
                         fontsize=11, color=COLOR_TEXT, fontweight="bold" if is_theta else None)
            self._axes_style(ax, lim)
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside lower center",
                   ncol=2, fontsize=9.5, frameon=False)
        fig.suptitle("Step 2b - Loss #2: each candidate t gets a prior built from its own "
                     "gradient.\nOnly at t = θ does the bias t leaves lie on its own line "
                     "(ℓ_t(z_t) = 0)", fontsize=12, color=COLOR_TEXT)
        return fig

    def run(self) -> None:
        """Print the numbers and save the figures of step 2."""
        ex = self.ex
        X = ex.system.x
        rng = np.random.default_rng(1)
        print("\n" + "=" * 78 + "\nSTEP 2 - The prior on the bias\n" + "=" * 78)
        print(f"Base kernel at the inputs (K&O'H prior, every t):  "
              f"{ex.fmt_matrix(ex.base_kernel(X, X))}")

        for loss in (ex.loss_1, ex.loss_2):
            theta = ex.thetas[loss.name]
            prior = ex.orthogonal_prior(loss, theta)
            k = ex.orthogonal_kernel(loss, theta)
            g, h = k.gradient(), k.h(X)
            print(f"\n  {loss.name},  theta = {theta:.4f},  weights w = {loss.measure.w}")
            print(f"    g = df/dt(xi, theta)          = ({g[0]:.3f}, {g[1]:.3f})")
            print(f"    H = Var(ell(z)), base prior   = {k.H():.4f}")
            print(f"    h(x) = Cov(ell(z), z(x))      = ({h[0]:.4f}, {h[1]:.4f})")
            print(f"    r_theta, eq. (6)              = {ex.fmt_matrix(prior.covariance(X))}")
            print(f"    paper's Section 3.2 matrix    = "
                  f"{ex.fmt_matrix(ex.paper_priors[loss.name].covariance(X))}")

            # "Almost surely orthogonal": ell(z) over many prior samples.
            ell_base = k.ell(ex.koh_prior.sample(X, 10_000, rng))
            ell_orth = k.ell(prior.sample(X, 10_000, rng))
            print(f"    ell(z) over 10,000 samples:  base prior sd = {ell_base.std():.3f} "
                  f"(sqrt(H) = {np.sqrt(k.H()):.3f});  orthogonal prior max|ell| = "
                  f"{np.abs(ell_orth).max():.1e}")

        theta_2 = ex.thetas[ex.loss_2.name]
        candidates = sorted(ex.CANDIDATES + (theta_2,))
        print("\n  Loss #2, one prior per candidate t (orthogonal_gp_regression.md, §2.4):")
        print(f"    {'t':>7}  {'g_t':>16}  {'Plumlee prior r_t':>42}  "
              f"{'bias z_t':>18}  {'ell_t(z_t)':>10}")
        for t in candidates:
            prior = ex.orthogonal_prior(ex.loss_2, t)
            k = ex.orthogonal_kernel(ex.loss_2, t)
            g, z = k.gradient(), ex.system.bias(ex.model, t)
            print(f"    {t:+7.3f}  ({g[0]:.3f}, {g[1]:.3f})  {ex.fmt_matrix(prior.covariance(X)):>42}"
                  f"  ({z[0]:+.3f}, {z[1]:+.3f})  {k.ell(z):+10.3f}")

        self.priors_at_theta().savefig(FIGURE_DIR / "step2a_priors_at_theta.png", dpi=150)
        self.each_candidate_gets_its_own_prior(candidates).savefig(
            FIGURE_DIR / "step2b_prior_per_candidate.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step2(Section32Example()).run()
    plt.show()


if __name__ == "__main__":
    main()
