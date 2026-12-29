"""
Step 3 - Figure 2 of the paper: the distribution of (Y1, Y2) given theta
========================================================================

Integrating the bias out of  Y_i = f(x_i, t) + z_t(x_i) + eps_i  gives

    Y | t  ~  N( f(x, t),  K_z + v I ),

the likelihood p(Y | t). K&O'H and Plumlee differ only in K_z, the prior
covariance of the bias. Figure 2 draws its 95% region at t = theta for:

    (a) K&O'H:  K_z = base kernel r
    (b) loss #1 and (c) loss #2:  K_z from eq. (6) AND the paper's printed
        Section 3.2 matrices, overlaid

The orthogonal regions are much thinner: they exclude biases the definition
of theta forbids. The noise sd is ASSUMED (0.05): the value in the paper's
caption was not legible in our copy.

Run with:   uv run --group examples python examples/studies/unified_formulation/step3_figure2.py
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
    CalibrationLoss,
    GaussianProcessPrior,
    Section32Example,
)


class Step3:
    """Figure 2 of the paper: the distribution of (Y1, Y2) given theta.

    Same output plane as step 1b. In each panel:
      * grey arrows   -- the loss's pull toward its optimum (pull_toward_optimum)
      * dashed curve  -- every output the model can make, t -> (f(x1,t), f(x2,t))
      * dark circle   -- f(., theta), the model at the best parameter
      * ellipses      -- 95% region of (Y1, Y2) given theta
      * star          -- one noisy observation (y(x1) + eps1, y(x2) + eps2)
    """

    XLIM = (1.25, 3.15)
    YLIM = (3.05, 5.25)

    def __init__(self, example: Section32Example):
        self.ex = example

    def _background(self, ax, loss: CalibrationLoss):
        P1, P2 = np.meshgrid(np.linspace(*self.XLIM, 16), np.linspace(*self.YLIM, 18))
        D = loss.pull_toward_optimum(np.stack([P1, P2], axis=-1))
        n = np.hypot(D[..., 0], D[..., 1]) + 1e-12          # unit arrows: direction only
        ax.quiver(P1, P2, D[..., 0] / n, D[..., 1] / n, color=COLOR_MODEL, alpha=0.35,
                  angles="xy", scale_units="xy", scale=12, width=0.003)

    def _common(self, ax, loss: CalibrationLoss, theta: float):
        ex = self.ex
        t_grid = np.linspace(*ex.model.Theta, 2001)
        self._background(ax, loss)
        ax.plot(ex.model.f(1.0, t_grid), ex.model.f(2.0, t_grid), "--", color=COLOR_MODEL,
                lw=1.3, label="model curve  t ↦ (f(x1,t), f(x2,t))")
        ax.plot(*ex.model.f(ex.system.x, theta), "o", color=COLOR_TEXT, ms=8, zorder=6,
                label="f(·, θ)")
        ax.plot(*ex.observation, "*", color=COLOR_TEXT, ms=13, zorder=6,
                label="one noisy observation  y + ε")
        ax.set_xlim(*self.XLIM)
        ax.set_ylim(*self.YLIM)
        ax.set_aspect("equal")
        ax.set_xlabel("Y1  (output at x1 = 1)")
        ax.set_ylabel("Y2  (output at x2 = 2)")

    def figure2(self, koh_prior: GaussianProcessPrior | None = None,
                eq6_priors: dict[str, GaussianProcessPrior] | None = None,
                paper_priors: dict[str, GaussianProcessPrior] | None = None,
                title: str | None = None) -> Figure:
        """Draw Figure 2. The priors default to those of Section 3.2
        (sigma^2 = 1/25); step 4 passes priors with a fitted sigma^2."""
        ex = self.ex
        koh_prior = koh_prior or ex.koh_prior
        eq6_priors = eq6_priors or {loss.name: ex.orthogonal_prior(loss, ex.thetas[loss.name])
                                    for loss in (ex.loss_1, ex.loss_2)}
        paper_priors = paper_priors or ex.paper_priors
        title = title or ("Step 3 - Figure 2: distribution of (Y1, Y2) given the true θ.  "
                          f"Noise sd = {ex.NOISE_SD} (assumed).  Grey arrows: pull of each "
                          "loss toward its optimum")
        fig, axes = plt.subplots(1, 3, figsize=(15, 7.6), constrained_layout=True)

        # Kennedy & O'Hagan: the base prior for the bias.
        ax, loss = axes[0], ex.loss_koh
        theta = ex.thetas[loss.name]
        self._common(ax, loss, theta)
        region = ex.data_given_theta(koh_prior, theta).region()
        e = region.ellipse()
        ax.fill(*e, color=COLOR_KOH, alpha=0.15, lw=0)
        ax.plot(*e, color=COLOR_KOH, lw=2, label="95% region, K&O'H prior")
        ax.set_title(f"(a) {loss.name},  θ ≈ {theta:.3f}\n"
                     f"area = {region.area():.3f}", fontsize=10.5)

        # Plumlee: eq. (6) and the paper's printed matrices, overlaid.
        for ax, loss, tag in zip(axes[1:], (ex.loss_1, ex.loss_2), ("(b)", "(c)")):
            theta = ex.thetas[loss.name]
            self._common(ax, loss, theta)
            paper = ex.data_given_theta(paper_priors[loss.name], theta).region()
            eq6 = ex.data_given_theta(eq6_priors[loss.name], theta).region()
            ax.fill(*paper.ellipse(), color=loss.color, alpha=0.2, lw=0)
            ax.plot(*paper.ellipse(), "--", color=loss.color, lw=1.5,
                    label="95% region, paper's §3.2 covariance")
            ax.plot(*eq6.ellipse(), color=loss.color, lw=2.5,
                    label="95% region, orthogonal prior eq. (6)")
            ax.set_title(f"{tag} {loss.name},  θ ≈ {theta:.3f}\n"
                         f"area: eq. (6) = {eq6.area():.3f},  paper = {paper.area():.3f}",
                         fontsize=10.5)

        for ax in axes:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8,
                      frameon=False)
        fig.suptitle(title, fontsize=12, color=COLOR_TEXT)
        return fig

    def run(self) -> None:
        """Print the numbers and save Figure 2."""
        ex = self.ex
        print("\n" + "=" * 78 + "\nSTEP 3 - Figure 2: (Y1, Y2) given theta\n" + "=" * 78)
        print(f"Noise sd = {ex.NOISE_SD} (ASSUMED).  One noisy observation y + eps = "
              f"({ex.observation[0]:.3f}, {ex.observation[1]:.3f})")
        print(f"\n  {'panel':48s} {'95% area':>9}  {'log p(obs | theta)':>18}")
        rows = [(f"{ex.loss_koh.name}", ex.koh_prior, ex.thetas[ex.loss_koh.name])]
        for loss in (ex.loss_1, ex.loss_2):
            theta = ex.thetas[loss.name]
            rows.append((f"{loss.name}, eq. (6)", ex.orthogonal_prior(loss, theta), theta))
            rows.append((f"{loss.name}, paper's matrix", ex.paper_priors[loss.name], theta))
        for label, prior, theta in rows:
            dist = ex.data_given_theta(prior, theta)
            print(f"  {label:48s} {dist.region().area():9.4f}  "
                  f"{dist.log_likelihood(ex.observation):18.2f}")

        self.figure2().savefig(FIGURE_DIR / "step3_figure2.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step3(Section32Example()).run()
    plt.show()


if __name__ == "__main__":
    main()
