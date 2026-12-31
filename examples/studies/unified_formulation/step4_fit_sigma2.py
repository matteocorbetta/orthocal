"""
Step 4 - Fitting the bias scale sigma^2 by maximum likelihood
=============================================================

Step 3 used sigma^2 = 1/25 for every prior. But eq. (6) is a CONDITIONED
Gaussian, and conditioning always removes variance: with sigma^2 kept at
1/25, the orthogonal prior is too narrow and misses the observation.

In practice sigma^2 is a hyperparameter, fitted like any GP hyperparameter
(type-II maximum likelihood):

    sigma^2_hat = argmax_{sigma^2}  log p(Y | theta, sigma^2),
    Y | theta, sigma^2 ~ N( f(x, theta),  sigma^2 C + v I ),

where C is the prior's shape (its covariance at sigma^2 = 1). For the
rank-1 orthogonal priors there is a closed form (BiasScaleLikelihood):

    sigma^2_hat = max(0, (a^2 - v) / lambda),

a = residual along the allowed line, lambda = the shape's one non-zero
eigenvalue. The residual in the forbidden direction does not enter at all.

CAVEAT: here sigma^2 is fitted from ONE observation of two numbers. The
estimate is very noisy; the point is the mechanism, not the value.

Figures:
    step4a  log p(Y | theta, sigma^2) against sigma^2, for every prior
    step4b  Figure 2 redrawn with the fitted sigma^2

Math companion: orthogonal_gp_regression.md, section 7.

Run with:   uv run --group examples python examples/studies/unified_formulation/step4_fit_sigma2.py
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from section32_core import (
    COLOR_KOH,
    COLOR_MODEL,
    COLOR_TEXT,
    FIGURE_DIR,
    BiasScaleLikelihood,
    CalibrationLoss,
    GaussianProcessPrior,
    Section32Example,
)
from step3_figure2 import Step3


@dataclass
class Sigma2Fit:
    """One prior at its theta, with sigma^2 fitted to the observation."""

    label: str              # e.g. "Loss #2 (x1 and x2), eq. (6)"
    kind: str               # "koh", "eq6" or "paper"
    loss: CalibrationLoss   # the loss that defines theta (panel and colour)
    theta: float
    prior: GaussianProcessPrior     # at sigma^2 = 1/25
    likelihood: BiasScaleLikelihood
    sigma2_hat: float


class Step4:
    """Step 4: fit sigma^2 for each prior of Figure 2, and redraw it."""

    SIGMA2_GRID = np.logspace(-4, 1, 2001)

    def __init__(self, example: Section32Example):
        self.ex = example
        self.fits = self._fit_all()

    def _fit(self, label, kind, loss, prior) -> Sigma2Fit:
        ex = self.ex
        theta = ex.thetas[loss.name]
        lik = BiasScaleLikelihood(ex.data_given_theta(prior, theta), ex.observation,
                                  ex.sigma2_ref)
        return Sigma2Fit(label, kind, loss, theta, prior, lik, lik.mle())

    def _fit_all(self) -> list[Sigma2Fit]:
        ex = self.ex
        fits = [self._fit(ex.loss_koh.name, "koh", ex.loss_koh, ex.koh_prior)]
        for loss in (ex.loss_1, ex.loss_2):
            theta = ex.thetas[loss.name]
            fits.append(self._fit(f"{loss.name}, eq. (6)", "eq6", loss,
                                  ex.orthogonal_prior(loss, theta)))
            fits.append(self._fit(f"{loss.name}, paper's matrix", "paper", loss,
                                  ex.paper_priors[loss.name]))
        return fits

    def _fitted_prior(self, fit: Sigma2Fit) -> GaussianProcessPrior:
        return self.ex.with_sigma2(fit.prior, fit.sigma2_hat)

    # ---- Figures --------------------------------------------------------------
    def likelihood_profiles(self) -> Figure:
        """log p(Y | theta, sigma^2) against sigma^2, one panel per loss."""
        ex, grid = self.ex, self.SIGMA2_GRID
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True,
                                 constrained_layout=True)
        panels = {ex.loss_koh.name: axes[0], ex.loss_1.name: axes[1], ex.loss_2.name: axes[2]}
        style = {"koh": "-", "eq6": "-", "paper": "--"}
        name = {"koh": "K&O'H prior", "eq6": "eq. (6)", "paper": "paper's matrix"}
        for fit in self.fits:
            ax = panels[fit.loss.name]
            color = COLOR_KOH if fit.kind == "koh" else fit.loss.color
            ax.plot(grid, fit.likelihood(grid), style[fit.kind], color=color, lw=2,
                    label=f"{name[fit.kind]}:  σ̂² = {fit.sigma2_hat:.3f}")
            ax.plot(fit.sigma2_hat, fit.likelihood(fit.sigma2_hat)[0], "o", color=color,
                    ms=8, mec="white", mew=2, zorder=5)
        for ax, loss in zip(axes, (ex.loss_koh, ex.loss_1, ex.loss_2)):
            ax.axvline(ex.sigma2_ref, color=COLOR_MODEL, lw=1, ls=":",
                       label="σ² = 1/25  (used in step 3)")
            ax.set_xscale("log")
            ax.set_ylim(-14, 4)
            ax.set_xlabel("bias scale σ²")
            ax.set_title(f"{loss.name},  θ ≈ {ex.thetas[loss.name]:.3f}", fontsize=10.5)
            ax.legend(fontsize=8.5, frameon=False, loc="lower left")
        for ax in axes[1:]:
            ax.text(0.02, 0.97, "eq. (6) and paper: the SAME curve, shifted.\n"
                    "Both shapes lie on the same line and differ\nonly by a scale, "
                    "which σ² absorbs.", transform=ax.transAxes, va="top", fontsize=8.5,
                    color=COLOR_TEXT)
        axes[0].set_ylabel("log p(observation | θ, σ²)")
        fig.suptitle("Step 4a - Type-II maximum likelihood for σ²: each prior picks the scale "
                     "that best explains the observation", fontsize=12, color=COLOR_TEXT)
        return fig

    def figure2_refit(self) -> Figure:
        """Figure 2 again, every prior at its own fitted sigma^2."""
        by = {(f.loss.name, f.kind): self._fitted_prior(f) for f in self.fits}
        ex = self.ex
        names = (ex.loss_1.name, ex.loss_2.name)
        return Step3(ex).figure2(
            koh_prior=by[(ex.loss_koh.name, "koh")],
            eq6_priors={n: by[(n, "eq6")] for n in names},
            paper_priors={n: by[(n, "paper")] for n in names},
            title="Step 4b - Figure 2 with σ² fitted by maximum likelihood "
                  f"(noise sd = {ex.NOISE_SD}, assumed).  eq. (6) and the paper's "
                  "matrices now coincide.\nFitted from ONE observation: the mechanism, "
                  "not the values")

    # ---- Run ------------------------------------------------------------------
    def run(self) -> None:
        """Print the fits and save the figures of step 4."""
        ex = self.ex
        print("\n" + "=" * 78 + "\nSTEP 4 - Fitting sigma^2 by maximum likelihood\n" + "=" * 78)
        print(f"Observation y + eps = ({ex.observation[0]:.3f}, {ex.observation[1]:.3f}),  "
              f"sigma^2 in step 3 = {ex.sigma2_ref:.3f}\n")
        print(f"  {'prior':40s} {'sigma2_hat':>10} {'closed form':>11} "
              f"{'log p @1/25':>11} {'log p @hat':>10} {'area @1/25':>10} {'area @hat':>9}")
        for fit in self.fits:
            closed = "" if fit.kind == "koh" else f"{fit.likelihood.mle_rank1():.3f}"
            area_ref = ex.data_given_theta(fit.prior, fit.theta).region().area()
            area_hat = ex.data_given_theta(self._fitted_prior(fit), fit.theta).region().area()
            print(f"  {fit.label:40s} {fit.sigma2_hat:10.3f} {closed:>11} "
                  f"{fit.likelihood(ex.sigma2_ref)[0]:11.2f} "
                  f"{fit.likelihood(fit.sigma2_hat)[0]:10.2f} {area_ref:10.3f} {area_hat:9.3f}")

        self.likelihood_profiles().savefig(FIGURE_DIR / "step4a_sigma2_profiles.png", dpi=150)
        self.figure2_refit().savefig(FIGURE_DIR / "step4b_figure2_fitted_sigma2.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step4(Section32Example()).run()
    plt.show()


if __name__ == "__main__":
    main()
