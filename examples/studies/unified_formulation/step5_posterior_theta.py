"""
Step 5 - The posterior pi(t | Y), and three ways to handle sigma^2
==================================================================

Steps 3-4 looked at the data GIVEN theta. Inference runs the other way: we
see the data and score every candidate t,

    pi(t | Y)  ~  pi(t) p(Y | t),           pi(t) uniform on Theta,

where p(Y | t) comes from the prior on the bias for candidate t:
    K&O'H:    z_t ~ GP(0, sigma^2 r)      the same prior for every t
    Plumlee:  z_t ~ GP(0, sigma^2 r_t)    eq. (6), built from t's own gradient

p(Y | t, sigma^2) still contains the bias scale sigma^2. Choose how to remove
it with --sigma2 (see section32_core.Sigma2Treatment):

    loguniform  integrate against 1/sigma^2 on [low, high] (bounded Jeffreys)
    invgamma    integrate against an inverse-gamma(alpha, beta) prior
    profile     plug in the maximum-likelihood sigma^2 for each t
    all         the three side by side (default)

(The plain Jeffreys prior 1/sigma^2 on (0, inf) is not offered: with noise
v > 0 it gives an improper posterior.)

What to look for (orthogonal_gp_regression.md, section 6.1): the orthogonal
likelihood penalises the slope of the loss, so the posterior peaks at the
loss's STATIONARY points (marked on the axis). Which of them survive depends
on how strongly large biases are penalised, i.e. on the sigma^2 treatment.

CAVEAT: one observation of two numbers. The point is the mechanism.

Run with:
    uv run --group examples python examples/studies/unified_formulation/step5_posterior_theta.py
    uv run --group examples python examples/studies/unified_formulation/step5_posterior_theta.py --sigma2 invgamma
    uv run --group examples python examples/studies/unified_formulation/step5_posterior_theta.py --sigma2 loguniform --low 1e-2 --high 1
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass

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
    InverseGammaSigma2,
    LogUniformSigma2,
    ParameterPosterior,
    ProfileSigma2,
    Section32Example,
    Sigma2Treatment,
    WeightedSquaredLoss,
)


@dataclass
class PriorChoice:
    """One way of putting a prior on the bias, for every candidate t."""

    label: str
    color: str
    loss: CalibrationLoss                           # whose theta we compare against
    prior_for: Callable[[float], GaussianProcessPrior]


class Step5:
    """Step 5: pi(t | Y) for each prior on the bias and each sigma^2 treatment."""

    T_GRID = np.linspace(-np.pi, np.pi, 1201)

    def __init__(self, example: Section32Example, treatments: list[Sigma2Treatment]):
        self.ex = example
        self.treatments = treatments
        ex = example
        self.choices = [
            PriorChoice("K&O'H prior", COLOR_KOH, ex.loss_koh, lambda t: ex.koh_prior),
            PriorChoice("Plumlee eq. (6), loss #1", ex.loss_1.color, ex.loss_1,
                        lambda t: ex.orthogonal_prior(ex.loss_1, t)),
            PriorChoice("Plumlee eq. (6), loss #2", ex.loss_2.color, ex.loss_2,
                        lambda t: ex.orthogonal_prior(ex.loss_2, t)),
        ]
        self.posteriors = {
            (tr.name, c.label): ParameterPosterior(ex, c.prior_for, tr, self.T_GRID)
            for tr in treatments for c in self.choices}

    def _empirical_stationary_points(self, loss: WeightedSquaredLoss):
        """Zeros of the empirical mismatch  m(t) = sum_j w_j df/dt(x_j, t) (Y_j - f(x_j, t)),
        i.e. where the slope of the loss on the OBSERVED data is zero.
        Returns (valleys, hilltops): m goes + to - at a valley, - to + at a hilltop."""
        ex, t = self.ex, np.linspace(-np.pi, np.pi, 40001)
        x, Y, w = ex.system.x, ex.observation, loss.measure.w
        m = np.sum(w[:, None] * ex.model.df_dt(x[:, None], t)
                   * (Y[:, None] - ex.model.f(x[:, None], t)), axis=0)
        i = np.where(np.diff(np.sign(m)) != 0)[0]
        return t[i[m[i] > 0]], t[i[m[i] < 0]]

    # ---- Figure ---------------------------------------------------------------
    def figure(self) -> Figure:
        """Rows: prior on the bias. Columns: sigma^2 treatment."""
        n_cols = len(self.treatments)
        fig, axes = plt.subplots(3, n_cols, figsize=(5.2 * n_cols + 1, 9.5),
                                 squeeze=False, sharex=True, constrained_layout=True)
        for j, tr in enumerate(self.treatments):
            for i, c in enumerate(self.choices):
                ax, post = axes[i, j], self.posteriors[(tr.name, c.label)]
                theta = self.ex.thetas[c.loss.name]
                ax.fill_between(post.t, post.density, color=c.color, alpha=0.25, lw=0)
                ax.plot(post.t, post.density, color=c.color, lw=2)
                ax.axvline(theta, color=COLOR_TEXT, ls=":", lw=1.2,
                           label=f"θ of this loss ≈ {theta:.3f}")
                if isinstance(c.loss, WeightedSquaredLoss):
                    valleys, hills = self._empirical_stationary_points(c.loss)
                    ax.plot(valleys, np.zeros_like(valleys), "v", color=COLOR_MODEL, ms=7,
                            clip_on=False, label="stationary pts of the loss: valley")
                    ax.plot(hills, np.zeros_like(hills), "^", color=COLOR_MODEL, ms=7,
                            mfc="none", clip_on=False, label="... hilltop")
                lo, hi = post.interval()
                ax.set_title(f"{c.label}\nmode {post.mode():+.3f},  95% [{lo:+.2f}, {hi:+.2f}]",
                             fontsize=9.5)
                ax.set_ylim(bottom=0)
                if i == 2:
                    ax.set_xlabel("candidate t")
                if j == 0:
                    ax.set_ylabel("π(t | Y)")
                ax.legend(fontsize=7.5, frameon=False, loc="upper left")
            axes[0, j].annotate(tr.label, (0.5, 1.32), xycoords="axes fraction", ha="center",
                                fontsize=11, fontweight="bold", color=COLOR_TEXT)
        fig.suptitle("Step 5 - Posterior of the parameter, π(t | Y).  "
                     f"One noisy observation, noise sd = {self.ex.NOISE_SD} (assumed)",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    # ---- Run ------------------------------------------------------------------
    def run(self) -> None:
        """Print posterior summaries and save the figure."""
        ex = self.ex
        print("\n" + "=" * 78 + "\nSTEP 5 - Posterior pi(t | Y)\n" + "=" * 78)
        print(f"Observation y + eps = ({ex.observation[0]:.3f}, {ex.observation[1]:.3f}); "
              "uniform prior on t over Theta")
        for tr in self.treatments:
            print(f"\n  sigma^2: {tr.label}")
            print(f"    {'prior on the bias':28s} {'theta':>7} {'mode':>7} {'mean':>7} "
                  f"{'sd':>6}  {'95% interval':>17}")
            for c in self.choices:
                post = self.posteriors[(tr.name, c.label)]
                lo, hi = post.interval()
                print(f"    {c.label:28s} {ex.thetas[c.loss.name]:+7.3f} {post.mode():+7.3f} "
                      f"{post.mean():+7.3f} {post.sd():6.3f}  [{lo:+6.3f}, {hi:+6.3f}]")
        suffix = "all" if len(self.treatments) > 1 else self.treatments[0].name
        self.figure().savefig(FIGURE_DIR / f"step5_posterior_{suffix}.png", dpi=150)


def treatments_from_args(args: argparse.Namespace) -> list[Sigma2Treatment]:
    """Build the sigma^2 treatment(s) chosen on the command line."""
    available = {
        "loguniform": lambda: LogUniformSigma2(args.low, args.high),
        "invgamma": lambda: InverseGammaSigma2(args.alpha, args.beta),
        "profile": ProfileSigma2,
    }
    names = list(available) if args.sigma2 == "all" else [args.sigma2]
    return [available[name]() for name in names]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sigma2", choices=["loguniform", "invgamma", "profile", "all"],
                   default="all", help="how to handle the bias scale sigma^2 (default: all)")
    p.add_argument("--low", type=float, default=1e-3, help="log-uniform: lower bound")
    p.add_argument("--high", type=float, default=10.0, help="log-uniform: upper bound")
    p.add_argument("--alpha", type=float, default=2.0, help="inverse-gamma: shape")
    p.add_argument("--beta", type=float, default=3 / 25, help="inverse-gamma: scale")
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    FIGURE_DIR.mkdir(exist_ok=True)
    Step5(Section32Example(), treatments_from_args(args)).run()
    plt.show()


if __name__ == "__main__":
    main()
