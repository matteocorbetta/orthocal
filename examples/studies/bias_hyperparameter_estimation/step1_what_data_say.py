"""
Step 1 - Can the data tell us the bias hyperparameters?
=======================================================

gradient_study/ fixed three numbers by hand: the sd and the lengthscale of the bias,
and the noise sd. Here we estimate them from the data, by maximum likelihood (method
and formulas: bias_likelihood.py). The toy has 2 parameters, an exact gradient, and a
bias drawn from the orthogonal prior, so the right answers are known (bias_toy.py).

First at the TRUE t, then at a wrong one, since a calibration has to try many t.

Figures:
    step1a  one data set, three ways to explain it
    step1b  how well the data pin down the lengthscale and the sd
    step1c  estimates over many data sets, against the number of measurements
    step1d  what happens to the estimates when t is wrong

What to look for
----------------
* 1a: the likelihood prefers an explanation that covers what we saw and little else.
* 1b: with 9 measurements even "no bias, all noise" (bottom edge) is an acceptable
  explanation. The estimate alone does not show that; the map does.
* 1b, 1c: the noise is the easy one, once there are a few tens of measurements. The
  lengthscale comes next. The sd stays uncertain, roughly within a factor of 2, however
  densely we measure: one bias curve holds only a few independent wiggles, and
  measuring it more often does not add any.
* 1d is the important one. When t is wrong, the model leaves a misfit, and
  something has to explain it.
    - K&O'H: the BIAS grows and takes it. The fit stays good, so the data hardly
      object to the wrong t.
    - Orthogonal: the bias is not allowed to look like the gradients. The misfit
      ends up in the NOISE.
  So estimating the hyperparameters separately at every t gives each wrong t an excuse.
  The last panel shows how much. Close to the true t it changes little. Further away
  the evidence against a wrong t is much weaker than with the true hyperparameters
  (note the logarithmic scale), for both priors.

CAVEATS. The bias really comes from a GP with the right kind of kernel, and the
gradient is exact. The K&O'H prior is fitted to a bias drawn from the orthogonal one, so
"its" sd has no true value; it is shown for comparison.

Run with (one line):
    uv run --group examples python
        examples/studies/bias_hyperparameter_estimation/step1_what_data_say.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

from bias_likelihood import BiasHyperparameters, HyperparameterRange, MaximumLikelihood
from bias_toy import BiasToy

from section32_toy import (  # isort: skip
    COLOR_EXACT,
    COLOR_FORWARD,
    COLOR_GP,
    COLOR_GRID,
    COLOR_KOH,
    COLOR_TEXT,
)

FIGURE_DIR = Path(__file__).resolve().parent / "figures"

TRUTH = BiasHyperparameters(sd=0.3, lengthscale=0.1, noise_sd=0.1)
NAMES = ("sd of the bias", "lengthscale", "noise sd")
#: orthogonal? -> colour and name
PRIORS = {False: (COLOR_KOH, "K&O'H"), True: (COLOR_GP, "orthogonal")}


def fit_many(n_data: int, orthogonal: bool, seeds: range) -> np.ndarray:
    """Estimates at the true t, one row per data set: sd, lengthscale, noise sd."""
    toy = BiasToy(n_data)
    base = toy.likelihood(toy.model(toy.theta), toy.theta, orthogonal)
    residuals = [toy.draw(TRUTH, seed) - toy.model(toy.theta) for seed in seeds]
    return np.array([astuple(MaximumLikelihood().fit(base.with_residual(e)).psi)
                     for e in residuals])


def fit_at_wrong_t(offset: float, orthogonal: bool, seeds: range, n_data: int) -> np.ndarray:
    """The model is asked at theta + (offset, 0). One row per data set: the estimates, the
    log-likelihood there with estimated hyperparameters, and with the true ones."""
    toy = BiasToy(n_data)
    t = toy.theta + np.array([offset, 0.0])
    base = toy.likelihood(toy.model(t), t, orthogonal)
    rows = []
    for seed in seeds:
        likelihood = base.with_residual(toy.draw(TRUTH, seed) - toy.model(t))
        fit = MaximumLikelihood().fit(likelihood)
        rows.append([*astuple(fit.psi), fit.log_likelihood, likelihood(TRUTH)])
    return np.array(rows)


class Step1:
    """Step 1: what the data say about the hyperparameters."""

    N_DATA = (9, 17, 33, 65)
    SEEDS = range(200)
    OFFSETS = np.array([-0.5, -0.35, -0.2, -0.1, -0.05, -0.02, 0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5])
    OFFSET_SEEDS = range(40)
    OFFSET_N = 33
    WORKERS = 5

    def __init__(self):
        self.estimates: dict[tuple[bool, int], np.ndarray] = {}
        self.wrong_t: dict[bool, np.ndarray] = {}       # [offset, data set, column]

    @staticmethod
    def _style(ax: Axes) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=COLOR_GRID, lw=0.8)
        ax.set_axisbelow(True)

    def _compute(self) -> None:
        with ProcessPoolExecutor(self.WORKERS) as pool:
            many = {(o, n): pool.submit(fit_many, n, o, self.SEEDS)
                    for o in PRIORS for n in self.N_DATA}
            wrong = {o: [pool.submit(fit_at_wrong_t, float(d), o, self.OFFSET_SEEDS,
                                     self.OFFSET_N) for d in self.OFFSETS] for o in PRIORS}
            self.estimates = {key: job.result() for key, job in many.items()}
            self.wrong_t = {o: np.array([job.result() for job in jobs])
                            for o, jobs in wrong.items()}

    def _print(self) -> None:
        truth, search = np.array(astuple(TRUTH)), HyperparameterRange()
        print(f"\n  At the true t: median estimate [10% to 90% of {len(self.SEEDS)} data sets]")
        print("  " + " " * 24 + "".join(f"{name + f' ({v:g})':>26s}"
                                        for name, v in zip(NAMES, truth)) + "   on an edge")
        for (orthogonal, n), v in self.estimates.items():
            q = np.quantile(v, [0.5, 0.1, 0.9], axis=0).T
            edge = np.mean([search.at_edge(BiasHyperparameters(*row)).any() for row in v])
            print(f"  {PRIORS[orthogonal][1]:12s}{n:3d} data    " + "".join(
                f"{f'{a:.2f} [{b:.2f}, {c:.2f}]':>26s}" for a, b, c in q) + f"{edge:12.0%}")
        print(f"\n  At a wrong t ({self.OFFSET_N} data, median of {len(self.OFFSET_SEEDS)} data "
              "sets). Loss: log-likelihood at the true t minus here")
        print(f"  {'':12s}{'t1 off by':>10s}{'sd':>8s}{'length':>8s}{'noise':>8s}"
              f"{'loss, estimated':>18s}{'loss, true psi':>17s}")
        for orthogonal, table in self.wrong_t.items():
            for d, row, lost in zip(self.OFFSETS, table, self._loss(orthogonal)):
                if d >= 0:
                    m = np.median(row, axis=0)
                    print(f"  {PRIORS[orthogonal][1]:12s}{d:10.2f}{m[0]:8.2f}{m[1]:8.2f}{m[2]:8.2f}"
                          f"{np.median(lost[:, 0]):18.1f}{np.median(lost[:, 1]):17.1f}")

    def _loss(self, orthogonal: bool) -> np.ndarray:
        """[offset, data set, (estimated, true psi)]: how much log-likelihood a wrong t costs."""
        table = self.wrong_t[orthogonal][:, :, 3:]
        return table[int(np.argmin(np.abs(self.OFFSETS)))] - table

    # ---- figures ----------------------------------------------------------------
    def three_explanations(self) -> Figure:
        """One data set, explained with three different psi."""
        toy, seed = BiasToy(33), 3
        Y = toy.draw(TRUTH, seed)
        likelihood = toy.likelihood(Y, toy.theta, orthogonal=True)
        best = MaximumLikelihood().fit(likelihood).psi
        truth = toy.draw_bias(TRUTH, np.random.default_rng(seed))
        cases = (("All noise", BiasHyperparameters(0.05, 0.5, float(np.std(likelihood.residual)))),
                 ("Best fit", best),
                 ("A bias that can do anything", BiasHyperparameters(1.0, 0.02, 0.1)))
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True, constrained_layout=True)
        for ax, (title, psi) in zip(axes, cases):
            mean, sd = self._explained_bias(toy, likelihood.residual, psi)
            ax.fill_between(toy.x, mean - 2 * sd, mean + 2 * sd, color=COLOR_GP, alpha=0.2, lw=0,
                            label="bias according to this fit, ± 2 sd")
            ax.plot(toy.x, mean, color=COLOR_GP, lw=2)
            ax.plot(toy.x, truth, color=COLOR_EXACT, lw=1.4, ls="--", label="true bias")
            ax.plot(toy.X, likelihood.residual, "o", ms=5, color=COLOR_FORWARD, mec="white",
                    label="residuals: data − model")
            ax.set_title(f"{title}:  log-likelihood {likelihood(psi):.1f}\n"
                         f"sd {psi.sd:.2f}, lengthscale {psi.lengthscale:.2f}, "
                         f"noise {psi.noise_sd:.2f}", fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("x")
            self._style(ax)
        axes[0].set_ylabel("residual")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 1a - The same residuals, three explanations (orthogonal prior, "
                     "true t)", fontsize=12, color=COLOR_TEXT)
        return fig

    @staticmethod
    def _explained_bias(toy: BiasToy, residual: np.ndarray, psi: BiasHyperparameters
                        ) -> tuple[np.ndarray, np.ndarray]:
        """Mean and sd of the bias on the points of mu, given the residuals."""
        everywhere = BiasToy(len(toy.x))                # X = x: the prior on all points
        C = psi.sd**2 * everywhere.likelihood(everywhere.model(toy.theta), toy.theta, True
                                              ).shape(psi.lengthscale)
        rows = np.searchsorted(toy.x, toy.X)
        K = C[np.ix_(rows, rows)] + psi.noise_sd**2 * np.eye(len(rows))
        gain = np.linalg.solve(K, C[rows]).T
        variance = np.diag(C) - np.sum(gain * C[:, rows], axis=1)
        return gain @ residual, np.sqrt(np.maximum(variance, 0))

    def likelihood_maps(self) -> Figure:
        """Which (lengthscale, sd) fit one data set about as well as the best."""
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharex=True, sharey=True,
                                 constrained_layout=True)
        grid = HyperparameterRange(size=(70, 70, 40))
        sds, lengthscales, _ = grid.axes
        for ax, n in zip(axes, (9, 17, 65)):
            toy = BiasToy(n)
            surface = toy.likelihood(toy.draw(TRUTH, 3), toy.theta, True).on_grid(grid)
            best_noise = surface.max(axis=2)            # the noise at its best for each pair
            ax.contourf(lengthscales, sds, best_noise - best_noise.max(),
                        levels=[-8, -4, -2, -0.5, 0.01],
                        colors=["#dcebfb", "#a9cdf6", "#519ced", "#0e3d7e"])
            ax.plot(TRUTH.lengthscale, TRUTH.sd, "*", ms=17, color=COLOR_EXACT, mec="white",
                    label="truth")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{n} measurements", fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("lengthscale of the bias")
            self._style(ax)
        axes[0].set_ylabel("sd of the bias")
        axes[0].legend(fontsize=9, frameon=False, loc="upper right")
        fig.suptitle("Step 1b - Hyperparameters that explain one data set almost as well as the "
                     "best\n(log-likelihood within 0.5, 2, 4 and 8 of the maximum, dark to light)",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    def recovery(self) -> Figure:
        """Estimates against the number of measurements."""
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), constrained_layout=True)
        for column, (ax, name, truth) in enumerate(zip(axes, NAMES, astuple(TRUTH))):
            for orthogonal, (color, label) in PRIORS.items():
                q = np.array([np.quantile(self.estimates[orthogonal, n][:, column],
                                          [0.1, 0.5, 0.9]) for n in self.N_DATA])
                x = np.array(self.N_DATA) * (1.05 if orthogonal else 0.95)
                ax.errorbar(x, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], color=color,
                            fmt="o", ms=8, mec="white", lw=2, label=label)
            ax.axhline(truth, color=COLOR_EXACT, lw=1.2, ls=":", label="truth")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.xaxis.set_major_locator(FixedLocator(self.N_DATA))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.set_title(name, fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("number of measurements")
            self._style(ax)
        axes[0].set_ylabel("estimate")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
                   fontsize=9, frameon=False)
        fig.suptitle(f"Step 1c - Estimates at the true t, over {len(self.SEEDS)} data sets "
                     "(median, and 10% to 90%)", fontsize=12, color=COLOR_TEXT)
        return fig

    def wrong_parameter(self) -> Figure:
        """Who absorbs the misfit, and how much evidence is lost."""
        fig, (bias, noise, lost) = plt.subplots(1, 3, figsize=(14.5, 5), constrained_layout=True)
        for orthogonal, (color, label) in PRIORS.items():
            table = self.wrong_t[orthogonal]
            for ax, column in ((bias, 0), (noise, 2)):
                low, middle, high = np.quantile(table[:, :, column], [0.1, 0.5, 0.9], axis=1)
                ax.fill_between(self.OFFSETS, low, high, color=color, alpha=0.15, lw=0)
                ax.plot(self.OFFSETS, middle, color=color, lw=2, label=label)
            for column, ls, how in ((1, "--", "true hyperparameters"),
                                    (0, "-", "estimated at each t")):
                lost.plot(self.OFFSETS, np.median(self._loss(orthogonal)[:, :, column], axis=1),
                          color=color, ls=ls, lw=2, label=f"{label}, {how}")
        for ax, truth, title in ((bias, TRUTH.sd, "The bias sd we estimate"),
                                 (noise, TRUTH.noise_sd, "The noise sd we estimate")):
            ax.axhline(truth, color=COLOR_EXACT, lw=1.2, ls=":", label="truth")
            ax.set_yscale("log")
            ax.set_title(title, fontsize=11, color=COLOR_TEXT)
            ax.legend(fontsize=9, frameon=False)
        lost.set_yscale("symlog", linthresh=1)
        lost.set_ylim(-0.5, None)
        lost.set_title("The evidence against a wrong t\n(log-likelihood lost)", fontsize=11,
                       color=COLOR_TEXT)
        lost.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12),
                    ncol=2)
        for ax in (bias, noise, lost):
            ax.set_xlabel("error in t₁")
            self._style(ax)
        fig.suptitle("Step 1d - When t is wrong, who takes the blame? K&O'H: the bias. "
                     f"Orthogonal: the noise.\n({self.OFFSET_N} measurements; median, and 10% to "
                     f"90% of {len(self.OFFSET_SEEDS)} data sets)", fontsize=12, color=COLOR_TEXT)
        return fig

    # ---- run ----------------------------------------------------------------------
    def run(self) -> None:
        """Print the numbers and save the figures of step 1."""
        print("\n" + "=" * 78 + "\nSTEP 1 - Can the data tell us the bias hyperparameters?\n"
              + "=" * 78)
        self._compute()
        self._print()
        for figure, name in ((self.three_explanations, "step1a_three_explanations"),
                             (self.likelihood_maps, "step1b_likelihood_maps"),
                             (self.recovery, "step1c_recovery"),
                             (self.wrong_parameter, "step1d_wrong_t")):
            figure().savefig(FIGURE_DIR / f"{name}.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step1().run()
    plt.show()


if __name__ == "__main__":
    main()
