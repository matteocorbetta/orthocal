"""
Step 1 - Two outputs that prefer different parameters
=====================================================

So far the model had one output. Now a run returns two curves in different units, a
temperature and a pressure drop, and ONE parameter t acts on both (two_output_toy.py).
The model is imperfect, and each output alone would choose a different t.

theta is the t that minimises the SUM of the two losses, each output divided by its
typical size. So orthogonality is one condition on the sum (multi_output_core.py):

    pull of the temperature on t  +  pull of the pressure drop on t  =  0,

where "pull" is the inner product <g_j, z_j> of gradient and bias. We compare three
priors for the bias:

    K&O'H       no condition
    separate    each pull is zero: Plumlee's prior, applied to each output by itself
    summed      the pulls cancel: what the definition of theta really says

The size and lengthscale of the bias, the noise and the gradient are all known here.

Figures:
    step1a  the two outputs, their losses, and what theta depends on
    step1b  what each prior allows
    step1c  the posterior for one truth, with three pairs of instruments
    step1d  the same for 200 truths

What to look for
----------------
* 1a, bottom left: the sum has its lowest point between the two others. It is closer to
  the temperature, which reacts more strongly to t.
* 1a, bottom right: theta moves when one output counts more. The scales are a choice, and
  belong to the definition of theta. No amount of data can make that choice for us.
* 1b, left: each dot is one possible bias. K&O'H allows any pair of pulls, the separate
  conditions only (0, 0), the summed condition a line: one output up, the other down.
* 1b, right: the summed condition correlates the two outputs, although they were
  independent to begin with. If one pulls up, the other has to pull down.
* 1c, 1d are the important ones.
    - Same precision: separate and summed give practically the SAME posterior. The
      mistake in the separate prior does not show.
    - One output measured better: the separate prior goes close to the value which THAT
      output prefers, and is very sure of it. theta is in its 90% region 13% of the time, or
      even 4%. The summed prior stays at theta (94% and 89%).

  Why? The separate prior says that both outputs want the same t. So it takes the
  disagreement for noise, and trusts the output with the better instrument. The summed
  prior knows that they may disagree. The scales decide the compromise, not the
  instruments:

      separate    the most precise INSTRUMENT decides what theta is
      summed      our LOSS decides what theta is; the instruments only decide how well
                  we know it

* K&O'H is never wrong here, but its posterior is 6 to 14 times wider than the summed one.

CAVEATS. The bias is drawn from the summed prior, so that prior has an advantage by
construction. But this is not an arbitrary choice: ANY bias left at the minimum of the
loss satisfies the summed condition, and almost none satisfies the separate ones. The example
in 1a and 1c was chosen because its outputs disagree clearly (1.5 times the typical
amount); 1d shows all of them.

Run with (one line):
    uv run --group examples python
        examples/studies/multioutput_objective/step1_two_outputs.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from multi_output_core import (
    ConstraintRule,
    NoConstraint,
    SeparateConstraints,
    SummedConstraint,
)
from two_output_toy import TwoOutputToy

FIGURE_DIR = Path(__file__).resolve().parent / "figures"

COLOR_TEXT, COLOR_MUTED, COLOR_GRID = "#191919", "#666666", "#e7e7e7"
#: one colour per output
OUTPUT_COLORS = ("#c2397a", "#257de0")
#: one colour per rule; grey is the reference without orthogonality
RULES: tuple[tuple[ConstraintRule, str], ...] = (
    (NoConstraint(), "#666666"), (SeparateConstraints(), "#f47230"),
    (SummedConstraint(), "#00b894"))
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#257de0", "#f0efec", "#d63a3a"])

#: noise of (temperature, pressure drop), as a fraction of the typical size
NOISES = {"same precision": (0.1, 0.1),
          "precise temperature": (0.02, 0.1),
          "precise pressure drop": (0.1, 0.02)}
T_GRID = np.linspace(0.4, 1.6, 2401)


def posteriors(rule: ConstraintRule, noise: tuple[float, float], seeds: range) -> np.ndarray:
    """pi(t | Y) on T_GRID for a flat prior, one row per data set; each row sums to 1."""
    toy = TwoOutputToy()
    Y = toy.measure_noisily(toy.truths(seeds), noise, seeds)
    likelihood = toy.likelihood(rule, noise)
    J = np.array([likelihood(Y, np.array([t])) for t in T_GRID]).T
    p = np.exp(J - J.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


class Step1:
    """Step 1: the summed condition against separate ones."""

    SEEDS = range(200)
    EXAMPLE = 2                         # the truth of figures 1a and 1c
    WORKERS = 5

    def __init__(self):
        self.toy = TwoOutputToy()
        self.truths = self.toy.truths(self.SEEDS)
        self.preferred = np.array([self._preferred(y) for y in self.truths])
        self.posterior: dict[tuple[str, str], np.ndarray] = {}

    def _losses(self, truth: np.ndarray) -> np.ndarray:
        """The loss of each output on T_GRID, shape (T, 2)."""
        loss = self.toy.loss(truth)
        return np.array([loss.per_output(np.array([t])) for t in T_GRID])

    def _preferred(self, truth: np.ndarray) -> np.ndarray:
        """The best t for each output alone."""
        return T_GRID[np.argmin(self._losses(truth), axis=0)]

    @staticmethod
    def _style(ax: Axes) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=COLOR_GRID, lw=0.8)
        ax.set_axisbelow(True)

    # ---- numbers ------------------------------------------------------------------
    def _compute(self) -> None:
        with ProcessPoolExecutor(self.WORKERS) as pool:
            jobs = {(rule.name, case): pool.submit(posteriors, rule, noise, self.SEEDS)
                    for rule, _ in RULES for case, noise in NOISES.items()}
            self.posterior = {key: job.result() for key, job in jobs.items()}

    def _summary(self, rule: str, case: str) -> tuple[np.ndarray, np.ndarray, float]:
        """Posterior mean and sd for each data set, and the share of data sets with theta
        in the central 90% of the posterior."""
        p = self.posterior[rule, case]
        mean = p @ T_GRID
        sd = np.sqrt(np.maximum(p @ T_GRID**2 - mean**2, 0))
        below = p[:, T_GRID <= self.toy.theta[0]].sum(axis=1)
        return mean, sd, float(np.mean((below > 0.05) & (below < 0.95)))

    def _print(self) -> None:
        d = self.preferred - self.toy.theta
        print(f"\n  Best t for each output alone, minus theta (sd over {len(d)} truths): "
              f"temperature {d[:, 0].std():.3f}, pressure drop {d[:, 1].std():.3f}")
        print(f"  Example: temperature alone {self.preferred[self.EXAMPLE, 0]:.3f}, "
              f"pressure drop alone {self.preferred[self.EXAMPLE, 1]:.3f}, "
              f"both {self.toy.theta[0]:.3f}")
        print(f"\n  {'':36s}{'theta in 90% region':>20s}{'posterior sd':>15s}{'rms error':>12s}")
        for case in NOISES:
            for rule, _ in RULES:
                mean, sd, share = self._summary(rule.name, case)
                error = np.sqrt(np.mean((mean - self.toy.theta) ** 2))
                print(f"  {case:24s}{rule.name:12s}{share:20.2f}{np.median(sd):15.4f}{error:12.4f}")

    # ---- figures ------------------------------------------------------------------
    def one_parameter_two_wishes(self) -> Figure:
        """The two outputs, their losses, and how theta depends on the scales."""
        toy, truth = self.toy, self.truths[self.EXAMPLE]
        Y = toy.measure_noisily(self.truths, NOISES["same precision"], self.SEEDS)[self.EXAMPLE]
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 9), constrained_layout=True)
        for j, ax in enumerate(axes[0]):
            ax.plot(toy.x, truth[:, j], color=COLOR_TEXT, lw=1.4, ls="--", label="reality")
            ax.plot(toy.X, Y[:, j], "o", ms=5.5, color=COLOR_MUTED, mec="white",
                    label="measurements")
            ax.plot(toy.x, toy.model.f(toy.x, toy.theta)[:, j], color="#00b894", lw=2,
                    label=f"model at θ = {toy.theta[0]:.2f}")
            for k, color in enumerate(OUTPUT_COLORS):
                t = self.preferred[self.EXAMPLE, k]
                ax.plot(toy.x, toy.model.f(toy.x, np.array([t]))[:, j], color=color, lw=2,
                        label=f"model at t = {t:.2f}, best for the {toy.model.names[k]}")
            ax.set_title(toy.model.names[j].capitalize(), fontsize=11, color=COLOR_TEXT)
            ax.set_ylabel(f"{toy.model.names[j]} [{toy.model.units[j]}]")
            ax.set_xlabel("operating point x")
        axes[0, 1].legend(fontsize=9, frameon=False)
        self._losses_panel(axes[1, 0], truth)
        self._weights_panel(axes[1, 1], truth)
        for ax in axes.flat:
            self._style(ax)
        fig.suptitle("Step 1a - One parameter, two outputs, two different wishes",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    def _losses_panel(self, ax: Axes, truth: np.ndarray) -> None:
        losses = self._losses(truth)
        curves = [*zip(losses.T, OUTPUT_COLORS, self.toy.model.names),
                  (losses.sum(axis=1), "#00b894", "sum")]
        for values, color, name in curves:
            ax.plot(T_GRID, values, color=color, lw=2, label=name)
            ax.plot(T_GRID[np.argmin(values)], values.min(), "o", ms=9, color=color, mec="white")
        ax.set_xlim(0.7, 1.3)
        ax.set_ylim(0, 0.6)
        ax.set_xlabel("t")
        ax.set_ylabel("loss, in scaled units")
        ax.set_title("The loss of each output, and their sum (dots: lowest point)", fontsize=11,
                     color=COLOR_TEXT)
        ax.legend(fontsize=9, frameon=False, loc="upper center")

    def _weights_panel(self, ax: Axes, truth: np.ndarray) -> None:
        losses, share = self._losses(truth), np.linspace(0, 1, 201)
        best = T_GRID[np.argmin(losses @ np.array([share, 1 - share]), axis=0)]
        ax.plot(share, best, color=COLOR_TEXT, lw=2)
        ax.plot(0.5, best[100], "o", ms=10, color="#00b894", mec="white")
        ax.annotate("our choice:\nequal weights after scaling", (0.5, best[100]), (0, 28),
                    textcoords="offset points", fontsize=9, color=COLOR_TEXT, ha="center",
                    va="bottom")
        low, high = best.min(), best.max()
        ax.set_ylim(low - 0.1 * (high - low), high + 0.25 * (high - low))
        ax.set_xlabel("weight of the temperature (0: only the pressure drop counts)")
        ax.set_ylabel("θ")
        ax.set_title("θ depends on how much each output counts", fontsize=11, color=COLOR_TEXT)

    def what_is_allowed(self) -> Figure:
        """The pulls allowed by each rule, and the correlations between the outputs."""
        toy, m = self.toy, len(self.toy.x)
        G, w = toy.scaled_gradient(toy.theta), toy.measure.w
        fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.9), constrained_layout=True)
        ax = axes[0]
        for rule, color in RULES:
            pull = np.einsum("m,mq,nmq->nq", w, G[:, :, 0], toy.draw_bias(rule, self.SEEDS))
            single = isinstance(rule, SeparateConstraints)
            ax.plot(*pull.T, "o", ms=11 if single else 5, color=color, mec="white", mew=0.6,
                    zorder=4 if single else 3, label=rule.name)
        ax.axhline(0, color=COLOR_MUTED, lw=0.8)
        ax.axvline(0, color=COLOR_MUTED, lw=0.8)
        ax.set_xlabel("pull of the temperature on t")
        ax.set_ylabel("pull of the pressure drop on t")
        ax.set_title(f"{len(self.SEEDS)} biases drawn from each prior", fontsize=11,
                     color=COLOR_TEXT)
        ax.legend(fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14),
                  ncol=3)
        self._style(ax)
        for ax, (rule, _) in zip(axes[1:], RULES):
            C = toy.prior(rule).covariance(toy.x, G)
            sd = np.sqrt(np.diag(C))
            image = ax.imshow(C / np.outer(sd, sd), cmap=DIVERGING, vmin=-1, vmax=1)
            ax.axhline(m - 0.5, color="white", lw=2)
            ax.axvline(m - 0.5, color="white", lw=2)
            ax.set_xticks([m / 2, 3 * m / 2], toy.model.names)
            ax.set_yticks([m / 2, 3 * m / 2], toy.model.names, rotation=90, va="center")
            ax.tick_params(length=0)
            ax.set_title(f"{rule.name}: correlations of the bias", fontsize=11, color=COLOR_TEXT)
        fig.colorbar(image, ax=axes[1:], shrink=0.8, label="prior correlation")
        fig.suptitle("Step 1b - What each prior allows at θ. Summed: the outputs may pull on t, "
                     "if the pulls cancel", fontsize=12, color=COLOR_TEXT)
        return fig

    def posterior_example(self) -> Figure:
        """pi(t | Y) for one truth, when one output is measured better than the other."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
        for ax, (case, noise) in zip(axes, NOISES.items()):
            for rule, color in RULES:
                density = self.posterior[rule.name, case][self.EXAMPLE]
                ax.plot(T_GRID, density / density.max(), color=color, lw=2,
                        label=f"posterior, {rule.name}")
            ax.axvline(self.toy.theta[0], color=COLOR_TEXT, lw=1.4, ls="--", label="θ (true)")
            for t, color, name in zip(self.preferred[self.EXAMPLE], OUTPUT_COLORS,
                                      self.toy.model.names):
                ax.axvline(t, color=color, lw=1.4, ls=":", label=f"best for the {name} alone")
            ax.set_xlim(0.75, 1.25)
            ax.set_title(f"{case.capitalize()}\nnoise: {noise[0]:.0%} and {noise[1]:.0%} of the "
                         "typical size", fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("t")
            self._style(ax)
        axes[0].set_ylabel("posterior density (highest point = 1)")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=6,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 1c - One truth, three pairs of instruments", fontsize=12,
                     color=COLOR_TEXT)
        return fig

    def disagreement(self) -> Figure:
        """Error of the posterior against how much the two outputs disagree."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True, constrained_layout=True)
        gap = self.preferred[:, 1] - self.preferred[:, 0]
        for ax, case in zip(axes, NOISES):
            for rule, color in RULES[1:]:
                mean, sd, share = self._summary(rule.name, case)
                ax.errorbar(gap, mean - self.toy.theta, yerr=1.645 * sd, fmt="o", ms=5,
                            color=color, mec="white", mew=0.6, lw=1, alpha=0.85,
                            label=f"{rule.name}: θ in the 90% region: {share:.2f}")
            ax.axhline(0, color=COLOR_TEXT, lw=1.2, ls="--")
            ax.set_title(case.capitalize(), fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("disagreement: best t for the pressure drop\nminus best t for the "
                          "temperature")
            ax.legend(fontsize=9, frameon=False, loc="upper left")
            self._style(ax)
        axes[0].set_ylabel("posterior mean − θ  (bars: 90% region)")
        fig.suptitle(f"Step 1d - Who wins when the outputs disagree? ({len(self.SEEDS)} truths)",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    # ---- run ------------------------------------------------------------------------
    def run(self) -> None:
        """Print the numbers and save the figures of step 1."""
        print("\n" + "=" * 78 + "\nSTEP 1 - Two outputs that prefer different parameters\n"
              + "=" * 78)
        self._compute()
        self._print()
        for figure, name in ((self.one_parameter_two_wishes, "step1a_two_wishes"),
                             (self.what_is_allowed, "step1b_what_is_allowed"),
                             (self.posterior_example, "step1c_posterior"),
                             (self.disagreement, "step1d_disagreement")):
            figure().savefig(FIGURE_DIR / f"{name}.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step1().run()
    plt.show()


if __name__ == "__main__":
    main()
