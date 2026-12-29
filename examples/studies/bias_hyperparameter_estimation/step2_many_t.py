"""
Step 2 - Which hyperparameters to use when we try many t?
=========================================================

Step 1 showed that the best hyperparameters depend on t, and that a wrong t gets an
excuse when they are estimated for it separately. Here we compare three ways to
compute J(t) without knowing them (method: hyperparameter_treatment.py):

    refit at each t        every t is judged with the hyperparameters that suit it
    one shared estimate    find the best t and its hyperparameters, use those for all t
    average over them      every value has a say, in proportion to how well it fits

each with four degrees of knowledge about the measurement noise:

    unknown                anything between 0.01 and 2
    within a factor 2      between 0.05 and 0.2
    known                  0.1, the truth
    trusted, but wrong     0.05: half the truth, and taken as certain

Figures:
    step2a  the posterior of t for one data set
    step2b  are the posteriors honest, and how wide are they?
    step2c  J along a line through the whole box: what a BO would see

What to look for
----------------
* The best t is hardly affected: all treatments make about the same error. What
  changes is how sure we are about it.
* One shared estimate can be badly overconfident when the noise is unknown and
  the measurements are few, or the bias is rough. Then a bias that passes through every
  point, with (almost) no noise, is the "best" explanation. Taken as certain, it says that
  t is known very precisely. The regions that should hold the truth in 90% of the data
  sets hold it in about 10%.
* Averaging does not fall into this trap. It also considers the explanations with noise,
  and its posterior is honest or too wide, never much too narrow.
* So is knowing the noise a REQUIREMENT? No, if we average. It is one if we want to
  use a single shared estimate. It is always useful: with few measurements the posterior
  becomes about half as wide.
* A rough idea of the noise already gives most of that. A wrong value that is trusted
  can do real harm, and most of it where the data are good: with 33 measurements every
  treatment is then too sure of itself. If in doubt, give a range.
* 2c: far from the best t, refitting and averaging make J much less steep than the true
  hyperparameters do. The top stays the same. That may well be easier for a BO.

How it is scored
----------------
For each data set: is the true theta inside the 90% region of the posterior? (The ellipse
from its mean and covariance.) An honest method says yes for about 90% of the data sets.
With 100 data sets, anything from 0.84 to 0.96 is compatible with 0.90.

CAVEATS. The gradient is exact, there are 2 parameters, and the bias really is a draw
from the orthogonal prior. The overconfident posteriors are even narrower than shown
here: their noise estimate stops at the lower end of its range, and their width at the
spacing of the grid of t. The width of the average depends on the ranges we allow.

Run with (one line):
    uv run --group examples python
        examples/studies/bias_hyperparameter_estimation/step2_many_t.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from bias_likelihood import BiasHyperparameters, HyperparameterRange
from bias_toy import BiasToy
from hyperparameter_treatment import (
    AverageOver,
    HyperparameterTreatment,
    KnownHyperparameters,
    RefitAtEachT,
    SharedEstimate,
)

from section32_toy import (  # isort: skip
    COLOR_CENTRAL,
    COLOR_EXACT,
    COLOR_FORWARD,
    COLOR_GP,
    COLOR_GRID,
    COLOR_TEXT,
)

FIGURE_DIR = Path(__file__).resolve().parent / "figures"

#: colour and marker of each treatment
STYLES = {KnownHyperparameters.name: (COLOR_EXACT, "_"),
          RefitAtEachT.name: (COLOR_FORWARD, "s"),
          SharedEstimate.name: (COLOR_CENTRAL, "^"),
          AverageOver.name: (COLOR_GP, "o")}


@dataclass(frozen=True)
class Situation:
    """How much there is to learn from."""

    name: str
    n_data: int
    lengthscale: float

    @property
    def truth(self) -> BiasHyperparameters:
        return BiasHyperparameters(sd=0.3, lengthscale=self.lengthscale, noise_sd=0.1)


class PosteriorGrid:
    """A grid over the whole box Theta (2 parameters), fine around `centre`.

    The spacing grows with the distance from the centre, so that it can show a
    posterior of width 0.01 and still notice probability far away.
    """

    def __init__(self, centre: np.ndarray, size: int = 27, finest: float = 0.03):
        axes = [self._axis(c, size, finest) for c in centre]
        (a, wa), (b, wb) = axes
        self.a, self.wb = a, wb
        self.T = np.array([(p, q) for p in a for q in b])
        self.w = np.outer(wa, wb).ravel()

    @staticmethod
    def _axis(centre: float, size: int, finest: float) -> tuple[np.ndarray, np.ndarray]:
        """Points between -1 and 1, and the length each one stands for."""
        u = np.linspace(*np.arcsinh((np.array([-1, 1]) - centre) / finest), size)
        w = (u[1] - u[0]) * finest * np.cosh(u)
        w[[0, -1]] *= 0.5
        return centre + finest * np.sinh(u), w

    def probabilities(self, J: np.ndarray) -> np.ndarray:
        """Probability of each grid cell, for a flat prior on t. J: (T, data sets)."""
        P = np.exp(J - J.max(axis=0)) * self.w[:, None]
        return P / P.sum(axis=0)


@dataclass
class Score:
    """One treatment in one situation, over many data sets."""

    inside: np.ndarray          # is theta in the 90% region?
    width: np.ndarray           # posterior sd, average of the two parameters
    error: np.ndarray           # distance of the posterior mean from theta

    CHI2_90 = 4.605             # 90% of a chi-square with 2 degrees of freedom

    @classmethod
    def of(cls, P: np.ndarray, T: np.ndarray, theta: np.ndarray) -> Score:
        mean = P.T @ T
        cov = np.einsum("tk,ta,tb->kab", P, T, T) - np.einsum("ka,kb->kab", mean, mean)
        cov += 1e-12 * np.eye(2)            # all the probability in one cell
        d = mean - theta
        distance = np.einsum("ka,kab,kb->k", d, np.linalg.inv(cov), d)
        return cls(distance < cls.CHI2_90, np.sqrt(np.trace(cov, axis1=1, axis2=2) / 2),
                   np.linalg.norm(d, axis=1))


#: What we know about the noise -> the range to search. The grid is coarser than the
#: default one; the tests check that this is enough.
SEARCH = HyperparameterRange(size=(20, 18, 24))
KNOWLEDGE = {"unknown": SEARCH,
             "within a factor 2": SEARCH.with_rough_noise(0.1, 2.0),
             "known": SEARCH.with_known_noise(0.1),
             "trusted, but wrong": SEARCH.with_known_noise(0.05)}
TREATMENTS = (RefitAtEachT, SharedEstimate, AverageOver)


def compare(situation: Situation, knowledge: str, orthogonal: bool, seeds: range
            ) -> dict[str, Score]:
    """All treatments, for one situation and one degree of knowledge of the noise."""
    toy = BiasToy(situation.n_data)
    Y = np.array([toy.draw(situation.truth, seed) for seed in seeds])
    grid = PosteriorGrid(toy.theta)
    candidates = [toy.likelihood(Y, t, orthogonal) for t in grid.T]
    treatments: list[HyperparameterTreatment] = [T(KNOWLEDGE[knowledge]) for T in TREATMENTS]
    if knowledge == "known":
        treatments.insert(0, KnownHyperparameters(situation.truth))
    return {t.name: Score.of(grid.probabilities(t.log_evidence(candidates)), grid.T, toy.theta)
            for t in treatments}


class Step2:
    """Step 2: three ways to deal with unknown hyperparameters."""

    SITUATIONS = (Situation("33 data", 33, 0.1),
                  Situation("9 data", 9, 0.1),
                  Situation("17 data,\nrough bias", 17, 0.03),
                  Situation("17 data,\nsmooth bias", 17, 0.4))
    SEEDS = range(1000, 1100)
    WORKERS = 6

    def __init__(self):
        #: [orthogonal, situation, knowledge, treatment]
        self.scores: dict[tuple[bool, str, str, str], Score] = {}

    @staticmethod
    def _style(ax: Axes) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=COLOR_GRID, lw=0.8)
        ax.set_axisbelow(True)

    def _compute(self) -> None:
        with ProcessPoolExecutor(self.WORKERS) as pool:
            # the slowest first; K&O'H as a reference, for two degrees of knowledge
            jobs = {(o, s.name, k): pool.submit(compare, s, k, o, self.SEEDS)
                    for k in KNOWLEDGE for o in (True, False) for s in self.SITUATIONS
                    if o or k in ("unknown", "known")}
            self.scores = {(*key, name): score for key, job in jobs.items()
                           for name, score in job.result().items()}

    def _print(self) -> None:
        print(f"\n  Over {len(self.SEEDS)} data sets: share with theta in the 90% region | median "
              "posterior sd | rms error of the posterior mean")
        for orthogonal, prior in ((True, "Orthogonal prior"), (False, "K&O'H prior")):
            print(f"\n  {prior:47s}" + "".join(f"{s.name.replace(chr(10), ' '):>26s}"
                                              for s in self.SITUATIONS))
            for knowledge in KNOWLEDGE:
                for name in STYLES:
                    row = [self.scores.get((orthogonal, s.name, knowledge, name))
                           for s in self.SITUATIONS]
                    if row[0] is not None:
                        print(f"  noise {knowledge:19s}{name:22s}" + "".join(
                            f"{r.inside.mean():9.2f} |{np.median(r.width):6.3f} |"
                            f"{np.sqrt(np.mean(r.error**2)):6.3f} " for r in row))

    # ---- figures ----------------------------------------------------------------
    def one_data_set(self) -> Figure:
        """The posterior of t1 for the first data set, 9 measurements."""
        situation = self.SITUATIONS[1]
        toy = BiasToy(situation.n_data)
        Y = toy.draw(situation.truth, self.SEEDS[0])
        # a finer grid than in the comparison, around the shared estimate's best t
        centre = PosteriorGrid(toy.theta)
        start = [toy.likelihood(Y, t, True) for t in centre.T]
        best = centre.T[np.argmax(RefitAtEachT(SEARCH).log_evidence(start))]
        grid = PosteriorGrid(best, size=45, finest=0.012)
        candidates = [toy.likelihood(Y, t, True) for t in grid.T]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True, constrained_layout=True)
        for ax, knowledge in zip(axes, ("unknown", "known")):
            for treatment in (KnownHyperparameters(situation.truth),
                              *(T(KNOWLEDGE[knowledge]) for T in TREATMENTS)):
                P = grid.probabilities(treatment.log_evidence(candidates)[:, None])[:, 0]
                n = len(grid.a)
                marginal = P.reshape(n, n).sum(axis=1)
                cell = grid.w.reshape(n, n).sum(axis=1) / grid.wb.sum()
                reference = isinstance(treatment, KnownHyperparameters)
                ax.plot(grid.a, marginal / cell, lw=2, color=STYLES[treatment.name][0],
                        ls="--" if reference else "-", label=treatment.name)
            shared = SharedEstimate(KNOWLEDGE[knowledge]).estimate(candidates)[0]
            ax.axvline(toy.theta[0], color=COLOR_TEXT, lw=1.2, ls=":", label="true t₁")
            ax.set_xlim(toy.theta[0] - 0.16, toy.theta[0] + 0.16)
            ax.set_yscale("log")
            ax.set_ylim(0.1, 1000)
            ax.set_title(f"Noise {knowledge}\nshared estimate: bias sd {shared.sd:.2f}, "
                         f"lengthscale {shared.lengthscale:.2f}, noise {shared.noise_sd:.2f}",
                         fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("t₁")
            self._style(ax)
        axes[0].set_ylabel("posterior density (log scale)")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 2a - One data set with 9 measurements (orthogonal prior; truth: bias "
                     "sd 0.30, lengthscale 0.10, noise 0.10)", fontsize=12, color=COLOR_TEXT)
        return fig

    def honesty(self) -> Figure:
        """Coverage and width, for each degree of knowledge of the noise."""
        fig, axes = plt.subplots(2, len(KNOWLEDGE), figsize=(15, 7.6), sharex=True,
                                 sharey="row", constrained_layout=True)
        position = np.arange(len(self.SITUATIONS))
        for knowledge, (top, bottom) in zip(KNOWLEDGE, axes.T):
            reference = [self.scores[True, s.name, "known", KnownHyperparameters.name]
                         for s in self.SITUATIONS]
            for shift, T in zip((-0.2, 0, 0.2), TREATMENTS):
                color, marker = STYLES[T.name]
                scores = [self.scores[True, s.name, knowledge, T.name] for s in self.SITUATIONS]
                top.plot(position + shift, [s.inside.mean() for s in scores], ls="",
                         marker=marker, ms=9, mec="white", color=color, label=T.name)
                bottom.plot(position + shift,
                            [np.median(s.width / r.width) for s, r in zip(scores, reference)],
                            ls="", marker=marker, ms=9, mec="white", color=color)
            top.axhspan(0.84, 0.96, color=COLOR_GRID, zorder=0, label="honest: 0.90, within chance")
            bottom.axhline(1, color=COLOR_TEXT, lw=1.2, ls=":")
            top.set_title(f"Noise {knowledge}", fontsize=11, color=COLOR_TEXT)
            top.set_ylim(-0.03, 1.05)
            bottom.set_yscale("log")
            bottom.set_yticks([0.125, 0.25, 0.5, 1, 2, 4], ["1/8", "1/4", "1/2", "1", "2", "4"])
            bottom.minorticks_off()
            bottom.set_xticks(position, [s.name for s in self.SITUATIONS], fontsize=9)
            for ax in (top, bottom):
                self._style(ax)
        axes[0, 0].set_ylabel("share of data sets with θ\nin the 90% region")
        axes[1, 0].set_ylabel("width of the posterior\n(1 = true hyperparameters)")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 2b - Orthogonal prior. Top: is the posterior honest? Bottom: how wide "
                     f"is it? ({len(self.SEEDS)} data sets)", fontsize=12, color=COLOR_TEXT)
        return fig

    def across_the_box(self) -> Figure:
        """J along t1, as a BO would meet it."""
        situation = self.SITUATIONS[0]
        toy = BiasToy(situation.n_data)
        Y = toy.draw(situation.truth, self.SEEDS[0])
        line = np.unique(np.concatenate([np.linspace(-1, 1, 81), np.linspace(0.2, 0.4, 41)]))
        T = np.column_stack([line, np.full(len(line), toy.theta[1])])
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True, constrained_layout=True)
        for ax, orthogonal, title in zip(axes, (True, False), ("Orthogonal", "K&O'H")):
            candidates = [toy.likelihood(Y, t, orthogonal) for t in T]
            for treatment in (KnownHyperparameters(situation.truth),
                              *(method(SEARCH) for method in TREATMENTS)):
                J = treatment.log_evidence(candidates)
                ax.plot(line, J.max() - J, lw=2, color=STYLES[treatment.name][0],
                        ls="--" if isinstance(treatment, KnownHyperparameters) else "-",
                        label=treatment.name)
            ax.set_yscale("symlog", linthresh=1)
            ax.set_ylim(3000, 0)
            ax.set_yticks([0, 1, 10, 100, 1000], ["0", "−1", "−10", "−100", "−1000"])
            ax.set_title(title, fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("t₁ (t₂ at its true value)")
            self._style(ax)
        axes[0].set_ylabel("J(t) − highest J")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 2c - J across the whole box, one data set with 33 measurements, noise "
                     "unknown", fontsize=12, color=COLOR_TEXT)
        return fig

    # ---- run ----------------------------------------------------------------------
    def run(self) -> None:
        """Print the numbers and save the figures of step 2."""
        print("\n" + "=" * 78 + "\nSTEP 2 - Which hyperparameters to use when we try many t?\n"
              + "=" * 78)
        self._compute()
        self._print()
        for figure, name in ((self.one_data_set, "step2a_one_data_set"),
                             (self.honesty, "step2b_honesty"),
                             (self.across_the_box, "step2c_across_the_box")):
            figure().savefig(FIGURE_DIR / f"{name}.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step2().run()
    plt.show()


if __name__ == "__main__":
    main()
