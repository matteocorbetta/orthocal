"""
Step 2 - Every output has its own unknown hyperparameters
=========================================================

In step 1 we knew how large, how smooth and how noisy everything was. Now nobody tells us.
Each output has its own size and lengthscale of the bias, and its own noise: 6 unknowns
for 2 outputs, 3 q in general. We average over them, as in the single-output study. How to
do that without an enormous grid: output_hyperparameters.py.

Three pairs of true hyperparameters (the same for both outputs, different noise,
everything different), and four methods:

    summed, true values        the reference: the hyperparameters are given
    summed, each its own       average over all 6
    summed, one set for all    average over 3, shared by both outputs (in scaled units)
    separate, each its own     the wrong condition of step 1, average over all 6

Figures:
    step2a  is the average computed correctly? Against all 10 million pairs
    step2b  what the data say about each output if t is wrong
    step2c  the posterior for one data set
    step2d  are the posteriors honest? 400 data sets for each case

What to look for
----------------
* 2a: 1024 combinations are enough, IF the guess includes "one output gives way". Without
  it J is right at the top and wrong by up to hundreds of units elsewhere.
* 2b: when t is wrong the pulls cannot cancel, and something has to explain it. Mostly it
  is the pressure drop: its noise grows from 0.15 to 1 or 2. It reacts less to t and is
  measured less well, so ignoring its data costs less. The temperature keeps its noise. Far
  away (t = 0.7) the roles are exchanged. Both biases grow a little as well.
* 2c, 2d: "each its own" loses little: about 10% wider than with the true values.
  theta is in the 90% region 92%, 90% and 85% of the time. The last one is a bit low. On
  400 other data sets the same case gave 90%, so any overconfidence is small.
* "One set for all" finds the same t, but its width is wrong as soon as the outputs differ:
  too narrow in one case (79%), too wide in the other (97%).
* The separate conditions are now wrong EVEN IF both outputs are equally precise (71%; in
  step 1, with known noise, it was 92%). The disagreement has to be explained by noise, and
  with unknown noise one output can be declared "just noisy" and ignored. In 2c, centre,
  the posterior has two peaks: one for each output that could be ignored.

CAVEATS. The bias comes from a GP of the kind we assume, and the gradient is exact. At a wrong t
the noise can reach the end of its allowed range (2 typical sizes), so J there depends on
that limit. It does not matter near the best t. 2 outputs and 1 parameter only; what
happens with more is described in output_hyperparameters.py.

Takes about a minute. Run with (one line):
    uv run --group examples python
        examples/studies/multioutput_objective/step2_own_hyperparameters.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy.interpolate import CubicSpline

from multi_output_core import ConstraintRule, SeparateConstraints, SummedConstraint
from output_hyperparameters import (
    DEFAULT_RANGE,
    BiasHyperparameters,
    EveryPair,
    HyperparameterRange,
    MultiOutputTreatment,
    OutputEvidence,
    OutputOnGrid,
    OwnSets,
    SharedSet,
    known,
)
from step1_two_outputs import COLOR_GRID, COLOR_TEXT, FIGURE_DIR, OUTPUT_COLORS
from two_output_toy import TwoOutputToy


@dataclass(frozen=True)
class Case:
    """The true hyperparameters of (temperature, pressure drop), in scaled units."""

    name: str
    truth: tuple[BiasHyperparameters, BiasHyperparameters]

    def toy(self) -> TwoOutputToy:
        return TwoOutputToy(bias=tuple((psi.sd, psi.lengthscale) for psi in self.truth))

    @property
    def noise(self) -> tuple[float, float]:
        return tuple(psi.noise_sd for psi in self.truth)


@dataclass(frozen=True)
class Method:
    """A rule, and what we do about the hyperparameters."""

    name: str
    color: str
    rule: ConstraintRule
    treatment: MultiOutputTreatment
    knows_truth: bool = False

    def grids(self, case: Case) -> list[HyperparameterRange]:
        return [known(psi) if self.knows_truth else DEFAULT_RANGE for psi in case.truth]


CASES = (
    Case("the same for both", (BiasHyperparameters(0.25, 0.2, 0.1),) * 2),
    Case("different noise", (BiasHyperparameters(0.25, 0.2, 0.1),
                             BiasHyperparameters(0.25, 0.2, 0.02))),
    Case("everything different", (BiasHyperparameters(0.1, 0.4, 0.02),
                                  BiasHyperparameters(0.4, 0.15, 0.15))))
METHODS = (
    Method("summed, true values", "#191919", SummedConstraint(), OwnSets(1), knows_truth=True),
    Method("summed, each its own", "#00b894", SummedConstraint(), OwnSets(1024, sweeps=1)),
    Method("summed, one set for all", "#257de0", SummedConstraint(), SharedSet()),
    Method("separate, each its own", "#f47230", SeparateConstraints(), OwnSets()))
OWN = METHODS[1]

#: J is computed on T_COARSE, then at every STEP where the posterior may be. It is a smooth
#: curve, so a spline gives it on T_FINE.
T_COARSE, STEP = np.linspace(0.5, 1.5, 51), 0.004
T_FINE = np.linspace(0.5, 1.5, 2001)


class Evaluator:
    """The evidence of both outputs, at any t, for a set of data sets."""

    def __init__(self, case: Case, method: Method, seeds: range):
        self.toy, self.method = case.toy(), method
        self.Y = self.toy.measure_noisily(self.toy.truths(seeds), case.noise, seeds)
        self.grids = method.grids(case)
        self._outputs = [OutputOnGrid(self.toy.X, self.toy.measure, g) for g in self.grids]

    def at(self, t: float) -> list[OutputEvidence]:
        t = np.array([t])
        e, G = self.toy.scaled_residual(self.Y, t), self.toy.scaled_gradient(t)
        return [o.at(e[:, :, j], G[:, j]) for j, o in enumerate(self._outputs)]

    def J(self, t: float, treatment: MultiOutputTreatment | None = None) -> np.ndarray:
        return (treatment or self.method.treatment).log_evidence(self.at(t), self.method.rule)


def posterior(case: Case, method: Method, seeds: range, step: float = STEP) -> np.ndarray:
    """pi(t | Y) on T_FINE for a flat prior, one row per data set; each row sums to 1."""
    evaluator = Evaluator(case, method, seeds)
    J = np.array([evaluator.J(t) for t in T_COARSE]).T
    rough = CubicSpline(T_COARSE, J, axis=1)(T_FINE)
    needed = np.any(rough > rough.max(axis=1, keepdims=True) - 40, axis=0)
    every = round(step / (T_FINE[1] - T_FINE[0]))
    extra = np.setdiff1d(np.flatnonzero(needed)[::every], np.searchsorted(T_FINE, T_COARSE - 1e-9))
    t = np.concatenate([T_COARSE, T_FINE[extra]])
    J = np.hstack([J, np.array([evaluator.J(v) for v in T_FINE[extra]]).T])
    order = np.argsort(t)
    J = CubicSpline(t[order], J[:, order], axis=1)(T_FINE)
    p = np.exp(J - J.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def typical_values(case: Case, seeds: range, ts: np.ndarray) -> np.ndarray:
    """What the data say about each psi_j if t is ts[i]: [t, data set, output, (sd,
    lengthscale, noise sd)]."""
    evaluator = Evaluator(case, OWN, seeds)
    return np.array([OWN.treatment.combinations(evaluator.at(t), OWN.rule).typical(
        evaluator.grids) for t in ts])


def three_ways_to_sum(case: Case, seed: int, ts: np.ndarray) -> np.ndarray:
    """J with every pair, with all the stories, and with story 0 only, [t, way]."""
    evaluator = Evaluator(case, OWN, range(seed, seed + 1))
    ways = (EveryPair(), OWN.treatment, OwnSets(1024, sweeps=0))
    return np.array([[evaluator.J(t, way)[0] for way in ways] for t in ts])


class Step2:
    """Step 2: averaging when every output has its own hyperparameters."""

    SEEDS, CHUNK = range(400), 40
    EXAMPLE = 2                         # the truth of step 1
    CHECK_T = np.linspace(0.7, 1.3, 31)
    BLAME_T, BLAME_SEEDS = np.linspace(0.7, 1.3, 25), range(40)
    WORKERS = 5

    def __init__(self):
        self.posterior: dict[tuple[str, str], np.ndarray] = {}
        self.typical = self.check = np.empty(0)

    @staticmethod
    def _style(ax: Axes) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=COLOR_GRID, lw=0.8)
        ax.set_axisbelow(True)

    # ---- numbers ------------------------------------------------------------------
    def _compute(self) -> None:
        chunks = [self.SEEDS[i:i + self.CHUNK] for i in range(0, len(self.SEEDS), self.CHUNK)]
        with ProcessPoolExecutor(self.WORKERS) as pool:
            jobs = {(c.name, m.name): [pool.submit(posterior, c, m, s) for s in chunks]
                    for c in CASES for m in METHODS}
            typical = pool.submit(typical_values, CASES[2], self.BLAME_SEEDS, self.BLAME_T)
            check = [pool.submit(three_ways_to_sum, CASES[2], self.EXAMPLE, ts)
                     for ts in np.array_split(self.CHECK_T, self.WORKERS)]
            self.posterior = {key: np.vstack([job.result() for job in row])
                              for key, row in jobs.items()}
            self.typical = typical.result()
            self.check = np.vstack([job.result() for job in check])

    def _summary(self, case: str, method: str) -> tuple[float, float, float, float]:
        """Share of data sets with theta in the central 90%, median sd, rms error, and the
        largest probability at the ends of the range of t."""
        p = self.posterior[case, method]
        mean = p @ T_FINE
        sd = np.sqrt(np.maximum(p @ T_FINE**2 - mean**2, 0))
        below = p[:, T_FINE <= 1.0].sum(axis=1)
        return (float(np.mean((below > 0.05) & (below < 0.95))), float(np.median(sd)),
                float(np.sqrt(np.mean((mean - 1.0) ** 2))), float(p[:, [0, -1]].max()))

    def _print(self) -> None:
        print(f"\n  {len(self.SEEDS)} data sets for each case, 17 operating points"
              f"\n\n  {'':48s}{'theta in 90% region':>20s}{'posterior sd':>14s}{'rms error':>11s}")
        for case in CASES:
            for method in METHODS:
                share, sd, error, edge = self._summary(case.name, method.name)
                print(f"  {case.name:22s}{method.name:26s}{share:20.2f}{sd:14.4f}{error:11.4f}"
                      + ("   (posterior cut off!)" if edge > 1e-6 else ""))
        error = np.abs(self.check[:, 1:] - self.check[:, :1]).max(axis=0)
        print(f"\n  Largest error of J, against every pair of grid points: {error[0]:.2f} with all "
              f"stories, {error[1]:.1f} with story 0 only")
        print(f"\n  Typical values if t is wrong ({CASES[2].name}, median of "
              f"{len(self.BLAME_SEEDS)} data sets)\n  {'t':>6s}   temperature: bias sd, noise    "
              "pressure drop: bias sd, noise")
        for t, row in zip(self.BLAME_T, np.median(self.typical, axis=1)):
            if np.isclose(t * 10, round(t * 10)):
                print(f"  {t:6.2f}{row[0, 0]:22.2f}{row[0, 2]:8.3f}{row[1, 0]:25.2f}"
                      f"{row[1, 2]:8.3f}")

    # ---- figures ------------------------------------------------------------------
    def stories(self) -> Figure:
        """Why the guess needs the story "one output gives way"."""
        fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
        top = self.check[:, 0].max()
        for column, color, marker, label in (
                (1, "#00b894", "o", "1024 combinations, all stories"),
                (2, "#f47230", "s", "1024 combinations, nobody gives way")):
            left.plot(self.CHECK_T, self.check[:, column] - top, marker, ms=7, color=color,
                      mec="white", label=label, zorder=3)
            right.plot(self.CHECK_T, np.abs(self.check[:, column] - self.check[:, 0]), marker,
                       ms=7, color=color, mec="white", label=label)
        left.plot(self.CHECK_T, self.check[:, 0] - top, color=COLOR_TEXT, lw=1.6,
                  label=f"every pair ({np.prod(DEFAULT_RANGE.size)**2 / 1e6:.0f} million)")
        left.set_ylabel("J(t), highest point = 0")
        left.legend(fontsize=9, frameon=False, loc="lower center")
        right.set_yscale("log")
        right.set_ylabel("error of J")
        for ax, title in ((left, "The objective"), (right, "Its error")):
            ax.set_xlabel("t")
            ax.set_title(title, fontsize=11, color=COLOR_TEXT)
            self._style(ax)
        fig.suptitle("Step 2a - Averaging over 6 hyperparameters with 1024 combinations "
                     f"({CASES[2].name})", fontsize=12, color=COLOR_TEXT)
        return fig

    def blame(self) -> Figure:
        """Which output gives way when t is wrong."""
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
        case = CASES[2]
        for ax, column, title in zip(axes, (0, 2), ("sd of the bias", "sd of the noise")):
            for j, color in enumerate(OUTPUT_COLORS):
                low, middle, high = np.quantile(self.typical[:, :, j, column], [0.1, 0.5, 0.9],
                                                axis=1)
                ax.fill_between(self.BLAME_T, low, high, color=color, alpha=0.15, lw=0)
                ax.plot(self.BLAME_T, middle, color=color, lw=2,
                        label=case.toy().model.names[j])
                truth = (case.truth[j].sd, 0, case.truth[j].noise_sd)[column]
                ax.axhline(truth, color=color, lw=1.2, ls=":", label="its true value")
            ax.axvline(1.0, color=COLOR_TEXT, lw=1.2, ls="--", label="θ")
            ax.set_yscale("log")
            ax.set_xlabel("t")
            ax.set_ylabel("in units of the typical size")
            ax.set_title(title, fontsize=11, color=COLOR_TEXT)
            self._style(ax)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 2b - When t is wrong, which output takes the blame?\n(summed rule, "
                     f"{case.name}; median, and 10% to 90% of {len(self.BLAME_SEEDS)} data sets)",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    def posterior_example(self) -> Figure:
        """pi(t | Y) for one data set per case."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
        for ax, case in zip(axes, CASES):
            for method in METHODS:
                p = self.posterior[case.name, method.name][self.EXAMPLE]
                ax.plot(T_FINE, p / p.max(), color=method.color, lw=2, label=method.name,
                        ls="--" if method.knows_truth else "-")
            ax.axvline(1.0, color=COLOR_TEXT, lw=1, ls=":", label="θ (true)")
            ax.set_xlim(0.8, 1.2)
            ax.set_title(f"Hyperparameters: {case.name}", fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("t")
            self._style(ax)
        axes[0].set_ylabel("posterior density (highest point = 1)")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 2c - The posterior for one data set", fontsize=12, color=COLOR_TEXT)
        return fig

    def honesty(self) -> Figure:
        """Coverage and width, for every case and method."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
        titles = ("Share of data sets with θ in the 90% region", "Width: posterior sd",
                  "Error: rms of posterior mean − θ")
        for column, (ax, title) in enumerate(zip(axes, titles)):
            for i, method in enumerate(METHODS):
                values = [self._summary(case.name, method.name)[column] for case in CASES]
                ax.plot(np.arange(len(CASES)) + 0.12 * (i - 1.5), values, "o", ms=9,
                        color=method.color, mec="white", label=method.name)
            ax.set_xticks(range(len(CASES)), [c.name for c in CASES])
            ax.set_title(title, fontsize=11, color=COLOR_TEXT)
            self._style(ax)
            if column:
                ax.set_yscale("log")
        axes[0].axhspan(0.87, 0.93, color=COLOR_GRID, zorder=0, label="0.90, within chance")
        axes[0].set_ylim(0, 1.05)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5,
                   fontsize=9, frameon=False)
        fig.suptitle(f"Step 2d - Honest or not? ({len(self.SEEDS)} data sets for each case)",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    # ---- run ------------------------------------------------------------------------
    def run(self) -> None:
        """Print the numbers and save the figures of step 2."""
        print("\n" + "=" * 78 + "\nSTEP 2 - Every output has its own unknown hyperparameters\n"
              + "=" * 78)
        self._compute()
        self._print()
        for figure, name in ((self.stories, "step2a_stories"), (self.blame, "step2b_blame"),
                             (self.posterior_example, "step2c_posterior"),
                             (self.honesty, "step2d_honesty")):
            figure().savefig(FIGURE_DIR / f"{name}.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step2().run()
    plt.show()


if __name__ == "__main__":
    main()
