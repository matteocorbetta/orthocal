"""
Step 1 - Two inputs: average over what?
=======================================

theta is the parameter with the smallest AVERAGE squared error. With several inputs we have
to say over which operating points the average is taken. Two natural choices:

    the region      the whole box of operating conditions, every point the same
    the points      only the conditions at which we have measured

Whatever we choose, the orthogonality condition uses the same average:
"average of (gradient x bias) = 0". So the choice changes theta, the prior and the posterior.

Here: two inputs, one output, one parameter, exact gradient, known size and lengthscales of
the bias and known noise (operating_toy.py). Two sets of 32 measured points: spread evenly,
and clustered around the condition where the plant usually runs. The truth is built so that
theta = 1 for the region.

Figures:
    step1a  one true bias, and the two sets of points
    step1b  the two best parameters, and the posterior for each choice
    step1c  what happens if we assume wrong lengthscales
    step1d  how many points we need to represent the region

What to look for
----------------
* 1b, left: with spread points the two choices agree. With clustered points they differ by
  0.06 (typical), several times the width of the posterior. Neither is wrong: they answer
  different questions. In a cluster the model may avoid its bias by moving t, at the expense
  of conditions that are hardly measured.
* 1b, right: both posteriors are narrow, and they are in different places. K&O'H covers both,
  because it says little.
* The table: each choice contains ITS OWN theta about 90% of the time, as it should, and the
  other one 18% to 38% of the time. More data make it worse: 14% to 21% with 96 points.
* 1c: with "the points", the lengthscales do not matter at all. The condition then says that
  the bias at the measured points does not look like the gradient there. So along the
  gradient the data differ from the model by noise only, whatever the bias does elsewhere.
  It is close to ordinary least squares, with an honest width.
  With "the region" we must guess what the bias does where nobody measured, and the
  lengthscales are that guess. Too long by a factor 2, and the 90% region holds theta 71% of
  the time. With spread points there is little to guess, and it does not matter.
* 1d: about 32 points represent the region well here, on a grid or in a Sobol sequence. With
  two inputs a grid is even a little better. But it needs k^d points: 6 for each input is
  36 with two inputs, and 7776 with five.

So, which one?
--------------
    the region     if the calibrated model will be used anywhere in the region
    the points     if it is used at conditions like the measured ones; or if the points are
                   spread, since then it is the same and needs no lengthscales
A third choice lies between them: weights that say how often each condition occurs in
practice. The code accepts any points and weights.

DECISION: from step 2 on we use "the points", our own set of x. The bias at an unseen x is
then a prediction of its GP, which does not influence theta.

CAVEATS. One model and one parameter. The size and lengthscales of the bias are known, or
wrong by a fixed factor; learning them comes later. "Clustered" means 24 points in the
cluster and 8 outside; with none outside, "the region" would be mostly a guess.

Takes a few seconds. Run with (one line):
    uv run --group examples python
        examples/studies/multi_input_model/step1_which_average.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from multi_input_core import OperatingRegion, equal_weights
from operating_toy import DESIGNS, OperatingToy

from multi_output_core import (  # isort: skip
    MultiOutputLikelihood, NoConstraint, SummedConstraint)

FIGURE_DIR = Path(__file__).parent / "figures"
COLOR_TEXT, COLOR_GRID = "#1a1a19", "#e6e6e3"
KOH, REGION, POINTS = "K&O'H", "the region", "the points"
COLORS = {KOH: "#8a8a86", REGION: "#257de0", POINTS: "#f47230"}


class Posterior:
    """pi(t | Y) on a grid of t, one row for each data set."""

    def __init__(self, likelihood: MultiOutputLikelihood, Y: np.ndarray, T: np.ndarray):
        J = np.array([likelihood(Y, np.array([t])) for t in T]).T
        p = np.exp(J - J.max(axis=1, keepdims=True))
        self.T, self.p = T, p / p.sum(axis=1, keepdims=True)
        self.mean = self.p @ T
        self.sd = np.sqrt(np.sum(self.p * (T - self.mean[:, None]) ** 2, axis=1))

    def contains(self, theta: np.ndarray | float) -> float:
        """How often the central 90% interval holds theta."""
        below = np.cumsum(self.p, axis=1) - 0.5 * self.p
        low, high = np.array([np.interp([0.05, 0.95], b, self.T) for b in below]).T
        return float(np.mean((low < theta) & (theta < high)))


@dataclass
class Case:
    """400 data sets for one set of measured points."""

    toy: OperatingToy
    Y: np.ndarray
    theta_points: np.ndarray            # best t for the measured points, one per truth
    posteriors: dict[tuple[str, float], Posterior]      # (choice, lengthscale factor)


class Step1:
    """Step 1: the region, or the measured points?"""

    T = np.linspace(0.4, 1.8, 281)
    SEEDS = range(400)
    N = (32, 96)
    FACTORS = (0.5, 1.0, 2.0)
    EXAMPLE = 2                         # data set shown in 1a and 1b

    def __init__(self):
        self.cases: dict[tuple[str, int], Case] = {}

    @staticmethod
    def _style(ax: Axes) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=COLOR_GRID, lw=0.8)
        ax.set_axisbelow(True)

    # ---- numbers ------------------------------------------------------------------
    def _solve(self, design: str, n: int) -> Case:
        toy = OperatingToy(DESIGNS[design](n))
        at_X = toy.truths(self.SEEDS)
        Y = toy.measure(at_X, self.SEEDS)
        choices = {KOH: (NoConstraint(), toy.region), REGION: (SummedConstraint(), toy.region),
                   POINTS: (SummedConstraint(), toy.points)}
        return Case(toy, Y, toy.best_for_points(at_X, self.T), {
            (name, k): Posterior(toy.likelihood(*choice, k), Y, self.T)
            for name, choice in choices.items() for k in self.FACTORS})

    def _print(self) -> None:
        print(f"\n  {len(self.SEEDS)} data sets for each line. How often the 90% region holds "
              "the best t for ...")
        print(f"\n  {'points':>18s}  {'average over':14s}{'posterior sd':>13s}"
              f"{'... the region':>16s}{'... the points':>16s}")
        for (design, n), case in self.cases.items():
            for name in COLORS:
                p = case.posteriors[name, 1.0]
                print(f"  {f'{n} {design}':>18s}  {name:14s}{np.mean(p.sd):13.4f}"
                      f"{p.contains(1.0):16.2f}{p.contains(case.theta_points):16.2f}")
        print("\n  Best t for the points, minus best t for the region (sd over the truths): "
              + ", ".join(f"{n} {design} {np.std(case.theta_points):.3f}"
                          for (design, n), case in self.cases.items()))
        print(f"\n  Wrong lengthscales, {self.N[0]} points: how often the 90% region holds its own "
              "theta (posterior sd)")
        print(f"  {'':34s}" + "".join(f"{f'x {k:g}':>16s}" for k in self.FACTORS))
        for design in DESIGNS:
            for name in (REGION, POINTS):
                cells = "".join(f"{f'{own:.2f} ({sd:.4f})':>16s}"
                                for own, sd in self._robustness(design, name))
                print(f"  {design:>18s}  {name:14s}{cells}")

    def _robustness(self, design: str, name: str) -> list[tuple[float, float]]:
        """(how often it holds its own theta, sd), for each lengthscale factor."""
        case = self.cases[design, self.N[0]]
        theta = 1.0 if name == REGION else case.theta_points
        rows = [case.posteriors[name, k] for k in self.FACTORS]
        return [(p.contains(theta), float(np.mean(p.sd))) for p in rows]

    @staticmethod
    def _mesh(axis: np.ndarray) -> np.ndarray:
        """All pairs of values, (n^2, 2); x_2 changes fastest."""
        return np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)

    # ---- figures ------------------------------------------------------------------
    def bias_and_points(self) -> Figure:
        """The same truth, seen from two sets of points."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True, constrained_layout=True)
        seeds, fine = range(self.EXAMPLE, self.EXAMPLE + 1), np.linspace(0, 1, 61)
        for ax, design in zip(axes, DESIGNS):
            case = self.cases[design, self.N[0]]
            toy = case.toy
            bias = toy.scales.s * toy.bias(seeds, self._mesh(fine))[0].reshape(len(fine), -1)
            limit = 2 * np.ceil(np.abs(bias).max() / 2)
            shade = ax.contourf(fine, fine, bias.T, cmap="RdBu_r",
                                levels=np.linspace(-limit, limit, 13), alpha=0.75)
            ax.plot(*toy.X.T, "o", ms=8, color=COLOR_TEXT, mec="white", label="measured points")
            ax.set_title(f"{design}: best t is 1.00 for the region, "
                         f"{case.theta_points[self.EXAMPLE]:.2f} for the points", fontsize=11,
                         color=COLOR_TEXT)
            ax.set_xlabel("flow rate x₁")
            ax.set(xlim=(0, 1), ylim=(0, 1))
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("wall temperature x₂")
        fig.colorbar(shade, ax=axes, label="true bias [K]", ticks=np.linspace(-limit, limit, 5))
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
                   fontsize=9, frameon=False)
        fig.suptitle("Step 1a - One true bias, and two ways to measure the plant", fontsize=12,
                     color=COLOR_TEXT)
        return fig

    def two_thetas(self) -> Figure:
        """The best t for the points over many truths, and one posterior."""
        fig, (many, one) = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
        jitter = np.random.default_rng(0).uniform(-0.25, 0.25, len(self.SEEDS))
        for row, design in enumerate(DESIGNS):
            theta = self.cases[design, self.N[0]].theta_points
            many.plot(theta, row + jitter, "o", ms=5, color=COLORS[POINTS], alpha=0.5, mec="none",
                      label="for the points, one dot per truth" if row == 0 else None)
        many.axvline(1, color=COLORS[REGION], lw=2, label="for the region")
        many.set_yticks(range(len(DESIGNS)), list(DESIGNS))
        many.set_ylim(-0.6, 1.6)
        many.set_xlabel("best parameter")
        many.set_title(f"The best parameter, for {len(self.SEEDS)} truths", fontsize=11,
                       color=COLOR_TEXT)
        many.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=9,
                    frameon=False)
        case = self.cases["clustered", self.N[0]]
        for name, color in COLORS.items():
            p = case.posteriors[name, 1.0].p[self.EXAMPLE]
            one.plot(self.T, p / (self.T[1] - self.T[0]), color=color, lw=2,
                     label=f"posterior, {name}")
        for theta, name in ((1.0, REGION), (case.theta_points[self.EXAMPLE], POINTS)):
            one.axvline(theta, color=COLORS[name], lw=1.4, ls="--", label=f"best t, {name}")
        one.set_xlim(0.7, 1.3)
        one.set_ylim(bottom=0)
        one.set(xlabel="t", ylabel="density")
        one.set_title("One data set, clustered points", fontsize=11, color=COLOR_TEXT)
        one.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=9,
                   frameon=False)
        for ax in (many, one):
            self._style(ax)
        fig.suptitle("Step 1b - Two averages, two best parameters", fontsize=12, color=COLOR_TEXT)
        return fig

    def wrong_lengthscales(self) -> Figure:
        """Coverage and width against the lengthscales we assume."""
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey="row",
                                 constrained_layout=True)
        for column, design in zip(axes.T, DESIGNS):
            for name, marker in ((REGION, "s"), (POINTS, "o")):
                for ax, values in zip(column, zip(*self._robustness(design, name))):
                    ax.plot(self.FACTORS, values, marker + "-", color=COLORS[name], lw=2, ms=8,
                            mec="white", label=f"average over {name}")
            column[0].axhline(0.9, color=COLOR_TEXT, lw=1.2, ls=":", label="as it should be")
            column[0].set_title(f"{design} points", fontsize=11, color=COLOR_TEXT)
            column[1].set_xscale("log")
            column[1].set_xticks(self.FACTORS, ["half", "true", "double"])
            column[1].minorticks_off()
            column[1].set_xlabel("lengthscales we assume")
            for ax in column:
                self._style(ax)
        axes[0, 0].set(ylabel="90% region holds its own θ", ylim=(0.5, 1.02))
        axes[1, 0].set(ylabel="posterior sd")
        axes[1, 0].set_ylim(bottom=0)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
                   fontsize=9, frameon=False)
        fig.suptitle(f"Step 1c - If we are wrong about the lengthscales ({self.N[0]} points)",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    def nodes(self) -> Figure:
        """The error of the posterior mean if the region is represented by few points."""
        toy, some = self.cases["clustered", self.N[0]].toy, slice(0, 100)
        Y, region = self.cases["clustered", self.N[0]].Y[some], OperatingRegion(2)

        def posterior(nodes: np.ndarray) -> Posterior:
            return Posterior(toy.likelihood(SummedConstraint(), equal_weights(nodes)), Y, self.T)

        exact = posterior(region.grid(40))
        sets = {"grid, k points for each input": [region.grid(k) for k in (3, 4, 6, 8, 11, 16)],
                "Sobol sequence": [region.spread(2**k) for k in range(3, 9)]}
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        print("\n  Shift of the posterior mean, in sd (median), if the region is N points:")
        for (label, row), marker, color in zip(sets.items(), "so", ("#8e6bd1", "#00a3a3")):
            error = [np.median(np.abs(posterior(x).mean - exact.mean) / exact.sd) for x in row]
            ax.plot([len(x) for x in row], error, marker + "-", color=color, lw=2, ms=8,
                    mec="white", label=label)
            print(f"  {label:32s}" + "  ".join(f"{len(x)}: {e:.2f}" for x, e in zip(row, error)))
        ax.axhline(0.1, color=COLOR_TEXT, lw=1.2, ls=":", label="0.1 sd: too small to matter")
        ax.set(xscale="log", yscale="log", xlabel="number of points that represent the region",
               ylabel="shift of the posterior mean, in sd")
        self._style(ax)
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 1d - How many points stand for the region?", fontsize=12,
                     color=COLOR_TEXT)
        return fig

    # ---- run ------------------------------------------------------------------------
    def run(self) -> None:
        """Print the numbers and save the figures of step 1."""
        print("\n" + "=" * 78 + "\nSTEP 1 - Two inputs: average over what?\n" + "=" * 78)
        self.cases = {(design, n): self._solve(design, n) for n in self.N for design in DESIGNS}
        self._print()
        for figure, name in ((self.bias_and_points, "step1a_bias_and_points"),
                             (self.two_thetas, "step1b_two_thetas"),
                             (self.wrong_lengthscales, "step1c_wrong_lengthscales"),
                             (self.nodes, "step1d_nodes")):
            figure().savefig(FIGURE_DIR / f"{name}.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step1().run()
    plt.show()


if __name__ == "__main__":
    main()
