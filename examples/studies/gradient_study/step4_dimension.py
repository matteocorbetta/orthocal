"""
Step 4 - What happens to the numerical gradient with more parameters?
=====================================================================

The toy of step 3 with p = 1, 2, 4, 8 uncorrelated parameters, so that only
the DIMENSION changes. The simulator has a little solver noise, 0.001 (each
wave has size about 1).

How the error is measured: the orthogonal prior forbids every bias in the
space spanned by the p gradient curves. So we compare SPACES: the largest angle
between the exact and the estimated one (MultiParameterToy.subspace_angle).
0 degrees is perfect; 90 means that some direction is missed completely.

The two families suffer in different ways:

* Finite differences look at one t at a time. Their accuracy drops only slowly
  with p, but their COST grows with it: p (forward) or 2p (central) extra runs at every
  candidate t, on top of the run at t itself.
* The GP must learn f over the whole p-dimensional box from the runs it is
  given. It adds no runs, but its ACCURACY drops with p: the same number of
  points covers a larger space more thinly.

Figures:
    step4a  angle against the number of runs, one panel per p
    step4b  the same near the optimum, with runs spread out or clustered there
    step4c  the bill: total model runs, against p

Why step4b matters: a BO does not need the gradient everywhere. It puts its
runs where the objective is good, and that is also where the posterior is.

CAVEAT: finite differences use one fixed step, 1% of the range, not the best
one for this noise (step 1c). And this toy is smooth; a rougher model needs
more runs for the GP.

Run with:   uv run --group examples python examples/studies/gradient_study/step4_dimension.py
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

from gradient_core import CentralDifference, ForwardDifference, GPEmulatorGradient, GradientProvider
from multi_parameter_toy import GradientCorrelation, MultiParameterToy
from section32_toy import (
    COLOR_CENTRAL,
    COLOR_FORWARD,
    COLOR_GP,
    COLOR_GRID,
    COLOR_MUTED,
    COLOR_TEXT,
    FIGURE_DIR,
)


@dataclass
class DimensionResult:
    """Angles (degrees) for one p. GP arrays have shape (number of runs, repeats)."""

    p: int
    n_runs: tuple[int, ...]
    forward: float
    central: float
    spread_anywhere: np.ndarray     # runs spread over Theta, tested all over Theta
    spread_near: np.ndarray         # runs spread over Theta, tested near the optimum
    clustered_near: np.ndarray      # half the runs near the optimum, tested there

    def runs_to_reach(self, angles: np.ndarray, target: float) -> float:
        """Runs at which the median angle first drops below target (log-log
        interpolation between the sizes tried); nan if it never does."""
        median = np.median(angles, axis=1)
        below = np.flatnonzero(median <= target)
        if len(below) == 0:
            return np.nan
        i = below[0]
        if i == 0:
            return float(self.n_runs[0])
        a, b = np.log(median[i - 1]), np.log(median[i])
        n0, n1 = np.log(self.n_runs[i - 1]), np.log(self.n_runs[i])
        return float(np.exp(n0 + (a - np.log(target)) / (a - b) * (n1 - n0)))


class Step4:
    """Step 4: accuracy and cost of the numerical gradients against p."""

    #: Number of runs given to the GP, for each p.
    RUNS = {1: (5, 10, 20, 40), 2: (5, 10, 20, 40, 80), 4: (5, 10, 20, 40, 80, 160),
            8: (5, 10, 20, 40, 80, 160, 320)}
    NOISE_SD = 1e-3
    REL_STEP = 0.01
    REPEATS = 5             # random designs per point
    N_TEST = 60             # values of t at which each gradient is tested
    OPTIMUM = 0.3           # every parameter of the pretended optimum, in [-1, 1]
    TARGET = 5.0            # degrees: the accuracy asked of the GP in 4c (see bill)
    CANDIDATES = 100        # candidate values of t visited by the calibration in 4c

    COLOR_SPREAD_NEAR = "#6a4ce2"       # violet: not used for any method

    def __init__(self):
        self.results = [self._study(p) for p in self.RUNS]

    # ---- computation ------------------------------------------------------------
    def _study(self, p: int) -> DimensionResult:
        toy = MultiParameterToy(GradientCorrelation.independent(p), noise_sd=self.NOISE_SD)
        optimum = np.full(p, self.OPTIMUM)
        anywhere = toy.random_t(self.N_TEST, seed=1000)
        near = toy.points_near(optimum, self.N_TEST, seed=1001)
        exact = {id(T): [toy.exact.gradient(toy.x, t) for t in T] for T in (anywhere, near)}

        def angle(provider: GradientProvider, T: np.ndarray) -> float:
            return float(np.median([toy.subspace_angle(G, provider.gradient(toy.x, t))
                                    for G, t in zip(exact[id(T)], T)]))

        shape = (len(self.RUNS[p]), self.REPEATS)
        spread_anywhere, spread_near, clustered_near = (np.empty(shape) for _ in range(3))
        for i, n in enumerate(self.RUNS[p]):
            for seed in range(self.REPEATS):
                spread = GPEmulatorGradient.from_runs(toy.simulator, toy.x,
                                                      toy.spread_runs(n, seed))
                clustered = GPEmulatorGradient.from_runs(
                    toy.simulator, toy.x, toy.clustered_runs(optimum, n, seed))
                spread_anywhere[i, seed] = angle(spread, anywhere)
                spread_near[i, seed] = angle(spread, near)
                clustered_near[i, seed] = angle(clustered, near)
        return DimensionResult(
            p, self.RUNS[p],
            forward=angle(ForwardDifference(toy.simulator, self.REL_STEP), anywhere),
            central=angle(CentralDifference(toy.simulator, self.REL_STEP), anywhere),
            spread_anywhere=spread_anywhere, spread_near=spread_near,
            clustered_near=clustered_near)

    # ---- helpers --------------------------------------------------------------
    @staticmethod
    def _style(ax: Axes) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=COLOR_GRID, lw=0.8)
        ax.set_axisbelow(True)

    @staticmethod
    def _plain_ticks(axis, values) -> None:
        """Label a log axis with ordinary numbers."""
        axis.set_major_locator(FixedLocator(values))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FormatStrFormatter("%g"))

    @staticmethod
    def _band(ax: Axes, n: tuple[int, ...], angles: np.ndarray, color: str, label: str,
              **line) -> None:
        """Median over the repeats, with the range from the best to the worst."""
        ax.fill_between(n, angles.min(axis=1), angles.max(axis=1), color=color, alpha=0.13, lw=0)
        ax.loglog(n, np.median(angles, axis=1), color=color, lw=2, ms=7, mec="white",
                  label=label, **line)

    def _finish_angle_axes(self, axes) -> None:
        for ax, res in zip(axes, self.results):
            ax.set_title(f"p = {res.p}", fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("model runs given to the GP")
            self._plain_ticks(ax.xaxis, (5, 10, 20, 40, 80, 160, 320))
            self._plain_ticks(ax.yaxis, (0.01, 0.1, 1, 10, 90))
            self._style(ax)
        axes[0].set_ylabel("angle to the exact gradient space (degrees)")

    # ---- figures ----------------------------------------------------------------
    def angle_against_runs(self) -> Figure:
        """GP against number of runs; finite differences as horizontal lines."""
        fig, axes = plt.subplots(1, len(self.results), figsize=(14, 4.6), sharex=True,
                                 sharey=True, constrained_layout=True)
        for ax, res in zip(axes, self.results):
            self._band(ax, res.n_runs, res.spread_anywhere, COLOR_GP,
                       "GP emulator (band: best to worst of 5 designs)", marker="o")
            ax.axhline(res.forward, color=COLOR_FORWARD, lw=1.8,
                       label="forward difference: p extra runs at every t")
            ax.axhline(res.central, color=COLOR_CENTRAL, lw=1.8,
                       label="central difference: 2p extra runs at every t")
        self._finish_angle_axes(axes)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 4a - With more parameters finite differences lose little accuracy, "
                     "the GP needs many more runs", fontsize=12, color=COLOR_TEXT)
        return fig

    def near_the_optimum(self) -> Figure:
        """Does it help that BO concentrates its runs?"""
        fig, axes = plt.subplots(1, len(self.results), figsize=(14, 4.6), sharex=True,
                                 sharey=True, constrained_layout=True)
        for ax, res in zip(axes, self.results):
            ax.loglog(res.n_runs, np.median(res.spread_anywhere, axis=1), color=COLOR_MUTED,
                      lw=1.5, ls="--", label="runs spread out, tested anywhere (4a)")
            self._band(ax, res.n_runs, res.spread_near, self.COLOR_SPREAD_NEAR,
                       "runs spread out, tested near the optimum", marker="s")
            self._band(ax, res.n_runs, res.clustered_near, COLOR_GP,
                       "half the runs near the optimum, tested there", marker="o")
        self._finish_angle_axes(axes)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 4b - GP emulator: near the optimum, where BO puts its runs, the "
                     "gradient is much better", fontsize=12, color=COLOR_TEXT)
        return fig

    def bill(self) -> Figure:
        """Total model runs against p.

        Finite differences: a calibration that visits CANDIDATES values of t.
        GP: the runs it needs for a median angle of TARGET degrees. The target
        is a round number, not a universal threshold: 5 degrees is a 9% error in
        direction, which in step 2 misplaced several % of the posterior, and
        more than 20% in the worst case with very accurate measurements.
        """
        p = np.array([res.p for res in self.results])
        anywhere = [res.runs_to_reach(res.spread_anywhere, self.TARGET) for res in self.results]
        near = [res.runs_to_reach(res.clustered_near, self.TARGET) for res in self.results]
        lines = (
            (self.CANDIDATES * (1 + 2 * p), COLOR_CENTRAL, "s", "-",
             f"central difference, {self.CANDIDATES} candidates"),
            (self.CANDIDATES * (1 + p), COLOR_FORWARD, "D", "-",
             f"forward difference, {self.CANDIDATES} candidates"),
            (anywhere, COLOR_GP, "o", "--", f"GP: runs to reach {self.TARGET:g}° anywhere in Θ"),
            (near, COLOR_GP, "o", "-",
             f"GP: runs to reach {self.TARGET:g}° near the optimum (clustered runs)"),
        )
        fig, ax = plt.subplots(figsize=(8.5, 5.4), constrained_layout=True)
        for runs, color, marker, ls, label in lines:
            ax.loglog(p, runs, color=color, marker=marker, ls=ls, lw=2, ms=8, mec="white",
                      label=label)
        ax.axhline(self.CANDIDATES, color=COLOR_MUTED, lw=1.5, ls="--",
                   label=f"runs the {self.CANDIDATES} candidates need anyway")
        # where the target was not reached with the largest number of runs tried
        for res, runs in zip(self.results, anywhere):
            if np.isnan(runs):
                n = res.n_runs[-1]
                ax.plot(res.p, n, "^", color=COLOR_GP, ms=9, mec="white")
                ax.annotate(f"anywhere in Θ:\nmore than {n}", (res.p, n), xytext=(-12, 0),
                            textcoords="offset points", ha="right", va="center", fontsize=9,
                            color=COLOR_TEXT)
        self._plain_ticks(ax.xaxis, p)
        self._plain_ticks(ax.yaxis, (5, 10, 20, 50, 100, 200, 500, 1000, 2000))
        ax.set_xlabel("number of parameters p")
        ax.set_ylabel("model runs, in total")
        self._style(ax)
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 4c - The bill: finite differences pay at every candidate, "
                     "the GP pays once", fontsize=12, color=COLOR_TEXT)
        return fig

    # ---- run ----------------------------------------------------------------------
    def _print_table(self) -> None:
        print(f"Median angle to the exact gradient space, in degrees "
              f"(solver noise {self.NOISE_SD:g})")
        for res in self.results:
            print(f"\n  p = {res.p}:  forward {res.forward:.2f}   central {res.central:.2f}")
            print(f"    {'GP runs':>8} {'spread, anywhere':>18} {'spread, near opt.':>18} "
                  f"{'clustered, near opt.':>21}")
            for n, *angles in zip(res.n_runs, res.spread_anywhere, res.spread_near,
                                  res.clustered_near):
                a, b, c = (np.median(v) for v in angles)
                print(f"    {n:8d} {a:18.2f} {b:18.2f} {c:21.2f}")
        print(f"\n  GP runs needed to reach {self.TARGET:g} degrees:")
        for res in self.results:
            anywhere, near = (
                f"> {res.n_runs[-1]}" if np.isnan(runs) else f"{runs:.0f}"
                for runs in (res.runs_to_reach(res.spread_anywhere, self.TARGET),
                             res.runs_to_reach(res.clustered_near, self.TARGET)))
            print(f"    p = {res.p}:  anywhere {anywhere:>6}   near the optimum {near:>6}")

    def run(self) -> None:
        """Print the numbers and save the figures of step 4."""
        print("\n" + "=" * 78 + "\nSTEP 4 - Numerical gradients against the number of "
              "parameters\n" + "=" * 78)
        self._print_table()
        self.angle_against_runs().savefig(FIGURE_DIR / "step4a_dimension.png", dpi=150)
        self.near_the_optimum().savefig(FIGURE_DIR / "step4b_near_optimum.png", dpi=150)
        self.bill().savefig(FIGURE_DIR / "step4c_bill.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step4().run()
    plt.show()


if __name__ == "__main__":
    main()
