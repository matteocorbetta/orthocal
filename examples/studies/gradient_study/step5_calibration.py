"""
Step 5 - Calibrating several parameters with a numerical gradient
=================================================================

Step 4 measured the gradient error for p parameters. Here we measure what it
does to the calibration (problem and method: multi_parameter_calibration.py).
As in step 2, only the gradient changes.

Figures:
    step5a  the problem: truth, measurements, best model, bias (p = 4)
    step5b  the objective J(t) along a line, for each gradient (p = 8)
    step5c  the posterior of two of the parameters, for each gradient (p = 8)
    step5d  misplaced probability against the number of runs, for p = 2, 4, 8
    step5e  why p = 8 is so much worse: constraints fainter than the error

Two kinds of damage
-------------------
* A SMOOTH gradient error (GP emulator) deforms J smoothly. The peak moves, and
  the calibration is biased. BO will work, but towards a wrong answer.
* An ERRATIC gradient error (finite differences with solver noise) changes from
  one t to the next. The peak stays in place on average, but J becomes jagged:
  its values at two nearby t are not comparable. A BO surrogate then sees a
  noisy objective, even if the model is deterministic.

The noise in J from finite differences comes from the ratio solver noise /
step, so a larger step helps, until the chord error takes over (step 1c). In
this toy a central difference has no such limit: for a sine wave it gets the
direction right with any step. So do not read the 5% step as a recommendation.

Why the damage explodes at p = 8 (step5e)
-----------------------------------------
The finite-difference angle is about the same for p = 4 and p = 8, yet the
posterior is far worse. The culprit is the smooth bias prior, through H, the
prior covariance of the p numbers ell_k = <g_k, z> that the prior sets to zero.

A smooth prior acts like a blur: it hardly contains fast waves. So for a fast
wave, ell is almost zero already BEFORE we impose it: a faint constraint. But it
is still imposed exactly, and it always removes one shape from the allowed
biases: the fast wave seen through the blur. Almost nothing of the wave gets
through, while the slow part of the gradient ERROR gets through untouched. If the
two are comparable, the prior forbids the wrong shape, one that a real bias
could well have.

eta (constraint_regularizer.py) measures this: the sd of the error divided by the
sd of the constraint, for the worst MIX of constraints. Mixes matter. Taken one
at a time, all 8 constraints are well above the error; some mix of the fastest
waves is not (right panel).

This happens with NO collinearity: the parameters here are independent.

CAVEATS. Clustered runs are placed around the true theta, which a BO would
first have to find. We look at the posterior around theta only, not at other
peaks far away.

Run with:   uv run --group examples python examples/studies/gradient_study/step5_calibration.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

from gradient_core import CentralDifference, ForwardDifference, GPEmulatorGradient
from multi_parameter_calibration import CalibrationProblem, PosteriorComparison
from section32_toy import (
    COLOR_CENTRAL,
    COLOR_EXACT,
    COLOR_FORWARD,
    COLOR_GP,
    COLOR_GRID,
    COLOR_KOH,
    COLOR_MUTED,
    COLOR_TEXT,
    FIGURE_DIR,
)

from section32_core import Gaussian2D  # isort: skip


class Step5:
    """Step 5: the effect of the gradient error on J(t) and on the posterior."""

    #: Runs given to the GP for each p in 5d.
    RUNS = {2: (5, 10, 20, 40), 4: (10, 20, 40, 80, 160), 8: (20, 40, 80, 160, 320)}
    REPEATS = 3
    P_DETAIL = 8                    # the case shown in 5b and 5c
    RUNS_DETAIL = (40, 80, 160)     # clustered runs in 5c
    PAIR = (1, 2)                   # parameters shown in 5c (t2 and t3)
    LENGTHSCALES = (0.03, 0.05, 0.07, 0.1, 0.13)    # of the bias prior, in 5e
    #: Light to dark blue, for increasing p in 5e.
    P_COLORS = {2: "#84b9f3", 4: "#257de0", 8: "#0e3d7e"}

    def __init__(self):
        self.problems = {p: CalibrationProblem(p) for p in self.RUNS}
        self.comparisons = {p: PosteriorComparison(pb) for p, pb in self.problems.items()}

    # ---- the competitors ----------------------------------------------------------
    @staticmethod
    def _finite_differences(problem: CalibrationProblem):
        """(label, colour, line style, provider)"""
        sim = problem.toy.simulator
        return (
            ("forward difference, 1% step", COLOR_FORWARD, "-", ForwardDifference(sim, 0.01)),
            ("central difference, 1% step", COLOR_CENTRAL, "-", CentralDifference(sim, 0.01)),
            ("central difference, 5% step", COLOR_CENTRAL, ":", CentralDifference(sim, 0.05)),
        )

    @staticmethod
    def _emulator(problem: CalibrationProblem, n: int, seed: int, clustered: bool
                  ) -> GPEmulatorGradient:
        toy = problem.toy
        T = (toy.clustered_runs(problem.theta, n, seed) if clustered
             else toy.spread_runs(n, seed))
        return GPEmulatorGradient.from_runs(toy.simulator, toy.x, T)

    @staticmethod
    def _style(ax: Axes) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=COLOR_GRID, lw=0.8)
        ax.set_axisbelow(True)

    # ---- figures ----------------------------------------------------------------
    def the_problem(self) -> Figure:
        """What the calibration sees, and the bias it has to live with."""
        pb = self.problems[4]
        fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
        left.plot(pb.xi, pb.truth, color=COLOR_EXACT, lw=6, alpha=0.18, label="truth")
        left.plot(pb.xi, pb.toy.clean.f(pb.xi, pb.theta), color=COLOR_FORWARD, lw=1.8,
                  label="best model f(x, θ)")
        left.plot(pb.X, pb.Y, "o", color=COLOR_TEXT, ms=5, label="measurements")
        left.set_title("Output", fontsize=11, color=COLOR_TEXT)
        left.legend(fontsize=9, frameon=False)
        right.axhline(0, color=COLOR_MUTED, lw=1)
        right.plot(pb.xi, pb.bias, color=COLOR_CENTRAL, lw=2)
        right.set_title("Bias = truth − best model: orthogonal to all 4 gradients at θ",
                        fontsize=11, color=COLOR_TEXT)
        for ax in (left, right):
            ax.set_xlabel("x")
            self._style(ax)
        fig.suptitle("Step 5a - The calibration problem (p = 4)", fontsize=12, color=COLOR_TEXT)
        return fig

    def objective_along_a_line(self) -> Figure:
        """J(t) when only t1 moves through the best point, the others stay there."""
        p, runs = self.P_DETAIL, 80
        pb, cmp = self.problems[p], self.comparisons[p]
        best, sd = cmp.exact_gaussian[0], cmp.exact_sd[0]
        offsets = np.linspace(-4, 4, 161)
        line = best + np.outer(offsets * sd, np.eye(p)[0])

        forward, central, _ = self._finite_differences(pb)
        gp = self._emulator(pb, runs, seed=0, clustered=True)
        panels = ((forward[0], forward[1], forward[3]), (central[0], central[1], central[3]),
                  (f"GP emulator, {runs} clustered runs", COLOR_GP, gp))
        J_exact = np.array([pb.J(pb.toy.exact, t) for t in line])
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharex=True, sharey=True,
                                 constrained_layout=True)
        for ax, (title, color, provider) in zip(axes, panels):
            J = np.array([pb.J(provider, t) for t in line])
            ax.plot(offsets, J_exact - J_exact.max(), color=COLOR_EXACT, lw=6, alpha=0.18,
                    label="exact gradient")
            # both curves relative to the same number: vertical gaps are real
            ax.plot(offsets, J - J_exact.max(), color=color, lw=1.6, label="this gradient")
            ax.set_title(title, fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("distance from the best t₁ (posterior sd)")
            ax.legend(loc="lower center", fontsize=9, frameon=False)
            self._style(ax)
        axes[0].set_ylabel("J(t) − best exact J")
        fig.suptitle("Step 5b - With solver noise, finite differences make the objective "
                     f"jagged; the GP keeps it smooth (p = {p}, solver noise 0.001)",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    def two_parameter_view(self) -> Figure:
        """95% regions of two of the parameters, Gaussian approximation at the peak."""
        p, (i, j) = self.P_DETAIL, self.PAIR
        pb, cmp = self.problems[p], self.comparisons[p]

        def ellipse(m: np.ndarray, C: np.ndarray) -> np.ndarray:
            pair = [i, j]
            return Gaussian2D(m[pair], C[np.ix_(pair, pair)]).ellipse(0.95)

        fig, axes = plt.subplots(1, len(self.RUNS_DETAIL), figsize=(13, 4.7), sharex=True,
                                 sharey=True, constrained_layout=True)
        for ax, n in zip(axes, self.RUNS_DETAIL):
            gp = self._emulator(pb, n, seed=0, clustered=True)
            ax.plot(*ellipse(*cmp.koh_gaussian), color=COLOR_KOH, lw=1.6, ls="--",
                    label="K&O'H (no gradient)")
            ax.fill(*ellipse(*cmp.exact_gaussian), color=COLOR_EXACT, alpha=0.2, lw=0,
                    label="exact gradient")
            ax.plot(*ellipse(*pb.gaussian_at(gp)), color=COLOR_GP, lw=2, label="GP emulator")
            ax.plot(pb.theta[i], pb.theta[j], "*", color=COLOR_TEXT, ms=11, mec="white",
                    label="best parameter θ")
            ax.set_title(f"{n} clustered runs", fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel(f"t{i + 1}")
            self._style(ax)
        axes[0].set_ylabel(f"t{j + 1}")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4,
                   fontsize=9, frameon=False)
        fig.suptitle(f"Step 5c - 95% region of two of the {p} parameters: the GP converges to "
                     "the exact-gradient answer as runs are added", fontsize=12,
                     color=COLOR_TEXT)
        return fig

    def misplaced_against_runs(self) -> Figure:
        """The summary: how wrong is the posterior, for a given number of runs?"""
        fig, axes = plt.subplots(1, len(self.RUNS), figsize=(13, 4.8), sharey=True,
                                 constrained_layout=True)
        for ax, (p, runs) in zip(axes, self.RUNS.items()):
            pb, cmp = self.problems[p], self.comparisons[p]
            print(f"\n  p = {p}        misplaced probability | shift of the best t "
                  "(posterior sd, worst parameter)")
            koh = cmp.misplaced(None)
            ax.axhline(koh, color=COLOR_KOH, lw=1.5, ls="--", label="K&O'H (no gradient)")
            print(f"    {'K&O-H':34s} {koh:6.1%} | {cmp.shift(None):5.2f}")
            for label, color, ls, provider in self._finite_differences(pb):
                value = cmp.misplaced(provider)
                ax.axhline(value, color=color, lw=1.8, ls=ls, label=label)
                print(f"    {label:34s} {value:6.1%} |   (J is jagged)")
            for clustered, marker, ls in ((False, "s", "--"), (True, "o", "-")):
                name = "clustered around θ" if clustered else "spread over Θ"
                values = np.empty((len(runs), self.REPEATS))
                shifts = np.empty_like(values)
                for a, n in enumerate(runs):
                    for seed in range(self.REPEATS):
                        gp = self._emulator(pb, n, seed, clustered)
                        values[a, seed] = cmp.misplaced(gp)
                        shifts[a, seed] = cmp.shift(gp)
                    print(f"    {f'GP, {n} runs {name}':34s} {np.median(values[a]):6.1%} | "
                          f"{np.median(shifts[a]):5.2f}")
                ax.fill_between(runs, values.min(axis=1), values.max(axis=1), color=COLOR_GP,
                                alpha=0.13, lw=0)
                ax.plot(runs, np.median(values, axis=1), color=COLOR_GP, marker=marker, ls=ls,
                        lw=2, ms=7, mec="white", label=f"GP, runs {name}")
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator(runs))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.set_title(f"p = {p}", fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("model runs given to the GP")
            self._style(ax)
        axes[0].set_ylim(0, 1.03)
        axes[0].set_ylabel("misplaced probability")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 5d - How wrong is the posterior? (bands: lowest to highest of "
                     f"{self.REPEATS} designs)", fontsize=12, color=COLOR_TEXT)
        return fig

    def faint_constraints(self) -> Figure:
        """Left: same gradient error, different smoothness of the bias prior.
        Right: error / constraint, one parameter at a time and for the mixes."""
        fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
        print("\n  Central difference, 1% step: same gradient error, smoother and smoother "
              "bias prior")
        print(f"    {'p':>2} {'lengthscale':>12} {'cond(H)':>9} {'angle':>6} {'eta':>7} "
              f"{'misplaced':>10}")
        for p, color in self.P_COLORS.items():
            points = []
            for lengthscale in self.LENGTHSCALES:
                pb = CalibrationProblem(p, bias_lengthscale=lengthscale)
                cmp = PosteriorComparison(pb)
                exact, central = pb.toy.exact, CentralDifference(pb.toy.simulator, 0.01)
                pairs = [(exact.gradient(pb.xi, t), central.gradient(pb.xi, t))
                         for t in cmp.samples[:50]]
                angle = np.median([pb.toy.subspace_angle(*pair) for pair in pairs])
                eta = np.median([pb.true_error(*pair).eta for pair in pairs])
                cond = np.linalg.cond(pb.H(exact.gradient(pb.xi, pb.theta)))
                points.append((eta, cmp.misplaced(central)))
                print(f"    {p:2d} {lengthscale:12g} {cond:9.1e} {angle:5.1f}° {eta:7.3f} "
                      f"{points[-1][1]:10.1%}")
            left.semilogx(*np.array(points).T, "o-", color=color, lw=2, ms=8, mec="white",
                          label=f"p = {p}")
        left.axvline(1, color=COLOR_MUTED, lw=1.5, ls="--")
        left.annotate("error = faintest constraint", (1, 0.03), xytext=(-5, 0), rotation=90,
                      textcoords="offset points", fontsize=9, color=COLOR_MUTED, ha="right")
        left.set_ylim(0, 1.03)
        left.set_xlabel("η: error / constraint, worst mix  (→ smoother bias prior)")
        left.set_ylabel("misplaced probability")
        left.set_title("Central difference, 1% step: the same angle error everywhere",
                       fontsize=11, color=COLOR_TEXT)
        left.legend(fontsize=9, frameon=False)

        pb = self.problems[8]
        central = CentralDifference(pb.toy.simulator, 0.01)
        near = [pb.true_error(pb.toy.exact.gradient(pb.xi, t), central.gradient(pb.xi, t))
                for t in pb.toy.points_near(pb.theta, 50, seed=5, rel_sd=0.01)]
        single = np.median([np.sqrt(np.diag(c.error) / np.diag(c.H)) for c in near], axis=0)
        mixes = np.median([c.error_ratios() for c in near], axis=0)
        print(f"  p = 8, lengthscale 0.1: largest error / constraint is {single.max():.2f} for a "
              f"single parameter, {mixes.max():.2f} for a mix")
        k = np.arange(1, pb.p + 1)
        right.semilogy(k, mixes[::-1], "o-", color=COLOR_CENTRAL, lw=2, ms=8, mec="white",
                       label="mixes of constraints, from clearest to faintest")
        right.semilogy(k, single, "s-", color=COLOR_EXACT, lw=2, ms=8, mec="white",
                       label="one parameter at a time (k = cycles of its wave)")
        right.axhline(1, color=COLOR_MUTED, lw=1.5, ls="--")
        right.set_xticks(k)
        right.set_xlabel("constraint")
        right.set_ylabel("sd of the error / sd of the constraint")
        right.set_title("p = 8, lengthscale 0.1: one at a time, the problem is invisible",
                        fontsize=11, color=COLOR_TEXT)
        right.legend(fontsize=9, frameon=False)
        for ax in (left, right):
            self._style(ax)
        fig.suptitle("Step 5e - The same gradient error does much more harm when some "
                     "constraints are faint", fontsize=12, color=COLOR_TEXT)
        return fig

    # ---- run ----------------------------------------------------------------------
    def run(self) -> None:
        """Print the numbers and save the figures of step 5."""
        print("\n" + "=" * 78 + "\nSTEP 5 - Calibrating several parameters\n" + "=" * 78)
        for p, cmp in self.comparisons.items():
            n = cmp.effective_samples(cmp.exact_weights)
            print(f"  p = {p}: {n:.0f} effective samples of the exact-gradient posterior")
        for figure, name in ((self.the_problem, "step5a_problem"),
                             (self.objective_along_a_line, "step5b_objective"),
                             (self.two_parameter_view, "step5c_two_parameters"),
                             (self.misplaced_against_runs, "step5d_misplaced"),
                             (self.faint_constraints, "step5e_faint_constraints")):
            figure().savefig(FIGURE_DIR / f"{name}.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step5().run()
    plt.show()


if __name__ == "__main__":
    main()
