"""
Step 7 - What to do with redundant or faint constraints?
========================================================

Step 5 showed that a faint constraint amplifies the gradient error. Step 6
showed how to recognise a redundant direction. Here we compare five ways to act
on it (method: constraint_regularizer.py). Each is plugged into the same
calibration problem with p = 8 parameters:

    impose all                 as in the paper
    drop by pairs              skip a parameter whose |rho| with another is > 0.9
    cut eigenvalues of H       skip the mixes with an eigenvalue < 1% of the largest
    soft constraint            impose each constraint as well as it is known
    drop diagnosed directions  skip what step 6 found redundant (GP + probe)

Figures:
    step7a  why something must be done: J(t) along a direction that does nothing
    step7b  the price of each remedy: with the exact gradient, and with 160 runs
    step7c  misplaced probability against the number of runs
    step7d  cutting eigenvalues of H: no tolerance works everywhere
    step7e  eta as a warning light: is the gradient good enough?

What to look for
----------------
* 7a: along a redundant direction the model does not change, so J must be flat.
  With an estimated gradient the constraint for that direction is pure error,
  and J gets hills that do not exist. A BO would climb them.
* 7b, left: with the EXACT gradient a remedy should change nothing. Dropping by
  pairs and cutting H both do harm here: they throw away constraints that
  matter. "Drop by pairs" also misses the triple.
* 7b, right, and 7c: dropping only the diagnosed directions costs nothing when
  every parameter matters, and helps when one does not.
* The soft constraint is a disappointment. Softening a faint constraint is
  halfway to deleting it, and step 5 showed that faint does not mean useless.
* No remedy replaces runs. With a smooth prior every method is still poor for the
  redundant cases at 160 runs. The posterior is long and flat along a redundant
  direction, so it reaches far from the runs, where the gradient is poor. Taking
  the direction out of the SEARCH as well should help (part 3c).
* 7e: the GP can estimate eta by itself. A large value says "not yet". A small
  value is no guarantee: it knows nothing of a constraint dropped on purpose.

How it is scored
----------------
Misplaced probability, against the exact gradient with every constraint. For the
triple one constraint reads 0 = 0; the reference skips it. For the pair with
rho = 0.999 the last constraint is weak but real, so dropping it has a price
(about 25%), even though the diagnostic calls the direction redundant.

CAVEATS. The runs are clustered around the true theta (as in step 5), and the
diagnostic looks at points near it. One value of p, one toy, 3 designs per point.

Run with:   uv run --group examples python examples/studies/gradient_study/step7_regularization.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

from collinearity import CollinearityDiagnostic, CollinearityReport, DirectionProbe
from constraint_regularizer import (
    ConstraintRegularizer,
    DropRedundant,
    EigenvalueTruncation,
    HardConstraint,
    PairwiseDrop,
    SoftConstraint,
)
from gradient_core import GPEmulatorGradient, GradientProvider
from multi_parameter_calibration import CalibrationProblem, PosteriorComparison
from multi_parameter_toy import GradientCorrelation
from section32_toy import (
    COLOR_CENTRAL,
    COLOR_EXACT,
    COLOR_FORWARD,
    COLOR_GP,
    COLOR_GRID,
    COLOR_MUTED,
    COLOR_TEXT,
    FIGURE_DIR,
)

#: One colour and marker per remedy, in every figure of this step.
STYLES = {
    HardConstraint.name: (COLOR_FORWARD, "s"),
    PairwiseDrop.name: (COLOR_CENTRAL, "^"),
    EigenvalueTruncation.name: ("#6a4ce2", "D"),
    SoftConstraint.name: ("#c98a00", "v"),
    DropRedundant.name: (COLOR_GP, "o"),
}


@dataclass
class Case:
    """One calibration problem, its reference posterior, and the results so far."""

    name: str
    correlation: np.ndarray
    lengthscale: float
    #: misplaced probability: [remedy][runs] -> one value per design; runs = 0: exact gradient
    misplaced: dict[str, dict[int, list[float]]] = field(default_factory=dict)
    #: (eta expected by the GP, actual eta, misplaced), after dropping the diagnosed directions
    warning: list[tuple[float, float, float]] = field(default_factory=list)

    TOLERANCE = 0.01                # of the diagnostic, as in step 6
    PROBE_CENTRES = 3
    WIDEST_SD = 0.6                 # for flat directions: about that of a uniform on [-1, 1]

    @cached_property
    def problem(self) -> CalibrationProblem:
        return CalibrationProblem(len(self.correlation), self.correlation, self.lengthscale)

    @cached_property
    def comparison(self) -> PosteriorComparison:
        # 1e-12: skips a constraint only if it is 0 = 0 up to rounding
        return PosteriorComparison(self.problem, n_samples=1200, widest_sd=self.WIDEST_SD,
                                   exact_regularizer=EigenvalueTruncation(1e-12))

    def emulator(self, runs: int, seed: int) -> GPEmulatorGradient:
        toy = self.problem.toy
        return GPEmulatorGradient.from_runs(
            toy.simulator, toy.x, toy.clustered_runs(self.problem.theta, runs, seed))

    def diagnosis(self, provider: GradientProvider, seed: int = 0
                  ) -> tuple[CollinearityReport, int]:
        """Step 6, near the optimum: the GP names the suspects, the probe checks them.
        Returns the report and the number of redundant directions."""
        pb, toy = self.problem, self.problem.toy
        report = CollinearityDiagnostic(provider, toy.x, pb.w, toy.box, self.TOLERANCE).examine(
            toy.points_near(pb.theta, 40, seed=9))
        n = DirectionProbe(toy.simulator, toy.x, pb.w).count_redundant(
            report, toy.points_near(pb.theta, self.PROBE_CENTRES, seed=100 + seed),
            self.TOLERANCE)
        return report, n

    def diagnose(self, provider: GradientProvider, seed: int = 0) -> DropRedundant:
        """The remedy that follows from the diagnosis."""
        return DropRedundant(*self.diagnosis(provider, seed), self.problem.toy.box)

    def remedies(self, provider: GradientProvider, seed: int = 0) -> list[ConstraintRegularizer]:
        return [HardConstraint(), PairwiseDrop(0.9), EigenvalueTruncation(1e-2),
                SoftConstraint(), self.diagnose(provider, seed)]

    def score(self, provider: GradientProvider, remedy: ConstraintRegularizer) -> float:
        """Misplaced probability; nan if the matrices cannot be inverted at all."""
        try:
            return self.comparison.misplaced(provider, remedy)
        except np.linalg.LinAlgError:
            return np.nan

    def evaluate(self, provider: GradientProvider, runs: int, seed: int = 0) -> None:
        """Score every remedy with this gradient, and record eta."""
        for remedy in self.remedies(provider, seed):
            value = self.score(provider, remedy)
            self.misplaced.setdefault(remedy.name, {}).setdefault(runs, []).append(value)
        if runs:                                        # remedy is now DropRedundant
            self.warning.append((*self.eta(provider, remedy), value))

    def eta(self, provider: GradientProvider, remedy: DropRedundant) -> tuple[float, float]:
        """Median near theta of eta for the constraints kept: expected by the GP, and actual."""
        pb, expected, actual = self.problem, [], []
        for t in pb.toy.points_near(pb.theta, 30, seed=11, rel_sd=0.02):
            G, c = pb.constraints(provider, t)
            expected.append(c.along(remedy.kept).eta)
            actual.append(pb.true_error(pb.toy.exact.gradient(pb.xi, t), G)
                          .along(remedy.kept).eta)
        return float(np.median(expected)), float(np.median(actual))


def evaluate_case(case: Case, all_runs: tuple[int, ...], designs: int) -> Case:
    """Every remedy on one case. A function of its own so that it can run in
    another process: the cases do not depend on each other."""
    case.evaluate(case.problem.toy.exact, runs=0)
    for runs in all_runs:
        for seed in range(designs):
            case.evaluate(case.emulator(runs, seed), runs, seed)
    return case


class Step7:
    """Step 7: five ways to treat redundant and faint constraints."""

    P = 8
    RUNS = (40, 80, 160)
    DESIGNS = 3
    WORKERS = 4                     # cases evaluated at the same time
    PRIORS = ((0.05, "rough bias prior"), (0.1, "smooth bias prior"))
    TOLERANCES = np.logspace(-8, -1, 8)
    PRICE_MAP = LinearSegmentedColormap.from_list("price", ["#f4f8fd", "#84b9f3", "#1b64be"])

    def __init__(self):
        correlations = (("Independent", GradientCorrelation.independent(self.P)),
                        ("Pair, ρ = 0.95", GradientCorrelation.pair(self.P, 0.95)),
                        ("Pair, ρ = 0.999", GradientCorrelation.pair(self.P, 0.999)),
                        ("Hidden triple", GradientCorrelation.hidden_triple(self.P)))
        #: rows: bias priors; columns: correlations
        self.cases = [[Case(name, C, lengthscale) for name, C in correlations]
                      for lengthscale, _ in self.PRIORS]

    @staticmethod
    def _style(ax: Axes) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=COLOR_GRID, lw=0.8)
        ax.set_axisbelow(True)

    def _evaluate_all(self) -> None:
        """Every remedy on every case; the numbers behind 7b, 7c and 7e."""
        with ProcessPoolExecutor(self.WORKERS) as pool:
            jobs = [[pool.submit(evaluate_case, case, self.RUNS, self.DESIGNS) for case in row]
                    for row in self.cases]
            self.cases = [[job.result() for job in row] for row in jobs]
        print(f"\n  Misplaced probability, p = {self.P} (median of {self.DESIGNS} designs)")
        for (_, prior), row in zip(self.PRIORS, self.cases):
            print(f"\n  {prior:36s}" + "".join(f"{name:>27s}" for name in STYLES))
            for case in row:
                for runs in (0, *self.RUNS):
                    values = [np.median(case.misplaced[name][runs]) for name in STYLES]
                    label = f"GP, {runs} runs" if runs else "exact gradient"
                    print(f"    {case.name:17s}{label:17s}" + "".join(
                        f"{'fails' if np.isnan(v) else format(v, '.1%'):>27s}" for v in values))

    # ---- figures ----------------------------------------------------------------
    def along_a_redundant_direction(self) -> Figure:
        """J(t) when three parameters move together and the output stays the same."""
        p = 4
        case = Case("Hidden triple", GradientCorrelation.hidden_triple(p), 0.1)
        pb, exact = case.problem, case.problem.toy.exact
        move = np.array([-1 / np.sqrt(2), -1 / np.sqrt(2), 1.0, 0.0])
        steps = np.linspace(-0.7, 0.7, 141)
        line = pb.theta + np.outer(steps, move)
        J_exact = np.array([pb.J(exact, t, EigenvalueTruncation(1e-12)) for t in line])
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharex=True, sharey=True,
                                 constrained_layout=True)
        print(f"\n  J(t) along the redundant direction (p = {p}): highest - lowest value")
        print(f"    {'exact gradient':38s} {np.ptp(J_exact):6.2f}")
        for ax, runs in zip(axes, (20, 40, 80)):
            gp = case.emulator(runs, seed=0)
            ax.plot(steps, J_exact - J_exact[0], color=COLOR_EXACT, lw=6, alpha=0.18,
                    label="exact gradient: flat")
            for remedy in (HardConstraint(), SoftConstraint(), case.diagnose(gp)):
                J = np.array([pb.J(gp, t, remedy) for t in line])
                ax.plot(steps, J - J_exact[0], color=STYLES[remedy.name][0], lw=1.9,
                        label=remedy.name)
                print(f"    {f'{runs} runs, {remedy.name}':38s} {np.ptp(J):6.2f}")
            ax.set_title(f"{runs} runs", fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("change of t₃ (t₁ and t₂ compensate)")
            self._style(ax)
        axes[0].set_ylabel("J(t) − exact J")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 7a - Along a redundant direction the model does not change, but an "
                     "estimated constraint invents hills in J", fontsize=12, color=COLOR_TEXT)
        return fig

    def price_of_each_remedy(self) -> Figure:
        """Misplaced probability: remedies against cases, exact and estimated gradient."""
        cases = [c for row in self.cases for c in row]
        most = self.RUNS[-1]
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.9), sharey=True, constrained_layout=True)
        for ax, runs, title in ((axes[0], 0, "Exact gradient: a good remedy changes nothing"),
                                (axes[1], most, f"GP gradient, {most} runs")):
            table = np.array([[np.median(c.misplaced[name][runs]) for c in cases]
                              for name in STYLES])
            image = ax.imshow(np.nan_to_num(table, nan=1.0), cmap=self.PRICE_MAP, vmin=0, vmax=1,
                              aspect="auto")
            for i, j in np.ndindex(table.shape):
                v = table[i, j]
                ax.text(j, i, "fails" if np.isnan(v) else f"{v:.0%}", ha="center", va="center",
                        fontsize=10, color="white" if np.isnan(v) or v > 0.6 else COLOR_TEXT)
            ax.axvline(len(self.cases[0]) - 0.5, color="white", lw=6)
            ax.set_xticks(range(len(cases)), [c.name.replace(", ", "\n").replace(" t", "\nt")
                                              for c in cases], fontsize=8)
            ax.set_yticks(range(len(STYLES)), STYLES)
            ax.tick_params(length=0)
            ax.spines[:].set_visible(False)
            ax.set_title(f"{title}\n", fontsize=11, color=COLOR_TEXT)
            for (_, prior), x in zip(self.PRIORS, (1.5, 5.5)):
                ax.text(x, -0.58, prior, ha="center", va="bottom", fontsize=9.5,
                        color=COLOR_MUTED)
        fig.colorbar(image, ax=axes, shrink=0.85, label="misplaced probability")
        fig.suptitle(f"Step 7b - The price of each remedy (p = {self.P})", fontsize=12,
                     color=COLOR_TEXT)
        return fig

    def against_runs(self) -> Figure:
        """Misplaced probability against the number of runs, for every case."""
        fig, axes = plt.subplots(2, len(self.cases[0]), figsize=(14, 7.4), sharex=True,
                                 sharey=True, constrained_layout=True)
        for (_, prior), row, axes_row in zip(self.PRIORS, self.cases, axes):
            for case, ax in zip(row, axes_row):
                for name, (color, marker) in STYLES.items():
                    best = name == DropRedundant.name
                    ax.plot(self.RUNS, [np.median(case.misplaced[name][n]) for n in self.RUNS],
                            color=color, marker=marker, ms=9 if best else 7, mec="white",
                            lw=2.6 if best else 1.6, zorder=3 if best else 2, label=name)
                self._style(ax)
                ax.set_xscale("log")
                ax.xaxis.set_major_locator(FixedLocator(self.RUNS))
                ax.xaxis.set_minor_locator(NullLocator())
                ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
            axes_row[0].set_ylabel(f"{prior}\nmisplaced probability")
        for case, top, bottom in zip(self.cases[0], *axes):
            top.set_title(case.name, fontsize=11, color=COLOR_TEXT)
            bottom.set_xlabel("model runs given to the GP")
        axes[0, 0].set_ylim(0, 1.03)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=5,
                   fontsize=9, frameon=False)
        fig.suptitle(f"Step 7c - Dropping only the diagnosed directions, against the "
                     f"alternatives (p = {self.P}, median of {self.DESIGNS} designs)\n"
                     "A line you cannot see lies exactly under the green one, or under the "
                     "orange one for the triple",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    def no_good_tolerance(self) -> Figure:
        """Cutting eigenvalues of H, against its tolerance, in two opposite cases."""
        runs = self.RUNS[-1]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), sharex=True, sharey=True,
                                 constrained_layout=True)
        print(f"\n  Cutting eigenvalues of H, {runs} runs: misplaced against the tolerance")
        print(f"    {'':38s}" + "".join(f"{tol:9.0e}" for tol in self.TOLERANCES))
        for ax, case, prior in ((axes[0], self.cases[0][3], self.PRIORS[0][1]),
                                (axes[1], self.cases[1][0], self.PRIORS[1][1])):
            gps = [case.emulator(runs, seed) for seed in range(self.DESIGNS)]
            values = [np.median([case.score(gp, EigenvalueTruncation(tol)) for gp in gps])
                      for tol in self.TOLERANCES]
            color, marker = STYLES[EigenvalueTruncation.name]
            ax.semilogx(self.TOLERANCES, values, color=color, marker=marker, ms=7, mec="white",
                        lw=2, label=EigenvalueTruncation.name)
            ax.axhline(np.median(case.misplaced[DropRedundant.name][runs]),
                       color=STYLES[DropRedundant.name][0], lw=2, ls="--",
                       label=f"{DropRedundant.name} (no tolerance on H)")
            ax.set_title(f"{case.name}, {prior}", fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("tolerance: cut eigenvalues below this fraction of the largest")
            self._style(ax)
            print(f"    {f'{case.name}, {prior}':38s}" + "".join(f"{v:9.1%}" for v in values))
        axes[0].set_ylim(0, 1.03)
        axes[0].set_ylabel("misplaced probability")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2,
                   fontsize=9, frameon=False)
        fig.suptitle(f"Step 7d - The tolerance that cures one problem causes the other "
                     f"({runs} runs)", fontsize=12, color=COLOR_TEXT)
        return fig

    def warning_light(self) -> Figure:
        """eta expected by the GP: against the actual one, and against the damage."""
        fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        everything = []
        for (_, prior), row, color, marker in zip(self.PRIORS, self.cases,
                                                  ("#84b9f3", "#0e3d7e"), "os"):
            expected, actual, damage = np.array([w for c in row for w in c.warning]).T
            everything.append((expected, actual, damage))
            left.loglog(actual, expected, marker, color=color, ms=8, mec="white", label=prior)
            right.semilogx(expected, damage, marker, color=color, ms=8, mec="white", label=prior)
        expected, actual, damage = np.hstack(everything)
        limits = [0.8 * min(expected.min(), actual.min()), 1.25 * max(expected.max(),
                                                                      actual.max())]
        left.plot(limits, limits, color=COLOR_MUTED, lw=1.5, ls="--", zorder=1, label="equal")
        left.set_xlabel("actual η (needs the exact gradient)")
        left.set_ylabel("η expected by the GP")
        left.set_title("The GP knows roughly how good its constraints are", fontsize=11,
                       color=COLOR_TEXT)
        right.axvline(1, color=COLOR_MUTED, lw=1.5, ls="--")
        right.set_ylim(0, 1.03)
        right.set_xlabel("η expected by the GP")
        right.set_ylabel("misplaced probability")
        right.set_title("A large expected η: do not trust the posterior yet", fontsize=11,
                        color=COLOR_TEXT)
        for ax in (left, right):
            ax.legend(fontsize=9, frameon=False, loc="upper left")
            self._style(ax)
        print("\n  eta expected by the GP, after dropping the diagnosed directions:")
        ratio = expected / actual
        print(f"    expected / actual: median {np.median(ratio):.2f}, "
              f"from {ratio.min():.2f} to {ratio.max():.2f}")
        for low, high in ((0, 0.1), (0.1, 0.3), (0.3, 1), (1, np.inf)):
            m = damage[(expected > low) & (expected <= high)]
            if len(m):
                print(f"    eta {low:g} to {high:g}: {len(m):2d} cases, misplaced "
                      f"{m.min():.0%} to {m.max():.0%}, median {np.median(m):.0%}")
        fig.suptitle("Step 7e - η as a warning light: is the gradient good enough for the "
                     "constraints?", fontsize=12, color=COLOR_TEXT)
        return fig

    # ---- run ----------------------------------------------------------------------
    def run(self) -> None:
        """Print the numbers and save the figures of step 7."""
        print("\n" + "=" * 78 + "\nSTEP 7 - Acting on redundant and faint constraints\n"
              + "=" * 78)
        self._evaluate_all()
        for figure, name in ((self.along_a_redundant_direction, "step7a_false_hills"),
                             (self.price_of_each_remedy, "step7b_price"),
                             (self.against_runs, "step7c_runs"),
                             (self.no_good_tolerance, "step7d_tolerance"),
                             (self.warning_light, "step7e_warning_light")):
            figure().savefig(FIGURE_DIR / f"{name}.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step7().run()
    plt.show()


if __name__ == "__main__":
    main()
