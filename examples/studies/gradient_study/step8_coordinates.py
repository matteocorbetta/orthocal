"""
Step 8 - Search in better coordinates
=====================================

Step 7 stopped imposing constraints along redundant directions, and the hidden
triple was still poor. The reason: nothing limits the posterior along a redundant
direction, so it reaches far from the runs, where the gradient is unknown. Here we
also take the direction out of the coordinates the emulators work in (method:
parameter_transform.py). Three sets of coordinates are compared:

    original parameters           t, as in step 7
    redundant directions removed  slide every point along the redundant direction
                                  to a common reference: one coordinate less
    removed and whitened          the same, then make the effects of the remaining
                                  coordinates equal and uncorrelated

All of them use the SAME runs, the same diagnosis and the same remedy of step 7.
Only the coordinates change.

Figures:
    step8a  what the two changes do, for 2 parameters
    step8b  misplaced probability: the emulator of f, in each set of coordinates
    step8c  the BO's emulator of J, in each set of coordinates

What to look for
----------------
* 8b, triple: the same runs are worth much more. In t they are scattered along a
  direction that does not matter; once that is removed, they are close together.
* 8b: whitening does nothing for the constraints (they depend only on the SPACE of
  the gradients). It helps only by making f easier to learn, for the pair with
  rho = 0.95 and few runs.
* 8c: J has a long ridge along a weak direction. A GP with one lengthscale per
  parameter cannot follow a slanted ridge. This is where whitening earns its keep.
* 8a, and the last table: the price. The box becomes a slanted shape, and part of
  the box around it belongs to no allowed parameter.

CAVEATS. The toy is kind to "removed": there, each remaining coordinate moves one
wave only. The runs are clustered around the true theta. In 8c, J is computed with
the exact gradient, to look at one difficulty at a time.

Run with:   uv run --group examples python examples/studies/gradient_study/step8_coordinates.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

from constraint_regularizer import DropRedundant, EigenvalueTruncation
from gradient_core import GPEmulator
from multi_parameter_toy import GradientCorrelation
from parameter_transform import (
    IdentityTransform,
    ParameterTransform,
    RemoveRedundant,
    TransformedGradient,
    TransformedSimulator,
    Whitening,
)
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
from step7_regularization import Case

#: colour, marker, line style and size of each set of coordinates
STYLES = {IdentityTransform.name: (COLOR_FORWARD, "s", "-", 7),
          RemoveRedundant.name: (COLOR_GP, "o", "-", 10),
          Whitening.name: (COLOR_CENTRAL, "D", "--", 5)}


@dataclass
class CoordinateCase(Case):
    """A case of step 7, solved in each set of coordinates."""

    #: [coordinates][number of J values] -> typical error of the emulator of J, per design
    surrogate: dict[str, dict[int, list[float]]] = field(default_factory=dict)
    #: sd of J over the posterior: the error of an emulator that has learned nothing
    J_sd: float = np.nan

    def transforms(self, report, n_redundant: int) -> list[ParameterTransform]:
        box = self.problem.toy.box
        return [IdentityTransform(box), RemoveRedundant(report, n_redundant, box),
                Whitening(report, n_redundant, box)]

    def evaluate_coordinates(self, runs: int, seed: int) -> None:
        """Misplaced probability when the emulator of f works in each set of coordinates."""
        toy = self.problem.toy
        gp = self.emulator(runs, seed)
        diagnosis = self.diagnosis(gp, seed)
        remedy = DropRedundant(*diagnosis, toy.box)
        for transform in self.transforms(*diagnosis):
            gradient = TransformedGradient.from_runs(gp.emulator.T, gp.emulator.F, toy.x,
                                                     transform)
            self.misplaced.setdefault(transform.name, {}).setdefault(runs, []).append(
                self.score(gradient, remedy))

    def evaluate_surrogate(self, all_values: tuple[int, ...], designs: int) -> None:
        """How well does a GP learn J from a few of its values? Tested on the posterior."""
        pb, exact, reference = self.problem, self.problem.toy.exact, EigenvalueTruncation(1e-12)
        diagnosis = self.diagnosis(self.emulator(max(all_values), seed=0))
        rng = np.random.default_rng(1)
        test = self.comparison.samples[rng.choice(len(self.comparison.samples), 300,
                                                  p=self.comparison.exact_weights)]
        J_test = np.array([pb.J(exact, t, reference) for t in test])
        self.J_sd = float(J_test.std())
        for n in all_values:
            for seed in range(designs):
                T = pb.toy.points_near(pb.theta, n, seed, rel_sd=0.05)
                J = np.array([pb.J(exact, t, reference) for t in T])
                for transform in self.transforms(*diagnosis):
                    gp = GPEmulator(transform.box, np.zeros(1)).add_runs(
                        transform.to_search(T), J[:, None])
                    error = [gp.mean(transform.to_search(t))[0] for t in test] - J_test
                    self.surrogate.setdefault(transform.name, {}).setdefault(n, []).append(
                        float(np.sqrt(np.mean(error**2))))


def evaluate_case(case: CoordinateCase, all_runs: tuple[int, ...], designs: int,
                  with_surrogate: bool) -> CoordinateCase:
    """Everything about one case, in a process of its own."""
    for runs in all_runs:
        for seed in range(designs):
            case.evaluate_coordinates(runs, seed)
    if with_surrogate:
        case.evaluate_surrogate(all_runs, designs)
    return case


class Step8:
    """Step 8: the original parameters against better coordinates."""

    P = 8
    RUNS = (40, 80, 160)
    DESIGNS = 3
    WORKERS = 4
    PRIORS = ((0.05, "rough bias prior"), (0.1, "smooth bias prior"))
    CASES = (("Independent", GradientCorrelation.independent(P)),
             ("Pair, ρ = 0.95", GradientCorrelation.pair(P, 0.95)),
             ("Pair, ρ = 0.999", GradientCorrelation.pair(P, 0.999)),
             ("Hidden triple", GradientCorrelation.hidden_triple(P)))

    def __init__(self):
        self.cases = [[CoordinateCase(name, C, lengthscale) for name, C in self.CASES]
                      for lengthscale, _ in self.PRIORS]

    @staticmethod
    def _style(ax: Axes) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=COLOR_GRID, lw=0.8)
        ax.set_axisbelow(True)

    def _evaluate_all(self) -> None:
        """The numbers behind 8b and 8c."""
        with ProcessPoolExecutor(self.WORKERS) as pool:
            jobs = [[pool.submit(evaluate_case, case, self.RUNS, self.DESIGNS, i == 0)
                     for case in row] for i, row in enumerate(self.cases)]
            self.cases = [[job.result() for job in row] for row in jobs]
        header = "".join(f"{name:>31s}" for name in STYLES)
        print(f"\n  Misplaced probability, p = {self.P} (median of {self.DESIGNS} designs)")
        for (_, prior), row in zip(self.PRIORS, self.cases):
            print(f"\n  {prior:32s}{header}")
            for case in row:
                for n in self.RUNS:
                    print(f"    {case.name:17s}{n:4d} runs    " + "".join(
                        f"{np.median(case.misplaced[name][n]):31.1%}" for name in STYLES))
        print("\n  Typical error of a GP for J, over the posterior (rough bias prior)")
        print(f"  {'':32s}{header}")
        for case in self.cases[0]:
            for n in self.RUNS:
                print(f"    {case.name:17s}{n:4d} values  " + "".join(
                    f"{np.median(case.surrogate[name][n]):31.2f}" for name in STYLES))
            print(f"    {'':17s}(J varies by {case.J_sd:.2f} over the posterior)")

    def _price(self) -> None:
        """How much of the search box is usable, and whether the round trip is exact."""
        print("\n  The price: share of the search box that belongs to an allowed t")
        for case in self.cases[0]:
            toy = case.problem.toy
            transforms = case.transforms(*case.diagnosis(case.emulator(80, 0)))
            for transform in transforms[1:]:
                u = np.random.default_rng(0).random((2000, transform.m))
                S = transform.box.low + u * transform.box.width
                share = np.mean([transform.feasible(s) for s in S])
                # run the model at t, and at the t that the transform picks for the same s
                model = TransformedSimulator(toy.clean, transform)
                change = np.sqrt(np.mean([
                    case.problem.w @ (model.f(toy.x, transform.to_search(t))
                                      - toy.clean.f(toy.x, t)) ** 2
                    for t in toy.random_t(200, seed=3)]))
                print(f"    {case.name:17s}{transform.name:30s}{transform.m} coordinates   "
                      f"usable {share:4.0%}   output changes by {change:.4f} "
                      "when a point is slid")

    # ---- figures ----------------------------------------------------------------
    def what_the_changes_do(self) -> Figure:
        """Two parameters: sliding along a redundant direction, and whitening a ridge."""
        fig, (slide, ridge, round_) = plt.subplots(1, 3, figsize=(15, 6.0),
                                                   constrained_layout=True)
        # --- left: a redundant direction
        case = CoordinateCase("redundant", GradientCorrelation.pair(2, 1.0), 0.05)
        toy = case.problem.toy
        transform = case.transforms(*case.diagnosis(case.emulator(20, 0)))[1]
        kept = int(np.setdiff1d([0, 1], transform.absorbed)[0])
        T = toy.spread_runs(9, seed=4)
        for t in T:
            ends = np.array([t + c * transform.null[:, 0] for c in (-5, 5)])
            slide.plot(*ends.T, color="#c2c2c2", lw=1, zorder=1)
        for t in T:
            end = transform.centre + transform.A @ transform.to_search(t)
            slide.annotate("", end, t, arrowprops={"arrowstyle": "-|>", "color": COLOR_GP,
                                                   "lw": 1.3, "shrinkA": 4, "shrinkB": 3})
            slide.plot(*end, "o", color=COLOR_GP, ms=8, mec="white", zorder=4)
        slide.plot(*T.T, "o", color=COLOR_EXACT, ms=7, mec="white", zorder=3)
        slide.plot([-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1], color=COLOR_TEXT, lw=1.6)
        slide.set_xlim(-2.1, 2.1)
        slide.set_ylim(-2.1, 2.1)
        slide.set_title("ρ = 1: slide the runs along the grey lines\n"
                        "(the output does not change along a line)", fontsize=11, color=COLOR_TEXT)
        slide.set_xlabel("t₁")
        slide.set_ylabel("t₂")
        slide.legend(handles=[
            plt.Line2D([], [], ls="", marker="o", ms=7, mec="white", color=COLOR_EXACT,
                       label="runs, in t"),
            plt.Line2D([], [], ls="", marker="o", ms=8, mec="white", color=COLOR_GP,
                       label=f"the same runs: one coordinate, in units of t{kept + 1}"),
            plt.Line2D([], [], color=COLOR_TEXT, lw=1.6, label="Θ, the allowed box")],
            loc="lower left", fontsize=8.5, framealpha=1, edgecolor="white")

        # --- middle and right: a ridge
        case = CoordinateCase("ridge", GradientCorrelation.pair(2, 0.95), 0.05)
        pb, toy = case.problem, case.problem.toy
        transform = case.transforms(*case.diagnosis(case.emulator(20, 0)))[2]
        levels = (-50, -20, -8, -2)
        for ax, box, to_t in ((ridge, toy.box, lambda s: s), (round_, transform.box, None)):
            a, b = (np.linspace(lo, hi, 91) for lo, hi in zip(box.low, box.high))
            J = np.full((len(b), len(a)), np.nan)
            for i, j in np.ndindex(J.shape):
                s = np.array([a[j], b[i]])
                if to_t is not None:
                    J[i, j] = pb.J(toy.exact, s)
                elif transform.feasible(s):
                    J[i, j] = pb.J(toy.exact, transform.to_model(s))
            ax.contourf(a, b, J - np.nanmax(J), levels=[*levels, 0.01],
                        colors=["#dcebfb", "#a9cdf6", "#519ced", "#0e3d7e"])
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]], float)
        ridge.plot(*corners.T, color=COLOR_TEXT, lw=1.6, label="Θ, the allowed box")
        round_.plot(*transform.to_search(corners).T, color=COLOR_TEXT, lw=1.6,
                    label="Θ, the allowed box")
        lo, hi = transform.box.low, transform.box.high
        round_.plot([lo[0], hi[0], hi[0], lo[0], lo[0]], [lo[1], lo[1], hi[1], hi[1], lo[1]],
                    color=COLOR_MUTED, lw=1.5, ls="--", label="the box a BO would search")
        ridge.set_title("ρ = 0.95: J has a slanted ridge\n"
                        "(blue: J within 2, 8, 20 and 50 of its maximum)", fontsize=11,
                        color=COLOR_TEXT)
        round_.set_title("The same J, whitened:\n"
                         "round, but the allowed box is slanted", fontsize=11,
                         color=COLOR_TEXT)
        ridge.set_xlabel("t₁")
        ridge.set_ylabel("t₂")
        round_.set_xlabel("s₁")
        round_.set_ylabel("s₂")
        ridge.set_xlim(-1.15, 1.15)
        ridge.set_ylim(-1.15, 1.15)
        round_.set_xlim(1.12 * lo[0], 1.12 * hi[0])
        round_.set_ylim(1.12 * lo[1], 1.12 * hi[1])
        ridge.legend(loc="lower left", bbox_to_anchor=(0.07, 0.07), fontsize=8.5, frameon=False)
        round_.legend(loc="lower right", bbox_to_anchor=(0.95, 0.06), fontsize=8.5,
                      frameon=False)
        for ax in (slide, ridge, round_):
            ax.set_aspect("equal")
            self._style(ax)
        fig.suptitle("Step 8a - Two changes of coordinates: remove a direction (left), whiten "
                     "(centre and right)", fontsize=12, color=COLOR_TEXT)
        return fig

    def _lines(self, ax: Axes, values: dict[str, dict[int, list[float]]]) -> None:
        for name, (color, marker, ls, size) in STYLES.items():
            ax.plot(self.RUNS, [np.median(values[name][n]) for n in self.RUNS], color=color,
                    marker=marker, ls=ls, ms=size, mec="white", lw=2, label=name)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(self.RUNS))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        self._style(ax)

    def misplaced_against_runs(self) -> Figure:
        """The emulator of f in each set of coordinates."""
        fig, axes = plt.subplots(2, len(self.CASES), figsize=(14, 7.2), sharex=True, sharey=True,
                                 constrained_layout=True)
        for (_, prior), row, axes_row in zip(self.PRIORS, self.cases, axes):
            for case, ax in zip(row, axes_row):
                self._lines(ax, case.misplaced)
            axes_row[0].set_ylabel(f"{prior}\nmisplaced probability")
        for case, top, bottom in zip(self.cases[0], *axes):
            top.set_title(case.name, fontsize=11, color=COLOR_TEXT)
            bottom.set_xlabel("model runs given to the GP")
        axes[0, 0].set_ylim(0, 1.03)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 8b - The same runs, in better coordinates: the posterior "
                     f"(p = {self.P}, median of {self.DESIGNS} designs)\n"
                     "With nothing to remove, green lies exactly on blue", fontsize=12,
                     color=COLOR_TEXT)
        return fig

    def emulator_of_J(self) -> Figure:
        """The BO's own GP in each set of coordinates."""
        fig, axes = plt.subplots(1, len(self.CASES), figsize=(14, 4.6), sharex=True, sharey=True,
                                 constrained_layout=True)
        for case, ax in zip(self.cases[0], axes):
            self._lines(ax, case.surrogate)
            ax.axhline(case.J_sd, color=COLOR_MUTED, lw=1.5, ls=":",
                       label="how much J varies over the posterior")
            ax.set_yscale("log")
            ax.set_title(case.name, fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("values of J given to the GP")
        axes[0].set_ylabel("typical error of the GP for J")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 8c - The BO's emulator of J: useful only below the dotted line "
                     f"(p = {self.P}, median of {self.DESIGNS} designs)\n"
                     "With nothing to remove, green lies exactly on blue", fontsize=12,
                     color=COLOR_TEXT)
        return fig

    # ---- run ----------------------------------------------------------------------
    def run(self) -> None:
        """Print the numbers and save the figures of step 8."""
        print("\n" + "=" * 78 + "\nSTEP 8 - Searching in better coordinates\n" + "=" * 78)
        self._evaluate_all()
        self._price()
        for figure, name in ((self.what_the_changes_do, "step8a_coordinates"),
                             (self.misplaced_against_runs, "step8b_misplaced"),
                             (self.emulator_of_J, "step8c_emulator_of_J")):
            figure().savefig(FIGURE_DIR / f"{name}.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step8().run()
    plt.show()


if __name__ == "__main__":
    main()
