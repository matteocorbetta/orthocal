"""
Step 9 - The full calibration loop
==================================

So far the runs were placed around the true theta, which nobody knows. Here a real
Bayesian optimisation has to find the way by itself, one model run at a time, from
12 runs spread over the whole box. The BO package is BoTorch (botorch_advisor.py).
The loop does not depend on it (calibration_loop.py).

After every run:  refit the emulator of f -> new gradient -> new J at ALL runs ->
BoTorch chooses the next run. From time to time the diagnosis of step 6 is repeated.
Its probe runs count towards the budget.

Five ways to treat the gradient, each with the same budget:

    no gradient (K&O'H)                 the bias prior knows nothing of the model
    exact gradient                      a toy's privilege: the best we could hope for
    GP gradient, impose all             steps 1 to 5
    GP gradient, redundancies not imposed     + diagnosis and remedy (steps 6, 7)
    GP gradient, redundancies removed         + coordinates (step 8)

Figures:
    step9a  one loop, run by run: where the runs go, and how old values of J change
    step9b  how good the best run is, and what eta says about it
    step9c  the posterior at the end

What to look for
----------------
* 9a, right: the J of a run is not a fixed number. It changes when the gradient
  improves. Hence "J at all runs, after every run".
* 9b, top: as an optimiser, every treatment behaves in much the same way. The
  number of good runs found says little about the gradient.
* 9b, bottom, and 9c: the difference is in what we conclude. With a hidden
  redundancy, "impose all" ends with a wrong posterior, however many runs it has.
  And eta says so during the loop, without knowing the truth.
* 9c, open markers: in practice the output at a new t is not known either, and has
  to come from the emulator. With a redundancy this now costs more than the
  gradient. The reason is in 9a, left: few runs are close to the best model. BO
  looks for the TOP of J; a posterior needs J all around it.
* 9c, last two rows: step 8 promised more than the loop delivers. Removing the
  direction does not help to find a good run, and the posterior from the runs gets
  worse in most loops.
  The direction is only ESTIMATED. A small error in it is harmless for the
  gradient, but the emulated output must be right to a fraction of the
  measurement noise, and in the reduced coordinates it can never learn better.

How it is scored
----------------
Loss of the best run: J(best possible) - J(best run), both with the exact gradient.
A typical draw from the posterior itself loses about (number of parameters that
matter) / 2, so a loss of 2 is as good as it needs to be.
Misplaced probability: as in steps 5, 7 and 8.

CAVEATS. p = 4, one toy, 10 loops for each treatment: small differences between the
lines at the top of 9b mean nothing. The posterior from the runs ignores the
emulator's own uncertainty about the output.

Run with:   uv run --group examples python examples/studies/gradient_study/step9_loop.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from botorch_advisor import BoTorchAdvisor
from calibration_loop import (
    CalibrationLoop,
    DiagnosedGradient,
    EmulatedGradient,
    KnownGradient,
    RunArchive,
    Treatment,
)
from constraint_regularizer import EigenvalueTruncation
from multi_parameter_toy import GradientCorrelation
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
from step7_regularization import Case

#: skips a constraint only if it is 0 = 0 up to rounding
EVERY_REAL_CONSTRAINT = EigenvalueTruncation(1e-12)


@dataclass
class LoopResult:
    """One loop, scored against the truth."""

    runs: list[int]
    loss: list[float]                   # of the best run, at each turn
    eta: list[float]
    n_redundant: list[int]
    J: list[np.ndarray]
    distance: np.ndarray                # of each run's output from the best model's
    misplaced: float                    # posterior with the model's own output
    misplaced_from_runs: float          # posterior with the emulated output

    def at(self, values: list[float], n: int) -> float:
        """The value when n runs had been made."""
        return values[max(np.searchsorted(self.runs, n, side="right") - 1, 0)]


class LoopCase(Case):
    """A case of step 7, solved by the full loop."""

    TREATMENTS = {                      # short name -> colour
        "no gradient (K&O'H)": COLOR_KOH,
        "exact gradient": COLOR_EXACT,
        "impose all": COLOR_FORWARD,
        "redundancies not imposed": COLOR_CENTRAL,
        "redundancies removed": COLOR_GP,
    }

    def treatment(self, name: str, seed: int) -> Treatment:
        return {
            "no gradient (K&O'H)": lambda: KnownGradient(None),
            "exact gradient": lambda: KnownGradient(self.problem.toy.exact,
                                                    EVERY_REAL_CONSTRAINT),
            "impose all": EmulatedGradient,
            "redundancies not imposed": lambda: DiagnosedGradient(seed=seed),
            "redundancies removed": lambda: DiagnosedGradient(new_coordinates=True, seed=seed),
        }[name]()

    def solve(self, name: str, seed: int, initial: int, budget: int) -> LoopResult:
        pb, toy = self.problem, self.problem.toy
        loop = CalibrationLoop(pb, RunArchive(toy.simulator, toy.x, pb.w),
                               self.treatment(name, seed), BoTorchAdvisor(1000 * seed), seed)
        h = loop.run(initial, budget)

        def J(t):
            return pb.J(toy.exact, t, EVERY_REAL_CONSTRAINT)

        top = J(pb.best_t(toy.exact, EVERY_REAL_CONSTRAINT))
        best_output = toy.clean.f(toy.x, pb.theta)
        plan = h.plan
        return LoopResult(
            h.runs, [top - J(t) for t in h.best], h.eta, h.n_redundant, h.J,
            np.array([np.sqrt(pb.w @ (toy.clean.f(toy.x, t) - best_output) ** 2)
                      for t in h.archive.T]),
            self.comparison.misplaced(plan.provider, plan.regularizer),
            self.comparison.misplaced(plan.provider, plan.regularizer, h.emulated_output()))


#: the cases of this process: the reference posterior is computed once in each
_CASES: dict[str, LoopCase] = {}


def solve_case(case: LoopCase, *args) -> LoopResult:
    """One loop, in another process: the loops do not depend on each other."""
    torch.set_num_threads(1)
    return _CASES.setdefault(case.name, case).solve(*args)


class Step9:
    """Step 9: BO from scratch, with five treatments of the gradient."""

    P, INITIAL, BUDGET = 4, 12, 60
    SEEDS = range(30, 40)               # not those used to set up the advisor
    WORKERS = 5
    PRIOR = 0.05                        # lengthscale of the bias: rough
    CHECKPOINTS = (20, 40, 60)

    def __init__(self):
        every = list(LoopCase.TREATMENTS)
        #: each case, and the treatments to try. With nothing to remove the last two are equal.
        self.cases = [
            (LoopCase("Independent", GradientCorrelation.independent(self.P), self.PRIOR),
             [name for name in every if name != "redundancies not imposed"]),
            (LoopCase("Hidden triple", GradientCorrelation.hidden_triple(self.P), self.PRIOR),
             every)]
        self.results: dict[tuple[str, str], list[LoopResult]] = {}

    @staticmethod
    def _style(ax: Axes) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=COLOR_GRID, lw=0.8)
        ax.set_axisbelow(True)

    def _solve_all(self) -> None:
        with ProcessPoolExecutor(self.WORKERS) as pool:
            jobs = {(case.name, name): [pool.submit(solve_case, case, name, seed, self.INITIAL,
                                                    self.BUDGET) for seed in self.SEEDS]
                    for case, names in self.cases for name in names}
            self.results = {key: [job.result() for job in row] for key, row in jobs.items()}

    def _print(self) -> None:
        print(f"\n  p = {self.P}, {self.BUDGET} runs, {self.INITIAL} of them at the start; "
              f"median of {len(self.SEEDS)} loops (in brackets: the worst)")
        runs = "".join(f"{n:>7d}" for n in self.CHECKPOINTS)
        print(f"\n  {'':42s}loss of the best run      expected eta             misplaced, with"
              f"\n  {'after ... runs':39s}{runs}   {runs}     model output    runs only")
        for (case, name), results in self.results.items():
            def median(values, form):
                return "".join(f"{np.median([r.at(getattr(r, values), n) for r in results]):{form}}"
                               for n in self.CHECKPOINTS)
            scores = "".join(f"{np.median(v):7.1%} ({max(v):4.0%})" for v in (
                [r.misplaced for r in results], [r.misplaced_from_runs for r in results]))
            print(f"  {case:14s}{name:25s}{median('loss', '7.1f')}   {median('eta', '7.2f')}  "
                  f"{scores}")
        everything = [r for row in self.results.values() for r in row]
        near = [int(np.sum(r.distance < self.NEAR)) for r in everything]
        print(f"\n  Runs whose output is within {self.NEAR} of the best model's: median "
              f"{np.median(near):.0f}, at most {max(near)}, of {self.BUDGET}")
        found = [r.n_redundant[-1] for (_, name), row in self.results.items()
                 for r in row if name.startswith("redund")]
        print(f"  Redundant directions found at the end, loop by loop: {found}")
        kept, removed = (self.results["Hidden triple", name] for name in
                         ("redundancies not imposed", "redundancies removed"))
        for what, score in (("best run", lambda r: r.loss[-1]),
                            ("posterior, from the runs", lambda r: r.misplaced_from_runs)):
            wins = sum(score(b) < score(a) for a, b in zip(kept, removed))
            print(f"  Hidden triple, removing the direction gives a better {what} in "
                  f"{wins} of {len(kept)} loops")

    #: "close to the best model": 1.5 times the measurement noise
    NEAR = 0.15

    # ---- figures ----------------------------------------------------------------
    def one_loop(self) -> Figure:
        """Where the runs go, and how J at the first runs is revised."""
        r = self.results["Hidden triple", "redundancies removed"][0]
        number = np.arange(1, len(r.distance) + 1)
        # r.runs[k] runs had been made when BoTorch was asked: its run is the next one
        chosen = np.zeros(len(number), dtype=bool)
        chosen[r.runs[:-1]] = True
        start = number <= self.INITIAL
        fig, (where, change) = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
        for mask, color, marker, label in (
                (start, COLOR_MUTED, "s", "spread over the box"),
                (chosen, COLOR_GP, "o", "chosen by BoTorch"),
                (~start & ~chosen, COLOR_CENTRAL, "^", "probes of the diagnosis")):
            where.plot(number[mask], r.distance[mask], ls="", marker=marker, ms=8, mec="white",
                       color=color, label=label)
        where.axhline(self.NEAR, color=COLOR_TEXT, lw=1.2, ls=":")
        where.annotate("close: 1.5 x measurement noise", (self.BUDGET, self.NEAR),
                       xytext=(0, -5), textcoords="offset points", ha="right", va="top",
                       fontsize=9, color=COLOR_TEXT)
        where.set_yscale("log")
        where.set_xlabel("model run")
        where.set_ylabel("distance of its output from the best model's")
        where.set_title("Where the runs go", fontsize=11, color=COLOR_TEXT)
        where.legend(fontsize=9, frameon=False, loc="lower left", bbox_to_anchor=(0, 0.02))

        first = np.array([J[:self.INITIAL] for J in r.J])
        for column in np.argsort(first[-1])[-5:]:       # the five best of the first runs
            change.plot(r.runs, first[:, column] - first[-1, column], color=COLOR_FORWARD,
                        lw=1.8, alpha=0.75)
        change.axhline(0, color=COLOR_TEXT, lw=1.2, ls=":")
        change.set_xlabel("model runs made so far")
        change.set_ylabel("J now  -  J at the end")
        change.set_title("The same five runs, their J computed again after every new run",
                         fontsize=11, color=COLOR_TEXT)
        for ax in (where, change):
            self._style(ax)
        fig.suptitle("Step 9a - One loop, hidden triple, redundancies removed", fontsize=12,
                     color=COLOR_TEXT)
        return fig

    def progress(self) -> Figure:
        """The best run and eta, as the runs come in."""
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 8), sharex=True, sharey="row",
                                 constrained_layout=True)
        grid = np.arange(self.INITIAL, self.BUDGET + 1)
        for (case, names), (top, bottom) in zip(self.cases, axes.T):
            for name in names:
                results, color = self.results[case.name, name], LoopCase.TREATMENTS[name]
                for ax, values in ((top, "loss"), (bottom, "eta")):
                    if values == "eta" and name in ("no gradient (K&O'H)", "exact gradient"):
                        continue
                    ax.plot(grid, [np.median([r.at(getattr(r, values), n) for r in results])
                                   for n in grid], color=color, lw=2, label=name)
            matter = self.P - (case.name == "Hidden triple")
            top.axhline(matter / 2, color=COLOR_TEXT, lw=1.2, ls=":",
                        label="a typical draw from the posterior")
            bottom.axhline(1, color=COLOR_TEXT, lw=1.2, ls=":")
            bottom.annotate("error as large as the constraint", (self.BUDGET, 1),
                            xytext=(0, -4), textcoords="offset points", ha="right", va="top",
                            fontsize=9, color=COLOR_TEXT)
            top.set_title(case.name, fontsize=11, color=COLOR_TEXT)
            bottom.set_xlabel("model runs made so far")
            for ax in (top, bottom):
                ax.set_yscale("log")
                self._style(ax)
        axes[0, 0].set_ylabel("loss of the best run (units of J)")
        axes[1, 0].set_ylabel("η expected by the GP")
        fig.legend(*axes[0, 1].get_legend_handles_labels(), loc="outside lower center", ncol=3,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 9b - Top: all find a good run, more or less. Bottom: η tells whose "
                     f"J to trust\n(p = {self.P}, median of {len(self.SEEDS)} loops; "
                     "left: nothing to remove, so green lies exactly on blue)",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    def final_posterior(self) -> Figure:
        """Misplaced probability of every loop."""
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True, constrained_layout=True)
        for (case, names), ax in zip(self.cases, axes):
            for row, name in enumerate(names):
                color = LoopCase.TREATMENTS[name]
                for shift, values, face in ((-0.16, "misplaced", color),
                                            (0.16, "misplaced_from_runs", "white")):
                    v = [getattr(r, values) for r in self.results[case.name, name]]
                    ax.plot(v, np.full(len(v), row + shift), ls="", marker="o", ms=8, mfc=face,
                            mec=color, mew=1.6, alpha=0.85)
                    ax.plot([np.median(v)] * 2, [row + shift - 0.13, row + shift + 0.13],
                            color=COLOR_TEXT, lw=2)
            ax.set_yticks(range(len(names)), names)
            ax.invert_yaxis()
            ax.set_xlim(-0.03, 1.03)
            ax.set_xlabel("misplaced probability")
            ax.set_title(case.name, fontsize=11, color=COLOR_TEXT)
            self._style(ax)
        fig.legend(handles=[
            plt.Line2D([], [], ls="", marker="o", ms=8, color=COLOR_MUTED,
                       label="output from the model itself (not available in practice)"),
            plt.Line2D([], [], ls="", marker="o", ms=8, mfc="white", mec=COLOR_MUTED, mew=1.6,
                       label="everything from the runs"),
            plt.Line2D([], [], color=COLOR_TEXT, lw=2, label="median")],
            loc="outside lower center", ncol=3, fontsize=9, frameon=False)
        fig.suptitle(f"Step 9c - The posterior after {self.BUDGET} runs, one point per loop",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    # ---- run ----------------------------------------------------------------------
    def run(self) -> None:
        """Print the numbers and save the figures of step 9."""
        print("\n" + "=" * 78 + "\nSTEP 9 - The full calibration loop\n" + "=" * 78)
        self._solve_all()
        self._print()
        for figure, name in ((self.one_loop, "step9a_one_loop"),
                             (self.progress, "step9b_progress"),
                             (self.final_posterior, "step9c_posterior")):
            figure().savefig(FIGURE_DIR / f"{name}.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step9().run()
    plt.show()


if __name__ == "__main__":
    main()
