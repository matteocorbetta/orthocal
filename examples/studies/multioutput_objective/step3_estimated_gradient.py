"""
Step 3 - Two parameters, two outputs, and an estimated gradient
===============================================================

So far there was one parameter, and the gradient was exact. Now there are two parameters,
and the gradient comes from GP emulators fitted to a few model runs, one GP per output.
One run gives both outputs.

With several parameters there may be a direction of t along which nothing changes: moving t1
up and t2 down, for example. Such a direction is REDUNDANT, and imposing a condition along
it does harm (gradient_study/, steps 6 and 7). With several outputs the question becomes:
redundant for WHOM? Three pairs of outputs (phase_toy.py):

    both see everything     each output reacts to t1 and t2 separately
    complementary           the temperature sees only t1 + t2, the pressure drop only t1 - t2
    same blind spot         both see only t1 + t2

The tools for one output work as they are, see stacked_gradient.py. The size and lengthscale
of the bias and the noise are known here, to look at one difficulty at a time.

Figures:
    step3a  what each output can see
    step3b  the warning light eta, for each output and for the sum
    step3c  the posterior for one data set
    step3d  the damage done by the gradient error, against the number of runs

What to look for
----------------
* 3a, centre: alone, each output accepts a whole strip of parameters. Together they leave
  only the place where the strips cross. A second output can do what no number of extra
  measurements of the first one can.
* 3b, centre: judged alone, each output has a condition that is mostly error (eta > 1), and
  more runs do not cure it: along its blind direction the true size of the condition is zero.
  The summed condition is fine from the start (0.13 with 8 runs), because for every direction
  there is one output that sees it.
  So: compute eta, and look for redundant directions, on the SUM. Never output by output.
  That would throw away good conditions.
* 3b, 3c, 3d, right: if nobody sees a direction, more outputs do not help, and more runs do
  not help either. Imposing both conditions puts more than half of the probability in the
  wrong place, with 12 runs as with 40. In 3c the posterior should be a long strip, and
  becomes a few islands (orange). They look like good, precise answers, and are pure error.
* 3d, right: dropping the redundant direction repairs it (5% with 12 runs, 2% with 20).
  The diagnosis finds it in all sets of runs from 12 runs on, and in 7 of 8 with 8 runs.
* 3d, left and centre: with 12 runs or more the estimated gradient is as good as the exact
  one (1% misplaced or less). With 8 runs it can still go wrong: up to 72%.

How it is scored
----------------
Misplaced probability: the share of the posterior that is in a different place than with
the exact gradient (0%: identical, 100%: no overlap). In the last scene the reference
leaves out the direction that nobody sees.

CAVEATS. An output is either completely blind along a direction, or sees it well; nothing in
between. Half of the runs are near theta, as if a BO had already found the region. Probing
an undecided direction costs up to 6 more runs, not counted here. The output at each t is
the model's own, only its gradient is estimated.
Unknown hyperparameters: a separate check with the averaging of step 2 (12 data sets for
each number, last two scenes) gave the same picture. Same blind spot: 40% to 45% misplaced
if both are imposed, 2% to 5% if the redundant direction is dropped.

Takes about 40 seconds. Run with (one line):
    uv run --group examples python
        examples/studies/multioutput_objective/step3_estimated_gradient.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

from multi_output_core import SummedConstraint
from phase_toy import SCENES, PhaseToy, Scene
from stacked_gradient import PerOutputEmulator, constraints_at
from step1_two_outputs import COLOR_GRID, COLOR_TEXT, FIGURE_DIR, OUTPUT_COLORS

from collinearity import CollinearityDiagnostic, DirectionProbe  # isort: skip
from constraint_regularizer import DropRedundant  # isort: skip

COLOR_SUM = "#00b894"
#: colour and marker of each way to use the estimated gradient
WAYS = {"impose both conditions": ("#f47230", "s"),
        "drop redundant directions": (COLOR_SUM, "o")}


def square(low: np.ndarray, high: np.ndarray, n: int) -> np.ndarray:
    """An n x n grid of t, shape (n^2, 2); t1 changes fastest."""
    a, b = np.meshgrid(*np.linspace(low, high, n).T)
    return np.column_stack([a.ravel(), b.ravel()])


def posterior(toy: PhaseToy, rule: SummedConstraint, gp: PerOutputEmulator | None,
              Y: np.ndarray, T: np.ndarray) -> np.ndarray:
    """pi(t | Y) on the rows of T, one row per data set. gp = None: the exact gradient."""
    likelihood = toy.likelihood(rule, toy.noise, None if gp is None else gp.curves)
    J = np.array([likelihood(Y, t) for t in T]).T
    p = np.exp(J - J.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def diagnose(toy: PhaseToy, gp: PerOutputEmulator, seed: int) -> tuple[SummedConstraint, str, int]:
    """The rule to use, the verdict on the weakest direction, and how many were dropped."""
    rng = np.random.default_rng([seed, 3])
    near = np.clip(toy.theta + 0.1 * toy.box.width * rng.standard_normal((40, 2)),
                   toy.box.low, toy.box.high)
    rows, w = toy.clean.rows, toy.clean.w
    report = CollinearityDiagnostic(gp, rows, w, toy.box).examine(near)
    n = DirectionProbe(toy.simulator, rows, w).count_redundant(report, near[:3], 0.01)
    rule = SummedConstraint(DropRedundant(report, n, toy.box).kept) if n else SummedConstraint()
    return rule, report.weakest.verdict.value, n


@dataclass
class DesignResult:
    """One set of model runs, scored on many data sets."""

    expected_eta: np.ndarray        # output 1, output 2, both
    true_eta: np.ndarray
    verdict: str
    dropped: int
    misplaced: dict[str, np.ndarray]


def evaluate(scene: Scene, n_runs: int, design: int, seeds: range) -> DesignResult:
    toy = scene.toy()
    Y = toy.measure_noisily(toy.truths(seeds), toy.noise, seeds)
    gp = toy.emulator(n_runs, design)
    prior, G = toy.prior(SummedConstraint()), gp.gradient(toy.clean.rows, toy.theta)
    parts, exact = ([0], [1], [0, 1]), toy.long_gradient(toy.theta)
    expected = [constraints_at(G, prior, o, provider=gp, t=toy.theta).eta for o in parts]
    true = [constraints_at(G, prior, o, true_gradient=exact).eta for o in parts]
    rule, verdict, dropped = diagnose(toy, gp, design)
    T = square(toy.box.low, toy.box.high, 81)
    reference = posterior(toy, toy.rule, None, Y, T)
    every = posterior(toy, SummedConstraint(), gp, Y, T)
    kept = posterior(toy, rule, gp, Y, T) if dropped else every
    misplaced = {way: 0.5 * np.abs(p - reference).sum(axis=1)
                 for way, p in zip(WAYS, (every, kept))}
    return DesignResult(np.array(expected), np.array(true), verdict, dropped, misplaced)


class Step3:
    """Step 3: what two outputs know together, when the gradient is only estimated."""

    RUNS = (8, 12, 20, 40)
    DESIGNS, SEEDS = range(8), range(20)
    EXAMPLE, EXAMPLE_RUNS = 0, 12       # data set and design number; model runs, for figure 3c
    WORKERS = 5

    def __init__(self):
        self.results: dict[tuple[str, int], list[DesignResult]] = {}

    @staticmethod
    def _style(ax: Axes) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=COLOR_GRID, lw=0.8)
        ax.set_axisbelow(True)

    def _runs_axis(self, ax: Axes) -> None:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(self.RUNS))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.set_xlabel("model runs")

    # ---- numbers ------------------------------------------------------------------
    def _compute(self) -> None:
        with ProcessPoolExecutor(self.WORKERS) as pool:
            jobs = {(s.name, n): [pool.submit(evaluate, s, n, d, self.SEEDS) for d in self.DESIGNS]
                    for s in SCENES for n in self.RUNS}
            self.results = {key: [job.result() for job in row] for key, row in jobs.items()}

    def _misplaced(self, scene: str, runs: int, way: str) -> np.ndarray:
        return np.concatenate([r.misplaced[way] for r in self.results[scene, runs]])

    def _print(self) -> None:
        print(f"\n  {len(self.DESIGNS)} sets of model runs x {len(self.SEEDS)} data sets. "
              "Misplaced probability: median (worst)")
        print(f"\n  {'':21s}{'runs':>5s}{'eta expected: T, p, both':>27s}{'true, both':>12s}"
              f"{'dropped':>9s}{'impose both':>16s}{'drop redundant':>17s}")
        for (scene, runs), row in self.results.items():
            expected = np.median([r.expected_eta for r in row], axis=0)
            true = np.median([r.true_eta[2] for r in row])
            scores = "".join(f"{f'{np.median(v):.0%} ({v.max():.0%})':>17s}" for v in
                             (self._misplaced(scene, runs, way) for way in WAYS))
            print(f"  {scene:21s}{runs:5d}" + "".join(f"{v:9.2f}" for v in expected)
                  + f"{true if true < 100 else np.inf:12.2f}"
                  + f"{sum(r.dropped for r in row):6d}/{len(row)}{scores}")
        verdicts = {(s.name, n): sorted({r.verdict for r in self.results[s.name, n]})
                    for s in SCENES for n in self.RUNS}
        print("\n  Verdict on the weakest direction, before any probe:")
        for scene in SCENES:
            print(f"  {scene.name:21s}" + ";  ".join(
                f"{n} runs: {' or '.join(verdicts[scene.name, n])}" for n in self.RUNS))

    # ---- figures ------------------------------------------------------------------
    @staticmethod
    def _region(ax: Axes, T: np.ndarray, p: np.ndarray, color: str, fill: bool = False,
                **style) -> None:
        """The smallest region that holds 90% of the probability."""
        order = np.sort(p)[::-1]
        level = order[np.searchsorted(np.cumsum(order), 0.9)]
        n = round(np.sqrt(len(T)))
        grid = [T[:, k].reshape(n, n) for k in (0, 1)]
        ax.contour(*grid, p.reshape(n, n), levels=[level], colors=[color], **style)
        if fill:
            ax.contourf(*grid, p.reshape(n, n), levels=[level, np.inf], colors=[color], alpha=0.6)

    def losses(self) -> Figure:
        """Where each output is almost as good as at its best."""
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2), constrained_layout=True)
        for ax, scene in zip(axes, SCENES):
            toy = scene.toy()
            loss = toy.loss(toy.truths(range(self.EXAMPLE, self.EXAMPLE + 1))[0])
            T = square(toy.box.low, toy.box.high, 121)
            L = np.array([loss.per_output(t) for t in T])
            grid = [T[:, k].reshape(121, 121) for k in (0, 1)]
            for values, color in zip((*L.T, L.sum(axis=1)), (*OUTPUT_COLORS, COLOR_SUM)):
                Z = values.reshape(121, 121)
                ax.contourf(*grid, Z, levels=[Z.min() - 1, Z.min() + 0.1], colors=[color],
                            alpha=0.25)
                ax.contour(*grid, Z, levels=[Z.min() + 0.1], colors=[color], linewidths=2)
            ax.plot(*toy.theta, "*", ms=15, color=COLOR_TEXT, mec="white")
            if scene.active.shape[1] == 1:
                ax.set_title(f"{scene.name}: θ is a whole line", fontsize=11, color=COLOR_TEXT)
            else:
                ax.set_title(scene.name, fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("t₁")
            ax.set_aspect("equal")
            self._style(ax)
        axes[0].set_ylabel("t₂")
        handles = [Line2D([], [], color=c, lw=2, label=label) for c, label in zip(
            (*OUTPUT_COLORS, COLOR_SUM), ("temperature alone", "pressure drop alone", "their sum"))]
        handles.append(Line2D([], [], color=COLOR_TEXT, marker="*", ms=12, ls="", label="θ"))
        fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=9, frameon=False)
        fig.suptitle("Step 3a - What each output can see: values of t almost as good as the best "
                     "(loss within 0.1)", fontsize=12, color=COLOR_TEXT)
        return fig

    def warning_light(self) -> Figure:
        """eta against the number of runs: each output alone, and the sum."""
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), sharey=True, constrained_layout=True)
        labels = ("temperature alone", "pressure drop alone", "summed condition")
        for ax, scene in zip(axes, SCENES):
            eta = np.array([np.median([r.expected_eta for r in self.results[scene.name, n]], axis=0)
                            for n in self.RUNS])
            for column, color, label in zip(eta.T, (*OUTPUT_COLORS, COLOR_SUM), labels):
                ax.plot(self.RUNS, column, "o-", color=color, lw=2, ms=8, mec="white", label=label)
            ax.axhline(1, color=COLOR_TEXT, lw=1.2, ls=":", label="η = 1: mostly error above")
            ax.set_yscale("log")
            ax.set_title(scene.name, fontsize=11, color=COLOR_TEXT)
            self._runs_axis(ax)
            self._style(ax)
        axes[0].set_ylabel("η expected by the emulator")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 3b - Can we trust the conditions? One output that sees a direction is "
                     f"enough (median of {len(self.DESIGNS)} sets of runs)", fontsize=12,
                     color=COLOR_TEXT)
        return fig

    def posterior_example(self) -> Figure:
        """90% regions for one data set."""
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2), constrained_layout=True)
        seeds = range(self.EXAMPLE, self.EXAMPLE + 1)
        for ax, scene in zip(axes, SCENES):
            toy = scene.toy()
            Y = toy.measure_noisily(toy.truths(seeds), toy.noise, seeds)
            gp = toy.emulator(self.EXAMPLE_RUNS, self.EXAMPLE)
            if scene.active.shape[1] == 1:
                T = square(toy.box.low, toy.box.high, 141)
            else:
                T = square(toy.theta - 0.1, toy.theta + 0.1, 61)
            rule = diagnose(toy, gp, self.EXAMPLE)[0]
            blind = scene.active.shape[1] == 1
            self._region(ax, T, posterior(toy, toy.rule, None, Y, T)[0], COLOR_TEXT, linewidths=2.4)
            for r, (color, _), ls in zip((SummedConstraint(), rule), WAYS.values(), ("-", "--")):
                self._region(ax, T, posterior(toy, r, gp, Y, T)[0], color, linewidths=2,
                             linestyles=ls, fill=blind and ls == "-")
            ax.plot(*toy.theta, "*", ms=14, color=COLOR_TEXT, mec="white")
            ax.set_title(scene.name + ("" if blind else ": the three lines coincide"),
                         fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("t₁")
            ax.set_aspect("equal")
            self._style(ax)
        axes[0].set_ylabel("t₂")
        handles = [Line2D([], [], color=COLOR_TEXT, lw=2.4, label="exact gradient")]
        handles += [Line2D([], [], color=c, lw=2, ls=ls, label=f"estimated, {way}")
                    for (way, (c, _)), ls in zip(WAYS.items(), ("-", "--"))]
        handles.append(Line2D([], [], color=COLOR_TEXT, marker="*", ms=12, ls="", label="θ"))
        fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=9, frameon=False)
        fig.suptitle(f"Step 3c - 90% regions for one data set, {self.EXAMPLE_RUNS} model runs "
                     "(the right panel shows the whole box)", fontsize=12, color=COLOR_TEXT)
        return fig

    def damage(self) -> Figure:
        """Misplaced probability against the number of runs."""
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), sharey=True, constrained_layout=True)
        for ax, scene in zip(axes, SCENES):
            for i, (way, (color, marker)) in enumerate(WAYS.items()):
                values = [self._misplaced(scene.name, n, way) for n in self.RUNS]
                low, middle, high = np.array([np.quantile(v, [0.1, 0.5, 0.9]) for v in values]).T
                x = np.array(self.RUNS) * (0.97, 1.03)[i]
                ax.errorbar(x, middle, yerr=[middle - low, high - middle], fmt=marker + "-", ms=8,
                            lw=2, color=color, mec="white", label=way)
            ax.set_title(scene.name, fontsize=11, color=COLOR_TEXT)
            ax.set_ylim(-0.03, 1.03)
            self._runs_axis(ax)
            self._style(ax)
        axes[0].set_ylabel("misplaced probability")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 3d - What the gradient error costs (median, and 10% to 90%; "
                     f"{len(self.DESIGNS)} sets of runs × {len(self.SEEDS)} data sets)",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    # ---- run ------------------------------------------------------------------------
    def run(self) -> None:
        """Print the numbers and save the figures of step 3."""
        print("\n" + "=" * 78 + "\nSTEP 3 - Two parameters, two outputs, estimated gradient\n"
              + "=" * 78)
        self._compute()
        self._print()
        for figure, name in ((self.losses, "step3a_what_each_sees"),
                             (self.warning_light, "step3b_warning_light"),
                             (self.posterior_example, "step3c_posterior"),
                             (self.damage, "step3d_damage")):
            figure().savefig(FIGURE_DIR / f"{name}.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step3().run()
    plt.show()


if __name__ == "__main__":
    main()
