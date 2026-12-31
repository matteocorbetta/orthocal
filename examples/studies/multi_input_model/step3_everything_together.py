"""
Step 3 - Everything together
============================

All the pieces of the studies so far, at once, on a heat exchanger with 4 inputs, 4 parameters
and 2 outputs, measured at 40 operating points (heat_exchanger_toy.py):

    one theta for all outputs       the pulls of the outputs must cancel (summed condition)
    our own set of x                the average runs over the measured points only
    estimated gradient              one GP emulator per output, from 20 model runs
    faint directions                found on the sum of the outputs, and not imposed
    unknown hyperparameters         bias size, noise and 4 lengthscales for EACH output:
                                    12 unknown numbers, averaged out
    bias at unseen x                predicted afterwards, without influence on theta

Two versions of the plant: in one all four parameters matter; in the other only the sum
t1 + t2 matters, so that t1 - t2 cannot be known. The method is not told which one it has.

Three ways, as in multioutput_objective/step4_partly_blind.py:

    exact gradient            a toy's privilege: the reference
    impose all                the estimated gradient, every condition
    drop faint directions     the estimated gradient, with our default rule

Figures:
    step3a  how often the 90% interval holds theta
    step3b  misplaced probability, for each plant
    step3c  the bias at unseen operating points
    step3d  which inputs the bias depends on

What to look for
----------------
* 3b, left: if all parameters matter, 20 model runs are enough. The estimated gradient puts
  about 1% of the probability in a different place than the exact one.
* 3b, right: with a parameter too many, "impose all" puts about 70% in the wrong place. Our
  rule finds the redundant direction in all 80 plants, and stays at about 3%.
* 3a: with our rule the 90% interval holds theta in about 9 plants out of 10, for every
  parameter. For t1 - t2 it always does, because it covers most of the box: "unknown", which
  is the right answer.
* 3c: with 40 points in 4 dimensions most unseen points are far from the measured ones. The
  prediction still removes about half of the bias, and the intervals are honest. Large biases
  are predicted too small: far from the data a GP goes back to zero.
* 3d: the data find the input that matters most, the flow rate. Long lengthscales are only
  known to be "long". Read it as a hint of where the model misses some physics.

How it is scored
----------------
As in the other studies: misplaced probability is the share of the posterior that is in a
different place than with the exact gradient.

CAVEATS. 80 plants: a percentage of plants is known to within about 3 or 4 points. The bias
follows our assumptions (Gaussian, independent between outputs before the condition). Half of
the model runs are near theta, as if a BO had already found the region. In the posterior the
output at each t is the model's own; only its gradient is estimated.
Checked separately: 40 model runs give the same picture. A finer grid of hyperparameters (256
vectors, 14 bias sizes, 24 noises) moves about 3% of the probability, 9% in the worst of 21
plants. With 10 noise values instead of 16 it was 6%.

Takes about 2.5 minutes. Run with (one line):
    uv run --group examples python
        examples/studies/multi_input_model/step3_everything_together.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from full_calibration import FullCalibration
from heat_exchanger_toy import HeatExchangerToy
from input_hyperparameters import InputRange, InputsOnGrid, LengthscaleList
from step1_which_average import COLOR_GRID, COLOR_TEXT, FIGURE_DIR

from multi_output_core import SummedConstraint  # isort: skip
from step1_two_outputs import OUTPUT_COLORS  # isort: skip
from step4_partly_blind import ParameterSamples, diagnose  # isort: skip

EXACT, IMPOSE, DROP = "exact gradient", "impose all", "drop faint directions"
#: colour and marker
WAYS = {EXACT: ("#8a8a86", "D"), IMPOSE: ("#f47230", "s"), DROP: ("#00b894", "o")}
SCENES = {False: "all four parameters matter", True: "only t₁ + t₂ matters, not each"}
INPUTS = ("flow rate", "wall temperature", "inlet temperature", "viscosity")
#: what we ask about t: names, and directions as rows
QUESTIONS = {False: (("t₁", "t₂", "t₃", "t₄"), np.eye(4)),
             True: (("t₁ + t₂", "t₁ − t₂", "t₃", "t₄"),
                    np.array([[1, 1, 0, 0], [1, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]))}


def search_range(vectors: int = 64) -> InputRange:
    """What we allow for each output: 10 bias sizes, 16 noises, and a list of vectors with one
    lengthscale per input."""
    return InputRange(LengthscaleList.per_input(4, vectors), np.geomspace(0.03, 3, 10),
                      np.geomspace(0.01, 1, 16))


@dataclass
class Score:
    """One posterior, for one plant."""

    misplaced: float            # against the exact gradient
    held: np.ndarray            # does the 90% interval hold theta? one for each question
    width: np.ndarray           # of these intervals
    predicted: np.ndarray       # the bias at the unseen x, (u, q)
    unsure: np.ndarray          # its sd, (u, q)


@dataclass
class PlantResult:
    """One plant, with each number of model runs."""

    truth: np.ndarray                               # the bias at the unseen x, (u, q)
    scores: dict[tuple[str, int], Score]            # (way, runs)
    dropped: dict[int, int]                         # runs -> number of directions
    lengthscales: np.ndarray                        # draws, (draws, q, d), most runs, DROP


def evaluate(redundant: bool, seed: int, all_runs: tuple[int, ...]) -> PlantResult:
    toy, one = HeatExchangerToy(redundant), range(seed, seed + 1)
    Y = toy.measure_noisily(toy.truths(one), toy.noise, one)
    samples, grid = ParameterSamples(toy, Y, 300, seed), search_range()
    outputs = [InputsOnGrid(toy.X, toy.measure, grid)] * toy.model.q
    questions = QUESTIONS[redundant][1]

    def calibrate(gradient, rule: SummedConstraint) -> FullCalibration:
        return FullCalibration(toy, [grid] * toy.model.q, Y, gradient, rule, samples.T,
                               samples.log_q, outputs)

    def score(c: FullCalibration) -> Score:
        ends = np.array([c.interval(v) for v in questions])
        theta, bias = questions @ toy.theta, c.predict_bias(toy.unseen)
        return Score(0.5 * np.abs(c.weights - exact.weights).sum(),
                     (ends[:, 0] < theta) & (theta < ends[:, 1]), ends[:, 1] - ends[:, 0],
                     bias.mean, bias.sd)

    exact = calibrate(toy.scaled_gradient, toy.rule)
    scores, dropped = {(EXACT, n): score(exact) for n in all_runs[:1]}, {}
    for n in all_runs:
        scores[EXACT, n] = scores[EXACT, all_runs[0]]
        gp = toy.emulator(n, seed)
        rule, dropped[n] = diagnose(toy, gp, seed)
        last = calibrate(gp.curves, SummedConstraint())
        scores[IMPOSE, n] = scores[DROP, n] = score(last)
        if dropped[n]:
            last = calibrate(gp.curves, rule)
            scores[DROP, n] = score(last)
    draws = np.array([[h.lengthscales for h in psi] for _, psi in last.draw()])
    return PlantResult(toy.bias_everywhere(one)[1][0], scores, dropped, draws)


class Step3:
    """Step 3: several inputs, parameters and outputs, with an estimated gradient."""

    RUNS = (20,)                        # model runs; more than one value is possible
    SEEDS = range(80)                   # each plant has its own data and its own model runs
    WORKERS = 7

    def __init__(self):
        self.results: dict[bool, list[PlantResult]] = {}

    @staticmethod
    def _style(ax: Axes) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=COLOR_GRID, lw=0.8)
        ax.set_axisbelow(True)

    # ---- numbers ------------------------------------------------------------------
    def _compute(self) -> None:
        with ProcessPoolExecutor(self.WORKERS) as pool:
            jobs = {r: [pool.submit(evaluate, r, s, self.RUNS) for s in self.SEEDS]
                    for r in SCENES}
            self.results = {r: [j.result() for j in row] for r, row in jobs.items()}

    def _all(self, redundant: bool, way: str, runs: int, what: str) -> np.ndarray:
        return np.array([getattr(r.scores[way, runs], what) for r in self.results[redundant]])

    def _bias_error(self, redundant: bool, way: str, runs: int) -> np.ndarray:
        """rms error at the unseen x, relative to the size of the bias there, per output."""
        truth = np.array([r.truth for r in self.results[redundant]])
        error = self._all(redundant, way, runs, "predicted") - truth
        return np.sqrt(np.mean(error**2, axis=(0, 1)) / np.mean(truth**2, axis=(0, 1)))

    def _bias_held(self, redundant: bool, way: str, runs: int) -> np.ndarray:
        truth = np.array([r.truth for r in self.results[redundant]])
        error = np.abs(self._all(redundant, way, runs, "predicted") - truth)
        return np.mean(error < 1.645 * self._all(redundant, way, runs, "unsure"), axis=(0, 1))

    def _print(self) -> None:
        print(f"\n  {len(self.SEEDS)} plants, 40 measured points, 4 inputs, 2 outputs. 'held': how "
              "often the 90% interval holds the truth")
        for redundant, title in SCENES.items():
            names = QUESTIONS[redundant][0]
            print(f"\n  {title.upper()}\n  {'runs':>4s}  {'':22s}{'misplaced (90%)':>16s}"
                  f"{'dropped':>9s}   held: " + "".join(f"{n:>8s}" for n in names)
                  + "   bias at unseen x, T and P: held, error")
            for n in self.RUNS:
                drops = [r.dropped[n] for r in self.results[redundant]]
                for way in WAYS:
                    m = self._all(redundant, way, n, "misplaced")
                    held = np.mean(self._all(redundant, way, n, "held"), axis=0)
                    b, e = (f(redundant, way, n) for f in (self._bias_held, self._bias_error))
                    counts = f"{np.count_nonzero(drops)}/{len(drops)}" if way == DROP else ""
                    print(f"  {n:4d}  {way:22s}"
                          f"{f'{np.median(m):.0%} ({np.quantile(m, 0.9):.0%})':>16s}{counts:>9s}"
                          f"{'':9s}" + "".join(f"{v:8.2f}" for v in held)
                          + f"{b[0]:12.2f} {b[1]:.2f}  {e[0]:6.0%} {e[1]:4.0%}")
        widths = {r: np.median(self._all(r, DROP, self.RUNS[-1], "width"), axis=0) for r in SCENES}
        print("\n  Median width of the 90% interval, if we drop (every t goes from -1 to 1): "
              + "; ".join(", ".join(f"{q} {v:.2f}" for q, v in zip(QUESTIONS[r][0], w))
                          for r, w in widths.items()))

    # ---- figures ------------------------------------------------------------------
    def theta(self) -> Figure:
        """How often theta is held, for every parameter."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True, constrained_layout=True)
        for ax, (redundant, title) in zip(axes, SCENES.items()):
            for k, (way, (color, marker)) in enumerate(WAYS.items()):
                held = np.mean(self._all(redundant, way, self.RUNS[0], "held"), axis=0)
                ax.plot(held, np.arange(4) + 0.18 * (k - 1), marker, ms=9, color=color,
                        mec="white", label=way)
            ax.axvline(0.9, color=COLOR_TEXT, lw=1.2, ls=":")
            ax.set_yticks(range(4), QUESTIONS[redundant][0])
            ax.invert_yaxis()
            ax.set_xlim(0.6, 1.02)
            ax.set_xlabel("how often the 90% interval holds θ")
            ax.set_title(title, fontsize=11, color=COLOR_TEXT)
            self._style(ax)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
                   fontsize=9, frameon=False)
        fig.suptitle(f"Step 3a - Is θ where we say it is? ({len(self.SEEDS)} plants, "
                     f"{self.RUNS[0]} model runs)", fontsize=12, color=COLOR_TEXT)
        return fig

    def damage(self) -> Figure:
        """Misplaced probability, one dot for each plant."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True, constrained_layout=True)
        jitter = np.random.default_rng(0).uniform(-0.25, 0.25, len(self.SEEDS))
        for ax, (redundant, title) in zip(axes, SCENES.items()):
            for row, way in enumerate((IMPOSE, DROP)):
                m = self._all(redundant, way, self.RUNS[0], "misplaced")
                ax.plot(m, row + jitter, "o", ms=6, color=WAYS[way][0], alpha=0.6, mec="none")
                ax.plot([np.median(m)] * 2, [row - 0.38, row + 0.38], color=COLOR_TEXT, lw=2,
                        label="median" if row else None)
            ax.set_yticks([0, 1], [IMPOSE, DROP])
            ax.set_ylim(1.5, -0.5)
            ax.set_xlim(-0.02, 1.02)
            ax.set_xlabel("misplaced probability")
            ax.set_title(title, fontsize=11, color=COLOR_TEXT)
            self._style(ax)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", fontsize=9,
                   frameon=False)
        fig.suptitle("Step 3b - What the estimated gradient costs (one dot per plant)",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    def bias(self) -> Figure:
        """Predicted against true bias, at the unseen x."""
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), constrained_layout=True)
        toy, n = HeatExchangerToy(), self.RUNS[0]
        some = self.results[False][:10]
        error, held = self._bias_error(False, DROP, n), self._bias_held(False, DROP, n)
        for j, ax in enumerate(axes):
            scale = toy.scales.s[j]
            true = scale * np.array([r.truth[:, j] for r in some]).ravel()
            score = [r.scores[DROP, n] for r in some]
            predicted = scale * np.array([v.predicted[:, j] for v in score]).ravel()
            unsure = 1.645 * scale * np.array([v.unsure[:, j] for v in score]).ravel()
            ax.errorbar(true, predicted, yerr=unsure, fmt="none", ecolor=OUTPUT_COLORS[j],
                        alpha=0.15, lw=1)
            ax.plot(true, predicted, "o", ms=4, color=OUTPUT_COLORS[j], mec="none", alpha=0.8)
            ends = np.array([-1, 1]) * 1.05 * np.abs(true).max()
            ax.plot(ends, ends, color=COLOR_TEXT, lw=1.2, ls=":")
            unit = toy.model.units[j]
            ax.set(xlim=ends, ylim=ends, xlabel=f"true bias [{unit}]",
                   ylabel=f"predicted bias [{unit}]")
            ax.set_title(f"{toy.model.names[j]}: error {error[j]:.0%} of the bias,\n"
                         f"90% interval holds the truth {held[j]:.0%} of the time", fontsize=11,
                         color=COLOR_TEXT)
            self._style(ax)
        fig.suptitle("Step 3c - The bias at unseen operating points (10 plants, bars: 90% "
                     "intervals, dotted: perfect)", fontsize=12, color=COLOR_TEXT)
        return fig

    def lengthscales(self) -> Figure:
        """Which inputs drive the bias?"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True, sharex=True,
                                 constrained_layout=True)
        toy = HeatExchangerToy()
        for j, ax in enumerate(axes):
            draws = np.array([r.lengthscales[:, j] for r in self.results[False]]).reshape(-1, 4)
            low, middle, high = np.quantile(draws, [0.1, 0.5, 0.9], axis=0)
            ax.hlines(range(4), low, high, color=OUTPUT_COLORS[j], lw=6, alpha=0.4,
                      label="10% to 90%")
            ax.plot(middle, range(4), "o", ms=9, color=OUTPUT_COLORS[j], mec="white",
                    label="median")
            ax.plot(toy.BIAS[j][1], range(4), "|", ms=22, mew=2.5, color=COLOR_TEXT,
                    label="true value")
            ax.set_xscale("log")
            ax.set_xlim(LengthscaleList.LOW, 1.1 * LengthscaleList.HIGH)
            ax.set_xticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
            ax.minorticks_off()
            ax.set_yticks(range(4), INPUTS)
            ax.set_xlabel("lengthscale (1 = the whole range of the input)")
            ax.set_title(f"bias of the {toy.model.names[j]}", fontsize=11, color=COLOR_TEXT)
            self._style(ax)
        axes[0].invert_yaxis()
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 3d - Which inputs does the bias depend on? Short lengthscale: strongly "
                     f"({len(self.SEEDS)} plants together)", fontsize=12, color=COLOR_TEXT)
        return fig

    # ---- run ------------------------------------------------------------------------
    def run(self) -> None:
        """Print the numbers and save the figures of step 3."""
        print("\n" + "=" * 78 + "\nSTEP 3 - Everything together\n" + "=" * 78)
        self._compute()
        self._print()
        for figure, name in ((self.theta, "step3a_theta"), (self.damage, "step3b_damage"),
                             (self.bias, "step3c_bias"),
                             (self.lengthscales, "step3d_lengthscales")):
            figure().savefig(FIGURE_DIR / f"{name}.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step3().run()
    plt.show()


if __name__ == "__main__":
    main()
