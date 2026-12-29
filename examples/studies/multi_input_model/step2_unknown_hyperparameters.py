"""
Step 2 - Own set of x: first theta, then the bias at an unseen x
================================================================

From here on the average that defines theta is taken over OUR OWN set of x: the conditions at
which the plant was measured and the model is run. The bias at any other x is a prediction of
its GP, made afterwards. It never influences theta (bias_prediction.py).

Now the bias size, the noise and the lengthscales are unknown, and averaged out
(input_hyperparameters.py). With several inputs there is a choice to make:

    known values                what nobody has in practice: the best we could hope for
    one per input               every input has its own unknown lengthscale
    one for all inputs          a single unknown lengthscale
    guessed (1 for each)        we do not learn the lengthscales, we assume a smooth bias.
                                Bias size and noise are still learned

Four plants: 32 measured points, spread or clustered; and a true bias whose lengthscales are
the same for both inputs (0.35, 0.35) or very different (0.2, 1.5).

Figures:
    step2a  theta
    step2b  the bias at 64 unseen x
    step2c  one plant: the true bias, and the predicted one
    step2d  what the data say about the lengthscales

What to look for
----------------
* 2a, left: theta is safe in every case. The 90% interval holds it 89% to 97% of the time,
  even with a wrong guess of the lengthscales.
* The table: the typical error of theta is the same for all four ways, to four digits. The
  lengthscales do not move the answer. What they can do is make it look less certain than it
  is (2a, right): a bad guess does not fit the data, the misfit is taken for noise, and the
  posterior is up to 1.6 times too wide.
* 2b: the bias at an unseen x is another matter. With one lengthscale per input the errors
  are 10% to 20% larger than with the known values, and it is honest (85% to 90%). One for
  all inputs is as good if the inputs are alike, and makes errors 40% larger if they are not.
  A guess is the worst: errors up to 2.2 times larger, and the 90% interval holds the truth
  only 51% to 68% of the time. It says it is sure, and it is not.
* 2c (a data set with typical errors), bottom row: one per input is unsure away from the
  measured points, where its errors are. The guess is sure nearly everywhere.
* 2d: with very different lengthscales the data tell the inputs apart. How long the long one
  is remains open: from 1 on, all are nearly the same for the bias.

So: one lengthscale per input, averaged out, is a safe default. If only theta matters the
choice hardly makes a difference.

How it works for theta
----------------------
At our own x the condition says that the bias does not look like the gradient. So along the
gradient the data differ from the model by noise only. The estimate of theta is then close to
least squares, which knows nothing about lengthscales.

CAVEATS. Two inputs, one output, one parameter, exact gradient. The unseen x lie inside the
box of the measured ones. The averaging uses 128 pairs of lengthscales; 512 gave the same
results. With more inputs this number has to be checked again.

Takes about 30 seconds. Run with (one line):
    uv run --group examples python
        examples/studies/multi_input_model/step2_unknown_hyperparameters.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from bias_prediction import OwnPointsCalibration
from input_hyperparameters import InputRange, LengthscaleList
from multi_input_core import OperatingRegion
from operating_toy import DESIGNS, OwnPointsToy
from step1_which_average import COLOR_GRID, COLOR_TEXT, FIGURE_DIR

#: true lengthscales of the bias, for the two inputs
TRUE_LENGTHSCALES = {"alike": (0.35, 0.35), "different": (0.2, 1.5)}
KNOWN, PER_INPUT, SHARED, GUESS = ("known values", "one per input", "one for all inputs",
                                   "guessed (1 for each)")
#: colour and marker
WAYS = {KNOWN: ("#8a8a86", "D"), PER_INPUT: ("#257de0", "o"), SHARED: ("#00b894", "^"),
        GUESS: ("#f47230", "s")}


@dataclass(frozen=True)
class Plant:
    """Where it is measured, and what its bias is like."""

    design: str
    inputs: str

    N = 32

    @property
    def name(self) -> str:
        return f"{self.design}, {self.inputs}"

    def toy(self) -> OwnPointsToy:
        return OwnPointsToy(DESIGNS[self.design](self.N), TRUE_LENGTHSCALES[self.inputs])

    def grid(self, way: str) -> InputRange:
        """What we believe about the hyperparameters."""
        toy = self.toy()
        if way == KNOWN:
            return InputRange(LengthscaleList.fixed(toy.LENGTHSCALES), np.array([toy.BIAS_SD]),
                              np.array([toy.NOISE_SD]))
        return InputRange({PER_INPUT: LengthscaleList.per_input(2),
                           SHARED: LengthscaleList.shared(2),
                           GUESS: LengthscaleList.fixed([1.0, 1.0])}[way])

    def calibrate(self, way: str, seeds: range, T: np.ndarray) -> OwnPointsCalibration:
        toy = self.toy()
        return OwnPointsCalibration(toy, self.grid(way), toy.measure(toy.truths(seeds), seeds), T)


PLANTS = tuple(Plant(d, i) for d in DESIGNS for i in TRUE_LENGTHSCALES)


@dataclass
class Score:
    """One way, on one plant, over many data sets."""

    theta_held: float           # how often the 90% interval holds theta
    theta_sd: float
    theta_error: float          # rms
    bias_held: float            # the same at the unseen x
    bias_error: float           # rms, as a fraction of the size of the bias there
    lengthscales: np.ndarray    # drawn from the posterior, (many, 2)


def evaluate(plant: Plant, way: str, seeds: range, T: np.ndarray, x: np.ndarray) -> Score:
    c = plant.calibrate(way, seeds, T)
    mean = c.p @ T
    sd = np.sqrt(np.sum(c.p * (T - mean[:, None]) ** 2, axis=1))
    below = np.cumsum(c.p, axis=1) - 0.5 * c.p
    low, high = np.array([np.interp([0.05, 0.95], b, T) for b in below]).T
    truth, predicted = c.toy.bias(seeds, x), c.predict_bias(x)
    error = predicted.mean - truth
    theta = c.toy.THETA[0]
    return Score(float(np.mean((low < theta) & (theta < high))), float(sd.mean()),
                 float(np.sqrt(np.mean((mean - theta) ** 2))),
                 float(np.mean(np.abs(error) < 1.645 * predicted.sd)),
                 float(np.sqrt(np.mean(error**2) / np.mean(truth**2))),
                 c.grid.lengthscales.vectors[c.grid.unpack(c.pick)[1]].reshape(-1, 2))


class Step2:
    """Step 2: do we need one lengthscale per input?"""

    T = np.linspace(0.88, 1.12, 49)
    SEEDS = range(400)
    UNSEEN = OperatingRegion(2).spread(64, seed=9)
    EXAMPLE = 32                        # data set of figure 2c: its errors are typical
    WORKERS = 6

    def __init__(self):
        self.scores: dict[tuple[Plant, str], Score] = {}

    @staticmethod
    def _style(ax: Axes) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=COLOR_GRID, lw=0.8)
        ax.set_axisbelow(True)

    # ---- numbers ------------------------------------------------------------------
    def _compute(self) -> None:
        with ProcessPoolExecutor(self.WORKERS) as pool:
            # the slow ones first, so that no worker is left alone with one at the end
            order = sorted(((p, w) for p in PLANTS for w in WAYS), key=lambda k: k[1] != PER_INPUT)
            jobs = {k: pool.submit(evaluate, *k, self.SEEDS, self.T, self.UNSEEN) for k in order}
            self.scores = {(p, w): jobs[p, w].result() for p in PLANTS for w in WAYS}

    def _print(self) -> None:
        print(f"\n  {len(self.SEEDS)} data sets for each line, {Plant.N} measured points. "
              "'held': how often the 90% interval holds the truth")
        print(f"\n  {'':44s}{'theta':>27s}{'bias at unseen x':>24s}\n  {'plant':21s}"
              f"{'lengthscales':23s}{'held':>9s}{'sd':>9s}{'error':>9s}{'held':>13s}{'error':>11s}")
        for (plant, way), s in self.scores.items():
            print(f"  {plant.name:21s}{way:23s}{s.theta_held:9.2f}{s.theta_sd:9.4f}"
                  f"{s.theta_error:9.4f}{s.bias_held:13.2f}{s.bias_error:11.0%}")
        print("  (error: rms; for the bias, relative to its typical size)")

    # ---- figures ------------------------------------------------------------------
    def _dots(self, title: str, panels: tuple, target: tuple[float | None, ...]) -> Figure:
        """One row for each plant, one dot for each way."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, constrained_layout=True)
        for ax, (label, value), goal in zip(axes, panels, target):
            for k, (way, (color, marker)) in enumerate(WAYS.items()):
                ax.plot([value(p, way) for p in PLANTS], np.arange(len(PLANTS)) + 0.15 * (k - 1.5),
                        marker, ms=9, color=color, mec="white", label=way)
            if goal is not None:
                ax.axvline(goal, color=COLOR_TEXT, lw=1.2, ls=":")
            ax.set_xlabel(label)
            self._style(ax)
        axes[0].set_yticks(range(len(PLANTS)), [f"{p.design} points,\nlengthscales {p.inputs}"
                                                for p in PLANTS])
        axes[0].invert_yaxis()
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4,
                   fontsize=9, frameon=False)
        fig.suptitle(title, fontsize=12, color=COLOR_TEXT)
        return fig

    def theta(self) -> Figure:
        s = self.scores
        fig = self._dots("Step 2a - θ is safe, whatever we do about the lengthscales", (
            ("how often the 90% interval holds θ", lambda p, w: s[p, w].theta_held),
            ("width of the posterior, relative to known values",
             lambda p, w: s[p, w].theta_sd / s[p, KNOWN].theta_sd)), (0.9, 1.0))
        fig.axes[0].set_xlim(0.4, 1.01)
        return fig

    def bias(self) -> Figure:
        s = self.scores
        fig = self._dots("Step 2b - The bias at unseen x needs good lengthscales", (
            ("how often the 90% interval holds the true bias", lambda p, w: s[p, w].bias_held),
            ("typical error, relative to the size of the bias", lambda p, w: s[p, w].bias_error)),
            (0.9, None))
        fig.axes[0].set_xlim(0.4, 1.01)
        fig.axes[1].set_xlim(left=0)
        return fig

    def maps(self) -> Figure:
        """The bias over all conditions, true and predicted, for one data set."""
        plant, seeds = Plant("clustered", "different"), range(self.EXAMPLE, self.EXAMPLE + 1)
        axis = np.linspace(0, 1, 41)
        x = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
        toy, K = plant.toy(), lambda v: toy.scales.s[0] * v.reshape(41, 41).T
        truth = K(toy.bias(seeds, x)[0])
        limit = 2 * np.ceil(np.abs(truth).max() / 2)
        fig, axes = plt.subplots(2, 4, figsize=(15, 7.4), sharex=True, sharey=True,
                                 constrained_layout=True)
        levels, sd_levels = np.linspace(-limit, limit, 13), np.linspace(0, 4, 9)
        style = dict(cmap="RdBu_r", levels=levels, extend="both", alpha=0.75)
        shade = axes[0, 0].contourf(axis, axis, truth, **style)
        axes[0, 0].set_title("the true bias", fontsize=11, color=COLOR_TEXT)
        for column, way in zip(axes.T[1:], (PER_INPUT, SHARED, GUESS)):
            p = plant.calibrate(way, seeds, self.T).predict_bias(x)
            mean = K(p.mean[0])
            column[0].contourf(axis, axis, mean, **style)
            column[0].set_title(f"predicted, {way}\ntypical error "
                                f"{np.sqrt(np.mean((mean - truth) ** 2)):.1f} K", fontsize=11,
                                color=COLOR_TEXT)
            unsure = column[1].contourf(axis, axis, K(p.sd[0]), cmap="Greys", levels=sd_levels,
                                        extend="max")
            column[1].set_title("how unsure it says it is", fontsize=11, color=COLOR_TEXT)
            column[1].set_xlabel("flow rate x₁")
        for ax in axes.ravel():
            ax.spines[["top", "right"]].set_visible(False)
        for ax in np.append(axes[0], axes[1, 1:]):
            ax.plot(*toy.X.T, "o", ms=5, color=COLOR_TEXT, mec="white", label="measured points")
        axes[0, 0].set_xlabel("flow rate x₁")
        axes[0, 0].tick_params(labelbottom=True)
        axes[1, 0].axis("off")
        axes[1, 0].legend(*axes[0, 0].get_legend_handles_labels(), loc="center", fontsize=10,
                          frameon=False)
        axes[0, 0].set_ylabel("wall temperature x₂")
        axes[1, 1].set_ylabel("wall temperature x₂")
        fig.colorbar(shade, ax=axes[0], label="bias [K]", ticks=np.linspace(-limit, limit, 5))
        fig.colorbar(unsure, ax=axes[1], label="sd [K]")
        fig.suptitle("Step 2c - One plant: clustered points, a bias that changes with the flow and "
                     "hardly with the wall temperature", fontsize=12, color=COLOR_TEXT)
        return fig

    def learned(self) -> Figure:
        """The posterior of the two lengthscales, all data sets together."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, constrained_layout=True)
        bins = np.geomspace(LengthscaleList.LOW, LengthscaleList.HIGH, 17)
        for ax, inputs in zip(axes, TRUE_LENGTHSCALES):
            draws = self.scores[Plant("spread", inputs), PER_INPUT].lengthscales
            truth = TRUE_LENGTHSCALES[inputs]
            for k, (color, label) in enumerate((("#8e6bd1", "flow rate x₁"),
                                                ("#00a3a3", "wall temperature x₂"))):
                height = np.histogram(draws[:, k], bins)[0] / len(draws)
                ax.stairs(height, bins, color=color, lw=2, label=label)
                ax.axvline(truth[k], color=color, lw=2, ls="--" if k else ":")
            ax.set_xscale("log")
            ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2], ["0.05", "0.1", "0.2", "0.5", "1", "2"])
            ax.minorticks_off()
            ax.set_xlabel("lengthscale (1 = the whole range of the input)")
            ax.set_title(f"true lengthscales {truth[0]:g} and {truth[1]:g}", fontsize=11,
                         color=COLOR_TEXT)
            self._style(ax)
        axes[0].set_ylabel("posterior probability")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 2d - What the data say about the lengthscales (spread points, all data "
                     "sets together; vertical lines: true values)", fontsize=12, color=COLOR_TEXT)
        return fig

    # ---- run ------------------------------------------------------------------------
    def run(self) -> None:
        """Print the numbers and save the figures of step 2."""
        print("\n" + "=" * 78 + "\nSTEP 2 - Own set of x: theta, then the bias at an unseen x\n"
              + "=" * 78)
        self._compute()
        self._print()
        for figure, name in ((self.theta, "step2a_theta"), (self.bias, "step2b_bias"),
                             (self.maps, "step2c_maps"), (self.learned, "step2d_lengthscales")):
            figure().savefig(FIGURE_DIR / f"{name}.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step2().run()
    plt.show()


if __name__ == "__main__":
    main()
