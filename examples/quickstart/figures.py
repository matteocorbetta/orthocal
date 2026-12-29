"""The figures of the quickstart. Nothing here is needed to use orthocal."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from orthocal.adapters.botorch import OrthogonalObjective

if TYPE_CHECKING:
    from quickstart import Quickstart

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


class Figures:
    FOLDER = Path(__file__).parent / "figures"

    def __init__(self, study: Quickstart):
        self.s = study
        self.best = study.T[study.best]
        self.other = self.best + torch.tensor([0.5, 0.0, 0.0])      # more heat transfer

    def save_all(self) -> None:
        self.FOLDER.mkdir(exist_ok=True)
        plt.rcParams.update({
            "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
            "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
            "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
            "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED,
            "ytick.color": MUTED, "legend.frameon": False, "legend.fontsize": 9})
        for name, draw in (("1_idea", self.idea), ("2_search", self.search),
                           ("3_result", self.result)):
            path = self.FOLDER / f"{name}.png"
            figure = draw()
            figure.savefig(path, dpi=150)
            plt.close(figure)
            print("saved", path)

    # ---- 1. the idea --------------------------------------------------------------
    def idea(self) -> Figure:
        figure, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
        self._two_explanations(axes[0])
        self._cancel(axes[1])
        self._score_along_t1(axes[2])
        return figure

    def _two_explanations(self, ax: Axes) -> None:
        s, fine = self.s, torch.linspace(0, 1, 200)
        ax.set_title("a. Two values of t, two different biases,\n    the same measurements")
        for t, color, name, shift in ((self.best, AQUA, "best t", -0.005),
                                      (self.other, ORANGE, "larger t₁", 0.005)):
            ax.plot(fine, s.solver.run(fine, t)[:, 0], color=color, lw=2, label=f"solver, {name}")
            ax.vlines(s.x + shift, s.solver.run(s.x, t)[:, 0], s.y[:, 0], color=color, lw=1.5)
        ax.plot(s.x, s.y[:, 0], "o", color=TEXT, ms=5, label="measurements")
        ax.set(xlabel="x, flow rate", ylabel=s.solver.outputs[0])
        ax.legend(loc="upper right")

    def _cancel(self, ax: Axes) -> None:
        """What the rule looks at: gap times gradient, point by point. In general the average
        runs over all the outputs. Here t₁ acts on the temperature only."""
        s = self.s
        ax.set_title("b. The rule: gap × (effect of t₁) must\n    average to zero")
        for t, color, name in ((self.best, AQUA, "best t"), (self.other, ORANGE, "larger t₁")):
            gap = (s.y - s.solver.run(s.x, t))[:, 0]
            product = gap * s.objective.gradient(t)[:, 0, 0]
            ax.plot(s.x, product, "o-", color=color, lw=1.2, ms=5,
                    label=f"{name}: average {round(product.mean().item())}")
            ax.fill_between(s.x, product, color=color, alpha=0.18, lw=0)
        ax.axhline(0, color=TEXT, lw=1)
        ax.set(xlabel="x, flow rate", ylabel="gap × ∂(temperature)/∂t₁   [K²]")
        ax.margins(y=0.25)
        ax.legend(loc="upper left")

    def _score_along_t1(self, ax: Axes) -> None:
        """No solver runs here: the curves come from the emulator."""
        s = self.s
        t = self.best.repeat(201, 1)
        t[:, 0] = torch.linspace(-1, 1, 201)
        without = OrthogonalObjective(s.bias, s.emulator, s.T, s.curves, tolerance=float("inf"))
        ax.set_title("c. With the rule, the data can choose t")
        with torch.no_grad():
            curves = s.emulator.posterior(t).mean
            for objective, color, name in ((without, MUTED, "any bias allowed"),
                                           (s.objective, BLUE, "bias follows the rule")):
                J = objective(curves, t)
                ax.plot(t[:, 0], (J - J.max()).exp(), color=color, lw=2, label=name)
        ax.set(xlabel="t₁, heat transfer (t₂ and t₃ at their best values)",
               ylabel="plausibility, highest = 1", ylim=(0, 1.25))
        ax.legend(loc="upper left")

    # ---- 2. the search ------------------------------------------------------------
    def search(self) -> Figure:
        s = self.s
        scores = s.objective.scores
        below, run = scores - scores.max(), torch.arange(1, len(scores) + 1)
        figure, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
        first = run <= s.FIRST_RUNS
        ax.plot(run[first], below[first], "o", color=MUTED, ms=7, label="first runs, spread out")
        ax.plot(run[~first], below[~first], "o", color=BLUE, ms=7, label="runs chosen by BoTorch")
        ax.step(run, below.cummax(0).values, where="post", color=TEXT, lw=1.2, label="best so far")
        ax.set_yscale("symlog", linthresh=1)
        ax.set(title="BoTorch climbs the score that orthocal computes",
               xlabel="solver run", ylabel="score, compared with the best run")
        ax.legend(loc="lower right")
        return figure

    # ---- 3. the result ------------------------------------------------------------
    def result(self) -> Figure:
        s, fine = self.s, torch.linspace(0, 1, 200)
        with torch.no_grad():
            mean, sd = s.corrected(fine)
        solver, truth = s.solver.run(fine, self.best), s.plant.truth(fine)
        figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
        for j, ax in enumerate(axes):
            ax.fill_between(fine, mean[:, j] - 2 * sd[:, j], mean[:, j] + 2 * sd[:, j],
                            color=BLUE, alpha=0.2, lw=0)
            ax.plot(fine, solver[:, j], color=AQUA, lw=2, label="solver at the best t")
            ax.plot(fine, mean[:, j], color=BLUE, lw=2, label="solver + bias (± 2 sd)")
            ax.plot(fine, truth[:, j], color=TEXT, lw=1.2, ls="--", label="the real plant")
            ax.plot(s.x, s.y[:, j], "o", color=TEXT, ms=5, label="measurements")
            ax.set(title=s.solver.outputs[j], xlabel="x, flow rate")
        axes[0].legend(loc="upper right")
        return figure
