"""The figures of this example. Nothing here is needed to use orthocal."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from torch import Tensor

from orthocal import FixedHyperparameters, OrthogonalBias

if TYPE_CHECKING:
    from uncertainty_on_params import Posterior, UncertaintyOnParams

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
LOW_TO_HIGH = "#8dbbf2", "#4f97e8", "#0b3568"               # light to dark: small to large
LEVEL = 0.9


class Figures:
    FOLDER = Path(__file__).parent / "figures"

    def __init__(self, study: UncertaintyOnParams):
        self.s = study
        self.fine = torch.linspace(0, 4, 200)
        self.no_bias = study.best_without_bias(study.y)
        self.perfect = study.best_without_bias(study.plant.truth(study.x))

    def save_all(self) -> None:
        self.FOLDER.mkdir(exist_ok=True)
        plt.rcParams.update({
            "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
            "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
            "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
            "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED,
            "ytick.color": MUTED, "legend.frameon": False, "legend.fontsize": 9})
        for name, draw in (("1_problem", self.problem), ("2_parameters", self.parameters),
                           ("3_average", self.average), ("4_uncertainty", self.uncertainty),
                           ("5_prediction", self.prediction)):
            path = self.FOLDER / f"{name}.png"
            figure = draw()
            figure.savefig(path, dpi=150)
            print("saved", path)

    def _measurements(self, ax: Axes) -> None:
        ax.plot(self.s.x, self.s.y[:, 0], "o", color=TEXT, ms=6, label="measurements")
        ax.set(xlabel="x, time [hours]", ylabel="temperature [°C]")

    # ---- 1. the measurements and the model ----------------------------------------
    def problem(self) -> Figure:
        s, t = self.s, self.no_bias
        figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
        left.plot(self.fine, s.solver.run(self.fine, t)[:, 0], color=AQUA, lw=2,
                  label=f"model at its best t:  20 + {t[0]:.1f} exp(−{t[1]:.2f} x)")
        self._measurements(left)
        left.set_title("a. The measurements, and the best model with no bias")
        left.legend(loc="upper right")
        gap = s.y[:, 0] - s.solver.run(s.x, t)[:, 0]
        right.vlines(s.x, 0, gap, color=ORANGE, lw=2)
        right.plot(s.x, gap, "o", color=ORANGE, ms=7)
        right.axhline(0, color=AQUA, lw=2)
        right.set(title="b. The gaps it leaves. How much is bias, how much is noise?",
                  xlabel="x, time [hours]", ylabel="measurement − model [°C]")
        return figure

    # ---- 2. what the parameters do ------------------------------------------------
    def parameters(self) -> Figure:
        s, middle = self.s, self.s.solver.bounds.mean(dim=0)
        figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, layout="constrained")
        for k, (ax, name, unit) in enumerate(zip(
                axes, ("t₁: how hot the water is at the start", "t₂: how fast it cools down"),
                ("°C", "1/hour"))):
            low, high = s.solver.bounds[:, k]
            for value, color in zip((low, middle[k], high), LOW_TO_HIGH):
                t = middle.clone()
                t[k] = value
                ax.plot(self.fine, s.solver.run(self.fine, t)[:, 0], color=color, lw=2,
                        label=f"t{'₁₂'[k]} = {value:g} {unit}")
            self._measurements(ax)
            other = f"t₂ = {middle[1]:g} 1/hour" if k == 0 else f"t₁ = {middle[0]:g} °C"
            ax.set_title(f"{'ab'[k]}. {name}\n    (here {other})")
            ax.legend(loc="upper right")
        axes[1].set_ylabel("")
        return figure

    # ---- 3. what the average is made of -------------------------------------------
    def average(self) -> Figure:
        """Top: two sets of hyperparameters, two explanations of the same gaps. Bottom: what each
        of them says about t."""
        s = self.s
        sets = ((s.fitted.bias.hyperparameters, ORANGE, "-", "the fitted set"),
                (self._good_set(1.3), TEXT, "--", "another set"))
        figure, axes = plt.subplots(2, 2, figsize=(12.5, 8.6), layout="constrained")
        for ax, letter, title, (one, color, line, _) in zip(axes[0], "ab", (
                "SMALL NOISE. The bias passes through\n    all the points: the gaps are bias",
                "LARGE NOISE. The bias passes between\n    the points: a part of the gaps is noise"),
                sets):
            self._explanation(ax, one, color, line)
            ax.set_title(f"{letter}. {title}")
        axes[0, 1].sharey(axes[0, 0])
        axes[0, 0].set_ylabel("measurement − model at the best t [°C]")
        axes[0, 0].set_ylim(-5, 7.5)
        for k, (ax, name) in enumerate(zip(axes[1], (
                "t₁, how hot the water is at the start [°C above the room]",
                "t₂, how fast it cools down [1/hour]"))):
            self._answers(ax, k, sets)
            ax.set(title=f"{'cd'[k]}. What they say about t{'₁₂'[k]}", xlabel=name)
        axes[1, 0].set_ylabel("probability density")
        return figure

    def _good_set(self, noise: float) -> FixedHyperparameters:
        """Of the 20 sets with the closest noise, the one that counts most in the average."""
        values = self.s.averaged.bias.hyperparameters
        distance = torch.stack([one.noise_sd[0] for one in values.sets]).log() - math.log(noise)
        near = distance.abs().topk(20, largest=False).indices
        return values.sets[near[values.shares[near].argmax()]]

    def _explanation(self, ax: Axes, one: FixedHyperparameters, color: str, line: str) -> None:
        """The bias that these hyperparameters predict at the best t."""
        s, noise = self.s, one.noise_sd[0]
        objective = s.objective(OrthogonalBias(s.x, s.y, one))
        curve = s.curves[s.fitted.scores.argmax()]
        with torch.no_grad():
            bias = objective.bias_at(s.best).posterior(s.x_new, curve).mean[:, 0]
        ax.fill_between(s.x_new, bias - 2 * noise, bias + 2 * noise, color=color, alpha=0.15, lw=0,
                        label=f"± 2 sd of the noise (sd = {noise:.1f} °C)")
        ax.plot(s.x_new, bias, color=color, ls=line, lw=2, label="predicted bias")
        ax.plot(s.x, s.y[:, 0] - curve, "o", color=TEXT, ms=6, label="the 9 gaps")
        ax.axhline(0, color=AQUA, lw=1.5, label="model at the best t")
        ax.set_xlabel("x, time [hours]")
        ax.legend(loc="upper left", ncols=2)

    def _answers(self, ax: Axes, k: int, sets: tuple) -> None:
        """The probability of parameter k: for each set alone, and for the average of all."""
        s = self.s
        average = self._density(s.posterior_averaged, k)
        ax.fill_between(*average, color=BLUE, alpha=0.2, lw=0)
        ax.plot(*average, color=BLUE, lw=3, label="average of all the sets")
        for one, color, line, name in sets:
            alone = s.posterior(s.objective(OrthogonalBias(s.x, s.y, one)))
            ax.plot(*self._density(alone, k), color=color, lw=2, ls=line,
                    label=f"{name}, noise sd {one.noise_sd[0]:.1f} °C")
        half = (6, 0.12)[k]
        ax.set_xlim(s.best[k] - half, s.best[k] + half)
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper left")

    @staticmethod
    def _density(posterior: Posterior, k: int) -> tuple[Tensor, Tensor]:
        values = (posterior.t1, posterior.t2)[k]
        return values, posterior.of_each()[k] / (values[1] - values[0])

    # ---- 4. the uncertainty of t --------------------------------------------------
    def uncertainty(self) -> Figure:
        s = self.s
        figure, ax = plt.subplots(figsize=(8.5, 6), layout="constrained")
        for posterior, color, name in ((s.posterior_averaged, BLUE, "averaged"),
                                       (s.posterior_fitted, ORANGE, "fitted")):
            table = posterior.probability.view(posterior.POINTS, -1).T
            edge = self._lowest_inside(posterior.probability)
            ax.contourf(posterior.t1, posterior.t2, table, levels=[edge, 1], colors=[color],
                        alpha=0.25)
            ax.contour(posterior.t1, posterior.t2, table, levels=[edge], colors=[color],
                       linewidths=2)
            ax.plot([], [], color=color, lw=2, label=f"{name} hyperparameters: 90% region of t")
        ax.plot(*s.best, "o", color=TEXT, ms=6, mec="white", mew=0.8, label="best t")
        ax.plot(*self.perfect, "D", color="white", ms=8, mec=TEXT, mew=1.4,
                label="best t with perfect measurements (no noise)")
        ax.set(title="The fitted set is too sure of t. The average is not",
               xlabel="t₁, how hot the water is at the start [°C above the room]",
               ylabel="t₂, how fast it cools down [1/hour]",
               xlim=(s.best[0] - 5, s.best[0] + 5), ylim=(s.best[1] - 0.1, s.best[1] + 0.1))
        figure.legend(loc="outside lower center", ncols=2)
        return figure

    @staticmethod
    def _lowest_inside(probability: Tensor) -> float:
        """The smallest region with 90% probability takes the most probable t first. This is the
        probability of the last one it takes."""
        falling = probability.sort(descending=True).values
        return falling[(falling.cumsum(dim=0) < LEVEL).sum()].item()

    # ---- 5. the prediction --------------------------------------------------------
    def prediction(self) -> Figure:
        s, x = self.s, self.s.x_new
        model, model_at_x = (s.solver.run(at, s.best)[:, 0] for at in (x, s.x))
        figure, axes = plt.subplots(1, 3, figsize=(17, 5.2), layout="constrained")
        axes[2].sharey(axes[1])
        for ax, one, minus, minus_at_x in ((axes[0], s.at_all, 0 * model, 0 * model_at_x),
                                           (axes[1], s.at_best, model, model_at_x),
                                           (axes[2], s.at_all, model, model_at_x)):
            middle, sd = one.mean[:, 0] - minus, one.sd[:, 0]
            ax.fill_between(x, middle - 2 * sd, middle + 2 * sd, color=BLUE, alpha=0.2, lw=0)
            ax.plot(x, model - minus, color=AQUA, lw=2, label="model at the best t")
            ax.plot(x, middle, color=BLUE, lw=2, label="model + bias (± 2 sd)")
            ax.plot(x, s.plant.truth(x)[:, 0] - minus, color=TEXT, lw=1.2, ls="--",
                    label="the real tank")
            ax.plot(s.x, s.y[:, 0] - minus_at_x, "o", color=TEXT, ms=5, label="measurements")
            ax.set_xlabel("x, time [hours]")
        axes[0].set(title="a. The prediction, with the uncertainty of t\n",
                    ylabel="temperature [°C]")
        axes[1].set(title="b. At the best t only: the uncertainty of the bias.\n"
                          "    (b and c: minus the model at the best t)",
                    ylabel="difference from the model [°C]")
        axes[2].set(title="c. With the uncertainty of t too\n    (the same as a, enlarged)")
        axes[0].legend(loc="upper right")
        return figure
