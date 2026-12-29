"""The figures of this example. Nothing here is needed to use orthocal."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure

from orthocal import FixedHyperparameters, OrthogonalBias

if TYPE_CHECKING:
    from unknown_bias import UnknownBias

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


class Figures:
    FOLDER = Path(__file__).parent / "figures"

    def __init__(self, study: UnknownBias):
        self.s = study
        self.t, self.curve = study.T[study.best], study.curves[study.best]
        self.gradient = study.objective.gradient(self.t)

    def save_all(self) -> None:
        self.FOLDER.mkdir(exist_ok=True)
        plt.rcParams.update({
            "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
            "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
            "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
            "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED,
            "ytick.color": MUTED, "legend.frameon": False, "legend.fontsize": 9})
        for name, draw in (("1_why_it_matters", self.why), ("2_fit", self.fit),
                           ("3_result", self.result)):
            path = self.FOLDER / f"{name}.png"
            figure = draw()
            figure.savefig(path, dpi=150)
            plt.close(figure)
            print("saved", path)

    # ---- 1. why the hyperparameters matter ----------------------------------------
    def why(self) -> Figure:
        """The bias at the lowest speed, with four sets of hyperparameters, all at the best t."""
        s, fitted = self.s, self.s.fits[-1]
        sets = {
            "Too wiggly: it follows the noise": FixedHyperparameters(2.5, [[0.05, 0.3]], 0.05),
            "Too stiff: it misses the shape": FixedHyperparameters(2.5, [[1.5, 1.5]], 0.4),
            "Too noisy: it trusts nothing": FixedHyperparameters(0.5, [[0.2, 1.5]], 3.0),
            "Fitted by orthocal": fitted,
        }
        fine = torch.linspace(0, 1, 200)
        x_new, row = torch.stack([fine, torch.zeros(200)], dim=-1), s.x[:, 1] == 0
        gap = (s.y[:, 0] - self.curve)[row]
        truth = (s.plant.truth(x_new) - s.solver.run(x_new, self.t))[:, 0]
        figure, axes = plt.subplots(1, 4, figsize=(15, 4), sharey=True, layout="constrained")
        for ax, (title, values) in zip(axes, sets.items()):
            gp = OrthogonalBias(s.x, s.y, values).given(self.gradient)
            bias, color = gp.posterior(x_new, self.curve), AQUA if values is fitted else ORANGE
            mean, sd = bias.mean[:, 0], bias.stddev[:, 0]
            ax.fill_between(fine, mean - 2 * sd, mean + 2 * sd, color=color, alpha=0.2, lw=0)
            ax.plot(fine, mean, color=color, lw=2, label="predicted bias (± 2 sd)")
            ax.plot(fine, truth, color=TEXT, lw=1.2, ls="--", label="true bias")
            ax.plot(s.x[row, 0], gap, "o", color=TEXT, ms=5, label="measurement − solver")
            score = f"{gp.log_marginal(self.curve).item():.0f}".replace("-", "−")
            ax.set(title=f"{title}\nlog-plausibility {score}", xlabel="flow (at the lowest speed)")
        axes[0].set(ylabel="bias of the head [m]", ylim=(-6, 9))
        axes[0].legend(loc="upper left")
        return figure

    # ---- 2. the fit, run after run ------------------------------------------------
    def fit(self) -> Figure:
        s = self.s
        run = range(s.FIRST_RUNS, len(s.T) + 1)
        figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
        axes[0].plot(run, [f.bias_sd[0] for f in s.fits], "o-", color=BLUE, lw=2, ms=6)
        axes[0].set(title="Size of the bias [m]")
        for i, color in enumerate((BLUE, ORANGE)):
            axes[1].plot(run, [f.lengthscales[0, i] for f in s.fits], "o-", color=color, lw=2,
                         ms=6, label=s.solver.inputs[i])
        axes[1].set(title="Lengthscales: how far x must move\nbefore the bias changes", yscale="log",
                    ylim=(0.08, 5))
        axes[1].set_yticks([0.1, 0.3, 1, 3], ["0.1", "0.3", "1", "3"])
        axes[1].minorticks_off()
        axes[1].text(s.FIRST_RUNS, 2.6, "3 is the limit of the fit:\nthe speed hardly matters",
                     va="top", color=TEXT, fontsize=9)
        axes[1].legend(loc="center right")
        axes[2].plot(run, [f.noise_sd[0] for f in s.fits], "o-", color=BLUE, lw=2, ms=6,
                     label="fitted")
        axes[2].axhline(s.plant.noise_sd, color=MUTED, lw=1.5, ls="--",
                        label=f"true value, {s.plant.noise_sd}")
        axes[2].set(title="Measurement noise [m]")
        axes[2].legend(loc="upper right")
        for ax in (axes[0], axes[2]):
            ax.set_ylim(0, 1.25 * ax.dataLim.y1)
        for ax in axes:
            ax.set_xlabel("solver runs so far")
        return figure

    # ---- 3. the result ------------------------------------------------------------
    def result(self) -> Figure:
        """At operating points that were never measured."""
        s = self.s
        x_new = torch.rand(300, 2, generator=torch.Generator().manual_seed(5))
        truth, solver = s.plant.truth(x_new)[:, 0], s.solver.run(x_new, self.t)[:, 0]
        bias = s.objective.bias_at(self.t).posterior(x_new, self.curve).mean[:, 0]
        figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True,
                                    layout="constrained")
        for ax, error, color, name in (
                (axes[0], solver - truth, ORANGE, "Solver at the best t"),
                (axes[1], solver + bias - truth, AQUA, "Solver + predicted bias")):
            ax.plot(x_new[:, 0], error, "o", color=color, ms=5, mec="white", mew=0.5)
            ax.axhline(0, color=TEXT, lw=1)
            ax.set(title=f"{name}: typical error {error.square().mean().sqrt():.2f} m",
                   xlabel="flow (300 new points, all speeds)")
        axes[0].set_ylabel("error of the predicted head [m]")
        return figure
