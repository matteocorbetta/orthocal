"""The figures of this example. Nothing here is needed to use orthocal."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from torch import Tensor

from orthocal import FixedHyperparameters, OrthogonalBias
from orthocal.adapters.botorch import OrthogonalObjective

if TYPE_CHECKING:
    from unknown_bias import UnknownBias

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
SPEEDS = "#8dbbf2", "#4f97e8", "#1c64ba", "#0b3568"        # light to dark: slow to fast


class Figures:
    FOLDER = Path(__file__).parent / "figures"

    def __init__(self, study: UnknownBias):
        self.s = study
        self.t, self.curve = study.T[study.best], study.curves[study.best]
        self.gradient = study.objective.gradient(self.t)
        self.t_no_bias = study.best_without_bias()
        self.speeds = study.x[:, 1].unique()
        self.fine = torch.linspace(0, 1, 200)

    def save_all(self) -> None:
        self.FOLDER.mkdir(exist_ok=True)
        plt.rcParams.update({
            "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
            "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
            "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
            "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED,
            "ytick.color": MUTED, "legend.frameon": False, "legend.fontsize": 9})
        for name, draw in (("1_model", self.model), ("2_fit", self.fit),
                           ("3_best_t", self.best_t), ("4_why_it_matters", self.why),
                           ("5_hyperparameters", self.hyperparameters),
                           ("6_new_points", self.new_points)):
            path = self.FOLDER / f"{name}.png"
            figure = draw()
            figure.savefig(path, dpi=150)
            print("saved", path)

    def along_flow(self, speed: Tensor) -> Tensor:
        """Operating points at one speed, all flows. (200 points, 2 inputs)"""
        return torch.stack([self.fine, speed.expand(200)], dim=-1)

    # ---- 1. the model, before any fit ---------------------------------------------
    def model(self) -> Figure:
        figure, axes = plt.subplots(1, 4, figsize=(17, 4.8), layout="constrained")
        start = torch.zeros(2)
        self._map(axes[0], start)
        self._curves(axes[1], start)
        axes[1].set_title("b. The same model, cut at the 4 speeds.\n    It misses the measurements")
        self._curves(axes[2], torch.tensor([1.0, 0.0]), start)
        axes[2].set_title("c. t = (1, 0). Larger t₁: more head,\n    above all at high speed")
        self._curves(axes[3], torch.tensor([0.0, 1.0]), start)
        axes[3].set_title("d. t = (0, 1). Larger t₂: more losses,\n    above all at high flow")
        for ax in axes[1:]:
            ax.set(xlabel="x₁, scaled flow rate", ylabel=self.s.solver.output,
                   xlim=(-0.03, 1.27), ylim=(-15, 82))
            ax.set_xticks([0, 0.5, 1])
        axes[1].plot([], [], "o", color=MUTED, ms=5, label="measurements")
        axes[1].plot([], [], color=MUTED, lw=2, label="model")
        axes[2].plot([], [], color=MUTED, lw=1.2, ls=":", label="model at t = (0, 0)")
        for ax in axes[1:3]:
            ax.legend(loc="lower left")
        return figure

    def _map(self, ax: Axes, t: Tensor) -> None:
        """The head at every flow and speed."""
        s, side = self.s, torch.linspace(0, 1, 60)
        head = s.solver.run(torch.cartesian_prod(side, side), t).view(60, 60).T
        colors = ax.contourf(side, side, head, levels=12, cmap="Blues")
        ax.figure.colorbar(colors, ax=ax, label=f"model {s.solver.output}")
        ax.plot(s.x[:, 0], s.x[:, 1], "o", color=TEXT, ms=5, mec="white", mew=0.8, clip_on=False)
        ax.set(title="a. The model at t = (0, 0).\n    Dots: where we measured",
               xlabel="x₁, scaled flow rate", ylabel="x₂, scaled speed")

    def _curves(self, ax: Axes, t: Tensor, start: Tensor | None = None) -> None:
        """The model at t along the flow, one curve per speed, with the measurements."""
        s = self.s
        for speed, color in zip(self.speeds, SPEEDS):
            x, row = self.along_flow(speed), s.x[:, 1] == speed
            head = s.solver.run(x, t)[:, 0]
            ax.plot(self.fine, head, color=color, lw=2)
            if start is not None:
                ax.plot(self.fine, s.solver.run(x, start)[:, 0], color=color, lw=1.2, ls=":")
            ax.plot(s.x[row, 0], s.y[row, 0], "o", color=color, ms=5, mec="white", mew=0.6)
            ax.text(1.03, head[-1], f"x₂ = {speed:.2f}", va="center", fontsize=9)

    # ---- 2. the fit with no bias, and with a bias with orthogonality --------------
    def fit(self) -> Figure:
        s = self.s
        bias = s.objective.bias_at(self.t)
        figure, axes = plt.subplots(2, 4, figsize=(16, 7.6), sharex=True, sharey="col",
                                    layout="constrained")
        for (top, bottom), speed in zip(axes.T, self.speeds):
            x, row = self.along_flow(speed), s.x[:, 1] == speed
            with torch.no_grad():
                posterior = bias.posterior(x, self.curve)
                mean, sd = posterior.mean[:, 0], posterior.stddev[:, 0]
            alone, best = (s.solver.run(x, t)[:, 0] for t in (self.t_no_bias, self.t))
            top.vlines(s.x[row, 0], s.solver.run(s.x[row], self.t_no_bias)[:, 0], s.y[row, 0],
                       color=ORANGE, lw=1.5, label="gap")
            top.plot(self.fine, alone, color=AQUA, lw=2, label="model at its best t")
            bottom.fill_between(self.fine, best + mean - 2 * sd, best + mean + 2 * sd, color=BLUE,
                                alpha=0.2, lw=0)
            bottom.plot(self.fine, best, color=AQUA, lw=2, label="model at its best t")
            bottom.plot(self.fine, best + mean, color=BLUE, lw=2, label="model + bias (± 2 sd)")
            for ax in (top, bottom):
                ax.plot(self.fine, s.plant.truth(x)[:, 0], color=TEXT, lw=1.2, ls="--",
                        label="the real pump")
                ax.plot(s.x[row, 0], s.y[row, 0], "o", color=TEXT, ms=5, label="measurements")
            top.set_title(f"x₂ = {speed:.2f}")
            bottom.set_xlabel("x₁, scaled flow rate")
        for ax, name, t in ((axes[0, 0], "NO BIAS", self.t_no_bias),
                            (axes[1, 0], "BIAS WITH ORTHOGONALITY", self.t)):
            ax.set_ylabel(f"{name}\nbest t = ({t[0]:.2f}, {t[1]:.2f})".replace("-", "−")
                          + f"\n\n{s.solver.output}")
            ax.legend(loc="lower left")
        return figure

    # ---- 3. the best t of the two fits --------------------------------------------
    def best_t(self) -> Figure:
        """Regions that hold t with 95% probability: J at most 3 below its maximum."""
        s = self.s
        without = OrthogonalObjective(s.bias, s.emulator, s.T, s.curves, tolerance=float("inf"))
        figure, ax = plt.subplots(figsize=(8.5, 5.6), layout="constrained")
        for objective, half, color, name in (
                (without, (0.25, 0.65), MUTED, "bias without orthogonality: 95% region of t"),
                (s.objective, (0.04, 0.08), BLUE, "bias with orthogonality: 95% region of t")):
            t1, t2 = (torch.linspace(c - h, c + h, 60) for c, h in zip(self.t, half))
            grid = torch.cartesian_prod(t1, t2)
            curves = torch.stack([s.run_solver(t) for t in grid])
            with torch.no_grad():
                J = torch.cat([objective(c, t) for c, t in zip(curves.split(400), grid.split(400))])
            J = (J - J.max()).view(60, 60).T
            ax.contourf(t1, t2, J, levels=[-3, 1], colors=[color], alpha=0.25)
            ax.contour(t1, t2, J, levels=[-3], colors=[color], linewidths=2, linestyles="solid")
            ax.plot([], [], color=color, lw=2, label=name)
        ax.plot(*self.t_no_bias, "X", color=AQUA, ms=11, mec=TEXT, mew=0.8,
                label="no bias: best t")
        ax.plot(*self.t, "o", color=BLUE, ms=5, mec="white", mew=0.8, label="bias with orthogonality: best t")
        ax.plot(0.2, -0.3, "D", color="white", ms=7, mec=TEXT, mew=1.2,
                label="t inside RealPump (see the notes in unknown_bias.py)")
        ax.set(title="With orthogonality, adding a bias hardly changes the best t",
               xlabel="t₁, head at zero flow", ylabel="t₂, losses")
        ax.margins(0.05)
        figure.legend(loc="outside lower center", ncols=2)
        return figure

    # ---- 4. why the hyperparameters matter ----------------------------------------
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
            ax.plot(s.x[row, 0], gap, "o", color=TEXT, ms=5, label="measurement − model")
            score = f"{gp.log_marginal(self.curve).item():.0f}".replace("-", "−")
            ax.set(title=f"{title}\nlog-plausibility {score}",
                   xlabel="x₁, scaled flow rate (at x₂ = 0)")
        axes[0].set(ylabel="bias of the head [m]", ylim=(-6, 9))
        axes[0].legend(loc="upper left")
        return figure

    # ---- 5. the hyperparameters, run after run ------------------------------------
    def hyperparameters(self) -> Figure:
        s = self.s
        run = range(s.FIRST_RUNS, len(s.T) + 1)
        figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
        axes[0].plot(run, [f.bias_sd[0] for f in s.fits], "o-", color=BLUE, lw=2, ms=6)
        axes[0].set(title="Size of the bias [m]")
        for i, color in enumerate((BLUE, ORANGE)):
            axes[1].plot(run, [f.lengthscales[0, i] for f in s.fits], "o-", color=color, lw=2,
                         ms=6, label=f"x{'₁₂'[i]}, {s.solver.inputs[i]}")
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
            ax.set_xlabel("runs of the model so far")
        return figure

    # ---- 6. new operating points --------------------------------------------------
    def new_points(self) -> Figure:
        """At operating points that were never measured."""
        s = self.s
        x_new = torch.rand(300, 2, generator=torch.Generator().manual_seed(5))
        truth, solver = s.plant.truth(x_new)[:, 0], s.solver.run(x_new, self.t)[:, 0]
        bias = s.objective.bias_at(self.t).posterior(x_new, self.curve).mean[:, 0]
        figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True,
                                    layout="constrained")
        for ax, error, color, name in (
                (axes[0], solver - truth, ORANGE, "Model at the best t"),
                (axes[1], solver + bias - truth, AQUA, "Model + predicted bias")):
            ax.plot(x_new[:, 0], error, "o", color=color, ms=5, mec="white", mew=0.5)
            ax.axhline(0, color=TEXT, lw=1)
            ax.set(title=f"{name}: typical error {error.square().mean().sqrt():.2f} m",
                   xlabel="x₁, scaled flow rate (300 new points, all speeds)")
        axes[0].set_ylabel("error of the predicted head [m]")
        return figure
