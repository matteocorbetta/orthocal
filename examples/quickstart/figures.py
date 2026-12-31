"""The figures of the quickstart. Nothing here is needed to use orthocal."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from torch import Tensor

from orthocal.adapters.botorch import OrthogonalObjective

if TYPE_CHECKING:
    from quickstart import Quickstart

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
SHADES = "#8dbbf2", "#1c64ba", "#0b3568"                   # light to dark: low, middle, high t


class Figures:
    FOLDER = Path(__file__).parent / "figures"

    def __init__(self, study: Quickstart):
        self.s = study
        self.best = study.T[study.best]
        self.no_bias = study.best_without_bias()
        self.fine = torch.linspace(0, 1, 200)
        self.other = self.best + torch.tensor([0.5, 0.0, 0.0])      # more heat transfer

    def save_all(self) -> None:
        self.FOLDER.mkdir(exist_ok=True)
        plt.rcParams.update({
            "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
            "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
            "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
            "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED,
            "ytick.color": MUTED, "legend.frameon": False, "legend.fontsize": 9})
        for name, draw in (("1_problem", self.problem), ("2_parameters", self.parameters),
                           ("3_fit", self.fit), ("4_idea", self.idea),
                           ("5_best_t", self.best_t), ("6_search", self.search)):
            path = self.FOLDER / f"{name}.png"
            figure = draw()
            figure.savefig(path, dpi=150)
            print("saved", path)

    def _measurements(self, ax: Axes, j: int, label: str | None = "measurements") -> None:
        ax.plot(self.s.x, self.s.y[:, j], "o", color=TEXT, ms=5, label=label, zorder=3)

    def _gaps(self, ax: Axes, j: int, t: Tensor) -> None:
        """Vertical lines from the model at t to the measurements."""
        s = self.s
        ax.vlines(s.x, s.solver.run(s.x, t)[:, j], s.y[:, j], color=ORANGE, lw=1.5, label="gap")

    # ---- 1. the problem -----------------------------------------------------------
    def problem(self) -> Figure:
        s, start = self.s, torch.zeros(3)
        figure, axes = plt.subplots(2, 3, figsize=(14, 7.4), sharex=True, layout="constrained")
        before, left = s.solver.run(self.fine, start), s.y - s.solver.run(s.x, self.no_bias)
        for j, (data, model, rest) in enumerate(axes):
            self._measurements(data, j)
            self._gaps(model, j, start)
            model.plot(self.fine, before[:, j], color=AQUA, lw=2, label="model at t = (0, 0, 0)")
            self._measurements(model, j)
            data.sharey(model)
            noise = 2 * s.plant.noise_sd[j].item()
            rest.axhspan(-noise, noise, color=MUTED, alpha=0.2, lw=0, label="noise (± 2 sd)")
            rest.axhline(0, color=AQUA, lw=2, label="model at its best t")
            rest.vlines(s.x, 0, left[:, j], color=ORANGE, lw=1.5)
            rest.plot(s.x, left[:, j], "o", color=ORANGE, ms=5, label="gap that is left")
            data.set_ylabel(s.solver.outputs[j])
            rest.set_ylabel("gap: " + s.solver.outputs[j])
        axes[0, 0].set_title("a. We measured two outputs\n    at 16 flow rates")
        axes[0, 1].set_title("b. We have a model, but we do not know t.\n    A first guess leaves gaps")
        axes[0, 2].set_title("c. Even the best t leaves gaps, too large and\n"
                             "    too regular to be noise: this is the bias")
        for ax in axes[1]:
            ax.set_xlabel("x, scaled flow rate")
        for ax, corner in zip(axes[0], ("upper right", "upper right", "upper left")):
            ax.legend(loc=corner)
        return figure

    # ---- 2. what the parameters do ------------------------------------------------
    def parameters(self) -> Figure:
        s = self.s
        figure, axes = plt.subplots(2, 3, figsize=(14, 7.4), sharex=True, sharey="row",
                                    layout="constrained")
        names = "t₁, heat transfer", "t₂, dirt in the pipes", "t₃, growth of the pressure drop"
        no_effect = {(0, 2), (1, 0)}                                # (output, parameter)
        for k, name in enumerate(names):
            for value, color in zip((-1.0, 0.0, 1.0), SHADES):
                t = torch.zeros(3)
                t[k] = value
                curves = s.solver.run(self.fine, t)
                for j in range(2):
                    axes[j, k].plot(self.fine, curves[:, j], color=color, lw=2,
                                    label=f"t{'₁₂₃'[k]} = {value:.0f}".replace("-", "−"))
            for j in range(2):
                self._measurements(axes[j, k], j, label=None)
                if (j, k) in no_effect:
                    axes[j, k].text(0.5, 0.93, "no effect on this output", ha="center",
                                    transform=axes[j, k].transAxes, color=TEXT)
            axes[0, k].set_title(f"{name}\n(the other two are 0)")
            axes[1 if k else 0, k].legend(loc="upper left" if k else "upper right")
            axes[1, k].set_xlabel("x, scaled flow rate")
        for j in range(2):
            axes[j, 0].set_ylabel(s.solver.outputs[j])
        return figure

    # ---- 3. the three predictions -------------------------------------------------
    def fit(self) -> Figure:
        """No bias, bias without orthogonality, bias with orthogonality. Green: the model, at its
        best t and at all the other plausible t. Blue: the prediction, model + bias."""
        s, fine = self.s, self.fine
        truth = s.plant.truth(fine)
        figure, axes = plt.subplots(2, 3, figsize=(16, 8.4), sharex=True, sharey="row",
                                    layout="constrained")
        for column, name, (score, half) in zip(axes.T, (
                "a. NO BIAS: the prediction is the model.\n    t is well determined, but the "
                "prediction is poor",
                "b. BIAS WITHOUT ORTHOGONALITY: a good prediction,\n    but many different t, and "
                "models, give it",
                "c. BIAS WITH ORTHOGONALITY: a good prediction,\n    and t is well determined"),
                self._cases()):
            T, share = self._plausible(score, half)
            t = T[share.argmax()]
            models = torch.stack([s.solver.run(fine, one) for one in T])
            average = torch.einsum("i,i...->...", share, models)
            spread = torch.einsum("i,i...->...", share, (models - average) ** 2).sqrt()
            prediction, sd = s.solver.run(fine, t), None
            if isinstance(score, OrthogonalObjective):
                with torch.no_grad():
                    bias = score.bias_at(t).posterior(fine, s.run_solver(t))
                prediction, sd = prediction + bias.mean, bias.stddev
            error = (prediction - truth).square().mean(dim=0).sqrt()
            for j, ax in enumerate(column):
                ax.fill_between(fine, average[:, j] - 2 * spread[:, j],
                                average[:, j] + 2 * spread[:, j], color=AQUA, alpha=0.25, lw=0,
                                label="model at all plausible t (± 2 sd)")
                ax.plot(fine, s.solver.run(fine, t)[:, j], color=AQUA, lw=2,
                        label="model at its best t")
                if sd is not None:
                    ax.fill_between(fine, prediction[:, j] - 2 * sd[:, j],
                                    prediction[:, j] + 2 * sd[:, j], color=BLUE, alpha=0.2, lw=0)
                    ax.plot(fine, prediction[:, j], color=BLUE, lw=2,
                            label="model + bias (± 2 sd)")
                ax.plot(fine, truth[:, j], color=TEXT, lw=1.2, ls="--", label="the real plant")
                self._measurements(ax, j)
                unit = s.solver.outputs[j].split("[")[1].rstrip("]")
                ax.text(0.97 if j else 0.03, 0.05, "typical error of the prediction: "
                        f"{error[j]:.{2 + j}f} {unit}", transform=ax.transAxes, color=TEXT,
                        ha="right" if j else "left")
            column[0].set_title(name)
            column[0].legend(loc="upper right")
            column[1].set_xlabel("x, scaled flow rate")
        for ax, output in zip(axes[:, 0], s.solver.outputs):
            ax.set_ylabel(output)
        return figure

    def _cases(self) -> tuple[tuple[Callable, Tensor], ...]:
        """The three fits: the score of a curve at t, and how far from the best t to look."""
        s, near = self.s, torch.tensor([0.12, 0.17, 0.24])

        def no_bias(curves: Tensor, t: Tensor) -> Tensor:
            """All the gaps are measurement noise."""
            gaps = (s.y - curves.unflatten(-1, s.y.shape)) / s.plant.noise_sd
            return -0.5 * gaps.square().sum(dim=(-2, -1))

        without = OrthogonalObjective(s.bias, s.emulator, s.T, s.curves, tolerance=float("inf"))
        return (no_bias, near), (without, torch.full((3,), 2.0)), (s.objective, near)

    def _plausible(self, score: Callable, half: Tensor) -> tuple[Tensor, Tensor]:
        """Many t around the best one, not further than `half`, and the probability of each, which
        is proportional to exp(score)."""
        s, (lowest, highest) = self.s, self.s.solver.bounds
        low, high = (self.best - half).maximum(lowest), (self.best + half).minimum(highest)
        u = torch.quasirandom.SobolEngine(3, scramble=True, seed=1).draw(8192).double()
        T = low + u * (high - low)
        curves = torch.stack([s.run_solver(t) for t in T])
        with torch.no_grad():
            J = torch.cat([score(c, t) for c, t in zip(curves.split(500), T.split(500))])
        return T, J.softmax(dim=0)

    # ---- 4. the idea --------------------------------------------------------------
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
            ax.plot(fine, s.solver.run(fine, t)[:, 0], color=color, lw=2, label=f"model, {name}")
            ax.vlines(s.x + shift, s.solver.run(s.x, t)[:, 0], s.y[:, 0], color=color, lw=1.5)
        ax.plot(s.x, s.y[:, 0], "o", color=TEXT, ms=5, label="measurements")
        ax.set(xlabel="x, scaled flow rate", ylabel=s.solver.outputs[0])
        ax.legend(loc="upper right")

    def _cancel(self, ax: Axes) -> None:
        """What orthogonality looks at: gap times gradient, point by point. In general the average
        runs over all the outputs. Here t₁ acts on the temperature only."""
        s = self.s
        ax.set_title("b. Orthogonality: gap × (effect of t₁)\n    must average to zero")
        for t, color, name in ((self.best, AQUA, "best t"), (self.other, ORANGE, "larger t₁")):
            gap = (s.y - s.solver.run(s.x, t))[:, 0]
            product = gap * s.objective.gradient(t)[:, 0, 0]
            ax.plot(s.x, product, "o-", color=color, lw=1.2, ms=5,
                    label=f"{name}: average {round(product.mean().item())}")
            ax.fill_between(s.x, product, color=color, alpha=0.18, lw=0)
        ax.axhline(0, color=TEXT, lw=1)
        ax.set(xlabel="x, scaled flow rate", ylabel="gap × ∂(temperature)/∂t₁   [K²]")
        ax.margins(y=0.25)
        ax.legend(loc="upper left")

    def _score_along_t1(self, ax: Axes) -> None:
        """No solver runs here: the curves come from the emulator."""
        s = self.s
        t = self.best.repeat(201, 1)
        t[:, 0] = torch.linspace(-1, 1, 201)
        without = OrthogonalObjective(s.bias, s.emulator, s.T, s.curves, tolerance=float("inf"))
        ax.set_title("c. With orthogonality, the data can choose t")
        with torch.no_grad():
            curves = s.emulator.posterior(t).mean
            for objective, color, name in ((without, MUTED, "bias without orthogonality"),
                                           (s.objective, BLUE, "bias with orthogonality")):
                J = objective(curves, t)
                ax.plot(t[:, 0], (J - J.max()).exp(), color=color, lw=2, label=name)
        ax.set(xlabel="t₁, heat transfer (t₂ and t₃ at their best values)",
               ylabel="plausibility, highest = 1", ylim=(0, 1.25))
        ax.legend(loc="upper left")

    # ---- 5. the best t of the three fits ------------------------------------------
    def best_t(self) -> Figure:
        s, rows = self.s, torch.arange(3)
        figure, ax = plt.subplots(figsize=(9, 5.4), layout="constrained")
        for (score, half), shift, color, name in zip(
                self._cases(), (-0.27, 0.27, -0.09), (AQUA, MUTED, BLUE),
                ("no bias", "bias without orthogonality", "bias with orthogonality")):
            low, high = self._range(*self._plausible(score, half))
            ax.hlines(rows + shift, low, high, color=color, lw=6, alpha=0.6,
                      label=f"{name}: 95% range of t")
        ax.plot(self.no_bias, rows - 0.27, "X", color=AQUA, ms=9, mec=TEXT, mew=0.8,
                label="no bias: best t")
        ax.plot(self.best, rows - 0.09, "o", color=BLUE, ms=7, mec="white", mew=0.8,
                label="bias with orthogonality: best t")
        ax.plot(s.plant.t, rows + 0.09, "D", color="white", ms=7, mec=TEXT, mew=1.2,
                label="t inside Plant (see the notes in quickstart.py)")
        ax.set_yticks(rows, ["t₁, heat transfer", "t₂, dirt in the pipes",
                             "t₃, growth of the\npressure drop"])
        ax.set(title="With orthogonality, adding a bias hardly changes t",
               xlabel="value of the parameter (allowed: from −1 to 1)", xlim=(-1, 1),
               ylim=(2.5, -0.5))
        figure.legend(loc="outside lower center", ncols=2)
        return figure

    @staticmethod
    def _range(T: Tensor, share: Tensor) -> tuple[Tensor, Tensor]:
        """Where each parameter is with 95% probability."""
        values, order = T.sort(dim=0)
        below, k = share[order].cumsum(dim=0), torch.arange(3)
        return tuple(values[(below < q).sum(dim=0), k] for q in (0.025, 0.975))

    # ---- 6. the search ------------------------------------------------------------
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
        ax.set(title="BoTorch maximises the objective function J that orthocal computes",
               xlabel="run of the model", ylabel="J, compared with the best run")
        ax.legend(loc="lower right")
        return figure
