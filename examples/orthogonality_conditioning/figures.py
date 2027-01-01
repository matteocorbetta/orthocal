"""The figures of this example. The math is in orthogonality_conditioning.py."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import torch
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from torch import Tensor

if TYPE_CHECKING:
    from orthogonality_conditioning import JointGaussian, OrthogonalityConditioning

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
GREENS = "#6fd3bb", "#00a383", "#00503f"                  # light to dark: low, middle, high t
COLORS = LinearSegmentedColormap.from_list(
    "orange_blue", ["#b9480d", "#f9b48f", "#ffffff", "#8dbbf2", "#1c64ba"])


class Figures:
    FOLDER = Path(__file__).parent / "figures"

    def __init__(self, example: OrthogonalityConditioning):
        self.e = example

    def save_all(self) -> None:
        self.FOLDER.mkdir(exist_ok=True)
        plt.rcParams.update({
            "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
            "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
            "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
            "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED,
            "ytick.color": MUTED, "legend.frameon": False, "legend.fontsize": 9})
        for name, draw in (("1_covariance", self.covariance), ("2_add_a", self.add_a),
                           ("3_plumlee", self.plumlee), ("4_samples", self.samples),
                           ("5_best_t", self.best_t)):
            path = self.FOLDER / f"{name}.png"
            figure = draw()
            figure.savefig(path, dpi=150)
            print("saved", path)

    # ---- 1. the covariance matrix without orthogonality ---------------------------
    def covariance(self) -> Figure:
        figure, (problem, kernel, matrix) = plt.subplots(
            1, 3, figsize=(16, 5.4), layout="constrained", width_ratios=[1, 1, 1.25])
        self._problem(problem)
        self._kernel(kernel)
        self._matrix(matrix, self.e.joint)
        matrix.set_title("c. The covariance matrix of bias ζ and residuals r.\n"
                         "    Three blocks are K; the last one is K + noise")
        return figure

    def _problem(self, ax: Axes) -> None:
        e, fine = self.e, torch.linspace(-0.05, 1.05, 50)
        ax.plot(fine, e.model.run(fine, e.t), color=AQUA, lw=2, label=f"model at t = {e.t:.0f} °C")
        ax.vlines(e.x, e.model.run(e.x, e.t), e.y, color=ORANGE, lw=2, label="residual r")
        ax.plot(e.x, e.y, "o", color=TEXT, ms=8, label="measurements", zorder=3)
        for i, (x, y, r) in enumerate(zip(e.x, e.y, e.r)):
            ax.annotate(f"r{'₁₂₃'[i]} = {r:.0f}", (x, y - r / 2), xytext=(7, 0),
                        textcoords="offset points", va="center")
        ax.set(xlim=(-0.1, 1.25), ylim=(19.6, 22.9), xlabel="x, height in the tank",
               ylabel="temperature [°C]", xticks=e.x.tolist())
        ax.set_title("a. The problem: 3 measurements, and a model\n    with one parameter t")
        ax.legend(loc="upper left", ncols=3, columnspacing=1.2, handlelength=1.4)

    def _kernel(self, ax: Axes) -> None:
        e, fine = self.e, torch.linspace(0, 1.75, 200)
        ax.plot(fine, e.prior.kernel(fine, torch.zeros(1))[:, 0], color=BLUE, lw=2)
        pairs = "a point with itself", "neighbours: ζ₁ζ₂ and ζ₂ζ₃", "the two ends: ζ₁ζ₃"
        for distance, pair in zip(e.x, pairs):
            k = e.prior.kernel(distance[None], torch.zeros(1)).item()
            ax.plot(distance, k, "o", color=BLUE, ms=8)
            ax.annotate(f"{k:.3f}   {pair}", (distance, k), xytext=(9, 6),
                        textcoords="offset points")
        ax.set(xlim=(-0.05, 1.8), ylim=(0, 1.12), xlabel="distance between two points x",
               ylabel="covariance of the bias [°C²]")
        ax.set_title("b. The kernel gives the numbers of K:\n"
                     "    the closer two points, the more similar the bias")

    # ---- 2. one more variable -----------------------------------------------------
    def add_a(self) -> Figure:
        e, n = self.e, len(self.e.joint.matrix)
        figure, ax = plt.subplots(figsize=(11.5, 7), layout="constrained")
        self._matrix(ax, e.with_a)
        for corner, width, height in (((-0.5, n - 0.5), n + 1, 1), ((n - 0.5, -0.5), 1, n + 1)):
            ax.add_patch(Rectangle(corner, width, height, fill=False, ec=ORANGE, lw=3, zorder=4,
                                   clip_on=False))
        ax.set_anchor("W")
        ax.set_title("The same matrix as before, with one more variable (orange):\n"
                     "a = ζ₁ + ζ₂ + ζ₃, the left side of the orthogonality condition")
        h, K = e.with_a.covariance("a", "ζ")[0], e.joint.covariance("ζ", "ζ")
        first_row = " + ".join(f"{k:.3f}" for k in K[0])
        about_covariance = (f"Cov(ζ₁, a) = {first_row} = {h[0]:.3f}:\n"
                            "the sum of row ζ₁ of K. The other rows\nof this column work the same way.")
        about_variance = (f"Var(a) = the sum of all of K = {e.plumlee.H:.3f}.\n"
                          "It is not 0: nobody has told the bias yet\nthat its sum must be 0.")
        for row, note in ((0, about_covariance), (n, about_variance)):
            ax.annotate(note, (n + 0.5, row), xytext=(14, 0), textcoords="offset points",
                        va="center", linespacing=1.5, annotation_clip=False)
        return figure

    # ---- 3. conditioning on a = 0 -------------------------------------------------
    def plumlee(self) -> Figure:
        e = self.e
        figure, axes = plt.subplots(1, 3, figsize=(15, 5.4), layout="constrained")
        names = e.joint.names[:3]
        after = e.orthogonal.covariance("ζ", "ζ")
        before, subtract = e.joint.covariance("ζ", "ζ"), e.plumlee.correction(e.x, e.x)
        for ax, M in zip(axes, (before, subtract, after)):
            self._cells(ax, M, names)
            ax.set_xlabel("sum of each row:  " + ",  ".join(f"{abs(v):.3f}" for v in M @ e.G),
                          fontsize=11, labelpad=10)
        axes[0].set_title("a. BEFORE: r(x, x\u2032) = K.\n    The bias can have any sum")
        axes[1].set_title("b. SUBTRACT: h(x)ᵀ H⁻¹ h(x\u2032).\n    The part of the bias that moves "
                          "with the sum a")
        axes[2].set_title("c. AFTER: $r_θ$(x, x\u2032), given a = 0.\n    Every row sums to 0: the bias "
                          "is orthogonal")
        for ax, sign in zip(axes[1:], "−="):
            ax.text(-0.17, 0.5, sign, transform=ax.transAxes, fontsize=26, ha="center", va="center")
        return figure

    # ---- 4. samples of the bias ---------------------------------------------------
    def samples(self) -> Figure:
        """Rows: before and after the measurements. Columns: without and with orthogonality."""
        e = self.e
        figure, axes = plt.subplots(2, 2, figsize=(14, 9.5), sharex=True, sharey=True,
                                    layout="constrained")
        for ax, gaussian, title in zip(axes.flat, (
                e.before, e.before_orthogonal, e.after, e.after_orthogonal), (
                "a. BEFORE THE MEASUREMENTS, without orthogonality.\n    The bias can be anything smooth",
                "b. BEFORE THE MEASUREMENTS, with orthogonality.\n    In each curve, the 3 dots sum to 0",
                "c. POSTERIOR, without orthogonality.\n    The bias goes through the residuals",
                "d. POSTERIOR, with orthogonality.\n    The shape of the residuals, but the dots sum to 0")):
            self._samples(ax, gaussian)
            ax.set_title(title)
        for ax in axes[1]:
            ax.plot(e.x, e.r, "D", color=TEXT, ms=8, zorder=5, label="residuals r")
            ax.set_xlabel("x, height in the tank")
        for ax in axes[:, 0]:
            ax.set_ylabel("bias ζ [°C]")
        axes[1, 0].legend(loc="lower right")
        axes[1, 1].legend(loc="lower right")
        return figure

    def _samples(self, ax: Axes, gaussian: JointGaussian, n: int = 25) -> None:
        """n curves in blue, one of them in orange, with its three dots added up."""
        e, draws = self.e, gaussian.sample(n, seed=6)
        curves, dots = draws[:, gaussian.blocks["curve"]], draws[:, gaussian.blocks["ζ"]]
        ax.axhline(0, color=MUTED, lw=1)
        ax.plot(e.fine, curves[1:].T, color=BLUE, lw=1, alpha=0.45)
        ax.plot(e.x.expand(n - 1, -1).T, dots[1:].T, "o", color=BLUE, ms=4, alpha=0.6)
        ax.plot(e.fine, curves[0], color=ORANGE, lw=2.5, zorder=4)
        ax.plot(e.x, dots[0], "o", color=ORANGE, ms=8, zorder=4, label="one sample of the bias")
        terms = " + ".join(f"{v:.2f}" for v in dots[0]).replace("+ -", "− ").replace("-", "−")
        total = f"{dots[0] @ e.G:.2f}".replace("-0.00", "0.00").replace("-", "−")
        ax.text(0.02, 0.97, f"orange:  ζ₁ + ζ₂ + ζ₃  =  {terms}  =  {total}", va="top",
                transform=ax.transAxes, fontsize=11)
        ax.set(ylim=(-3.4, 3.4), xticks=e.x.tolist())

    # ---- 5. the best t ------------------------------------------------------------
    def best_t(self) -> Figure:
        e = self.e
        figure, (without, with_, J) = plt.subplots(1, 3, figsize=(17, 5.8), layout="constrained")
        self._predictions(without, "without")
        self._predictions(with_, "with")
        without.set_title("a. Bias WITHOUT orthogonality: it repairs every t.\n"
                          "    All three predictions fit the measurements")
        with_.set_title("b. Bias WITH orthogonality: it cannot repair a wrong t.\n"
                        "    Only one prediction fits the measurements")
        with_.sharey(without)
        for name, color in (("without", MUTED), ("with", BLUE)):
            best, low, high = e.best_t(name)
            J.plot(e.T, e.J[name] - e.J[name].max(), color=color, lw=2.5,
                   label=f"{name} orthogonality:  best t = {best:.2f} °C  ({low:.2f} to {high:.2f})")
            J.plot([low, high], [-1.92, -1.92], "|-", color=color, lw=1.5, ms=14, mew=2)
        J.set(xlim=(18, 25), ylim=(-6.2, 1.4), xlabel="t [°C]",
              ylabel="objective function J, minus its maximum")
        J.set_title("c. The objective function J: a wide peak without orthogonality,\n"
                    "    a narrow one with it. The bars are the 95% ranges")
        J.legend(loc="upper left")
        return figure

    def _predictions(self, ax: Axes, name: str) -> None:
        """The model at three t (dashed), and the same with the predicted bias added (solid)."""
        e, objective = self.e, self.e.objectives[name]
        for t, color in zip((20.0, e.y.mean().item(), 23.0), GREENS):
            bias = objective.bias(t)
            model = e.model.run(e.fine, t)
            ax.plot(e.fine, model, "--", color=color, lw=1.5)
            ax.plot(e.fine, model + bias.mean[bias.blocks["curve"]], color=color, lw=2.5,
                    label=f"t = {t:.2f} °C")
        ax.plot(e.x, e.y, "o", color=TEXT, ms=9, zorder=5, label="measurements")
        ax.set(ylim=(18.9, 24.9), xticks=e.x.tolist(), xlabel="x, height in the tank",
               ylabel="temperature [°C]")
        ax.text(0.98, 0.03, "dashed: model.   solid: model + bias", transform=ax.transAxes,
                ha="right", color=TEXT)
        ax.legend(loc="upper left", ncols=2)

    # ---- drawing a matrix ---------------------------------------------------------
    def _matrix(self, ax: Axes, joint: JointGaussian) -> None:
        """All the variables, with lines between the blocks."""
        self._cells(ax, joint.matrix, joint.names)
        for block in list(joint.blocks.values())[1:]:
            ax.axhline(block.start - 0.5, color=TEXT, lw=2)
            ax.axvline(block.start - 0.5, color=TEXT, lw=2)

    @staticmethod
    def _cells(ax: Axes, M: Tensor, names: list[str]) -> None:
        """Every entry as a coloured cell with its number. Blue is positive, orange negative. The
        darkest blue is for 1 and everything above it."""
        n = len(M)
        ax.imshow(M, cmap=COLORS, vmin=-1.05, vmax=1.05)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{M[i, j]:.3f}".replace("-", "−"), ha="center", va="center",
                        color="white" if M[i, j] > 0.8 else TEXT)
        ax.set_xticks(range(n), names, fontsize=12, color=TEXT)
        ax.set_yticks(range(n), names, fontsize=12, color=TEXT)
        ax.tick_params(length=0)
        ax.grid(False)
        ax.spines[:].set_visible(False)
