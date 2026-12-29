"""
Step 3 - A toy with several parameters
======================================

From here on t is a vector. This step only introduces the toy (see
multi_parameter_toy.py for its math) and checks that it does what we want.

Figures:
    step3a  what each parameter does to the output, and its gradient
    step3b  the collinearity dial: correlation between the gradients of the
            parameters, for three settings

What to look for
----------------
* 3a: moving t_k slides wave k sideways. The gradient of t_k slides too, so
  its direction depends on t: an estimate that is right at one t cannot be
  reused at another.
* 3b, third column: parameter 3 does exactly what 1 and 2 do together. No
  single correlation looks alarming (0.71), but one EIGENVALUE of the matrix
  is zero. Looking at pairs is not enough; part 3 of the study builds on this.

Run with:   uv run --group examples python examples/studies/gradient_study/step3_multi_parameter_toy.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from gradient_core import CentralDifference
from multi_parameter_toy import GradientCorrelation, MultiParameterToy
from section32_toy import COLOR_FORWARD, COLOR_GRID, COLOR_TEXT, FIGURE_DIR


class Step3:
    """Step 3: the multi-parameter toy and its collinearity dial."""

    P = 4                                           # parameters shown in the figures
    RHO = 0.95                                      # the correlated pair of 3b
    SWEEP = (-1.0, -0.5, 0.0, 0.5, 1.0)             # values of t_k in 3a
    #: Light to dark blue, for ordered values of t_k.
    SWEEP_COLORS = ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e")
    #: Diverging: blue = negative, grey = zero, red = positive correlation.
    CORRELATION_MAP = LinearSegmentedColormap.from_list(
        "correlation", ["#257de0", "#efefef", "#ec4647"])

    def __init__(self):
        p = self.P
        self.settings = [
            ("Independent parameters", MultiParameterToy(GradientCorrelation.independent(p))),
            (f"A correlated pair, ρ = {self.RHO:g}",
             MultiParameterToy(GradientCorrelation.pair(p, self.RHO))),
            ("A hidden triple: g₃ ∝ g₁ + g₂",
             MultiParameterToy(GradientCorrelation.hidden_triple(p))),
        ]
        self.toy = self.settings[0][1]

    @staticmethod
    def _style(ax: Axes) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=COLOR_GRID, lw=0.8)
        ax.set_axisbelow(True)

    # ---- figures ----------------------------------------------------------------
    def what_each_parameter_does(self) -> Figure:
        """One column per parameter: move t_k alone, keep the others at 0."""
        toy = self.toy
        x = np.linspace(0, 1, 401)
        fig, axes = plt.subplots(2, self.P, figsize=(13, 6.2), sharex=True, sharey="row",
                                 constrained_layout=True)
        for k in range(self.P):
            for value, color in zip(self.SWEEP, self.SWEEP_COLORS):
                t = np.zeros(self.P)
                t[k] = value
                axes[0, k].plot(x, toy.simulator.f(x, t), color=color, lw=1.6,
                                label=f"{value:g}")
                axes[1, k].plot(x, toy.exact.gradient(x, t)[:, k], color=color, lw=1.6)
            axes[0, k].set_title(f"moving t{k + 1} only", fontsize=11, color=COLOR_TEXT)
            axes[1, k].set_xlabel("x")
        axes[0, 0].set_ylabel("output f(x, t)")
        axes[1, 0].set_ylabel("gradient ∂f/∂t_k")
        for ax in axes.flat:
            self._style(ax)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
                   ncol=len(self.SWEEP), fontsize=9, frameon=False,
                   title="value of the parameter being moved", title_fontsize=9)
        fig.suptitle("Step 3a - Each parameter slides one wave; its gradient slides with it",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    def collinearity_dial(self) -> Figure:
        """Top: correlation between the gradients. Bottom: eigenvalues of that matrix."""
        fig, axes = plt.subplots(2, len(self.settings), figsize=(12, 7.2),
                                 constrained_layout=True, height_ratios=(1.5, 1))
        names = [f"t{k + 1}" for k in range(self.P)]
        for (title, toy), top, bottom in zip(self.settings, *axes):
            # measured from the exact gradient at one random t (any t gives the same)
            C = toy.correlation_of(toy.exact.gradient(toy.x, toy.random_t(1, seed=0)[0]))
            image = top.imshow(C, cmap=self.CORRELATION_MAP, vmin=-1, vmax=1)
            for i in range(self.P):
                for j in range(self.P):
                    top.text(j, i, f"{np.round(C[i, j], 2) + 0.0:.2f}", ha="center", va="center",
                             fontsize=10, color=COLOR_TEXT)
            top.set_xticks(range(self.P), names)
            top.set_yticks(range(self.P), names)
            top.tick_params(length=0)
            top.spines[:].set_visible(False)
            top.set_title(title, fontsize=11, color=COLOR_TEXT)

            eigenvalues = np.clip(np.linalg.eigvalsh(C)[::-1], 0, None)
            bars = bottom.bar(range(1, self.P + 1), eigenvalues, width=0.45,
                              color=COLOR_FORWARD)
            bottom.bar_label(bars, fmt="%.2f", fontsize=9, color=COLOR_TEXT, padding=2)
            bottom.set_xticks(range(1, self.P + 1))
            bottom.set_ylim(0, 2.3)
            bottom.set_xlabel("eigenvalue number")
            self._style(bottom)
            bottom.grid(axis="x", visible=False)
        axes[1, 0].set_ylabel("eigenvalue")
        fig.colorbar(image, ax=axes[0, :], shrink=0.8, label="correlation of the gradients")
        fig.suptitle("Step 3b - The collinearity dial. A zero eigenvalue means a redundant "
                     "parameter, even when no pair looks suspicious", fontsize=12,
                     color=COLOR_TEXT)
        return fig

    # ---- run ----------------------------------------------------------------------
    def _print_checks(self) -> None:
        """Does the toy do what multi_parameter_toy.py claims?"""
        print("Largest deviation over 50 random t:")
        print(f"  {'p':>3} {'setting':24s} {'gradient vs central diff.':>26} "
              f"{'correlation vs target':>22}")
        for p in (1, 2, 4, 8):
            targets = {"independent": GradientCorrelation.independent(p)}
            if p >= 2:
                targets[f"pair, rho = {self.RHO:g}"] = GradientCorrelation.pair(p, self.RHO)
            if p >= 3:
                targets["hidden triple"] = GradientCorrelation.hidden_triple(p)
            for name, C in targets.items():
                toy = MultiParameterToy(C)
                numerical = CentralDifference(toy.simulator, rel_step=1e-5)
                gradient_gap = correlation_gap = 0.0
                for t in toy.random_t(50, seed=1):
                    G = toy.exact.gradient(toy.x, t)
                    gradient_gap = max(gradient_gap,
                                       np.abs(G - numerical.gradient(toy.x, t)).max())
                    correlation_gap = max(correlation_gap,
                                          np.abs(toy.correlation_of(G) - C).max())
                print(f"  {p:3d} {name:24s} {gradient_gap:26.1e} {correlation_gap:22.1e}")

    def run(self) -> None:
        """Print the checks and save the figures of step 3."""
        print("\n" + "=" * 78 + "\nSTEP 3 - A toy with several parameters\n" + "=" * 78)
        self._print_checks()
        self.what_each_parameter_does().savefig(FIGURE_DIR / "step3a_parameters.png", dpi=150)
        self.collinearity_dial().savefig(FIGURE_DIR / "step3b_collinearity_dial.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step3().run()
    plt.show()


if __name__ == "__main__":
    main()
