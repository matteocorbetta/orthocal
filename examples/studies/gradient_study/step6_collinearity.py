"""
Step 6 - Finding redundant parameters without an exact gradient
===============================================================

In a real problem nobody tells us which parameters are collinear, and there is
no exact gradient to check. This step finds redundant directions from the GP
emulator alone, i.e. from runs a BO makes anyway (method: collinearity.py).
The exact gradient appears only as the reference in the figures.

Figures:
    step6a  the diagnostic on four cases (p = 4)
    step6b  what "redundant" means: move along the suspect direction, and the
            output does not change
    step6c  can the verdict be trusted? With and without the probe (p = 8)
    step6d  two reasons for a singular H, which only the diagnostic separates

What to look for
----------------
* 6a: an estimated effect is never exactly zero, because the gradient has an
  error. The diagnostic knows the size of that error, and says "undecided"
  when the effect it sees could be just that.
* 6b: the emulator names the direction. Six runs of the real model check it.
* 6c: with few runs the emulator alone stays undecided rather than guess. With
  the probe, about 10 runs per parameter are enough in this toy.
* 6d: H also becomes nearly singular when the bias prior is smooth (step 5e).
  Its condition number cannot tell the two causes apart. The diagnostic never
  looks at the bias prior, so it can.

CAVEAT: in this toy the collinearity is the same for every t. In a real model
it may exist only in part of Theta: then examine() should be given values of t
near the optimum as well as values spread over Theta.

Run with:   uv run --group examples python examples/studies/gradient_study/step6_collinearity.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from collinearity import CollinearityDiagnostic, CollinearityReport, DirectionProbe, Verdict
from gradient_core import GPEmulatorGradient
from multi_parameter_calibration import CalibrationProblem
from multi_parameter_toy import GradientCorrelation, MultiParameterToy
from section32_toy import (
    COLOR_EXACT,
    COLOR_GP,
    COLOR_GRID,
    COLOR_MUTED,
    COLOR_TEXT,
    FIGURE_DIR,
)

VERDICT_COLORS = {Verdict.ACTIVE: COLOR_GP, Verdict.UNDECIDED: "#c2c2c2",
                  Verdict.REDUNDANT: "#6a4ce2"}


class Step6:
    """Step 6: the collinearity diagnostic and the direction probe."""

    TOLERANCE = 0.01
    SOLVER_NOISE = 1e-3
    N_EXAMINED = 60             # values of t over which the diagnostic averages
    PROBE_CENTRES = 3           # 2 runs each
    P_SMALL, RUNS_SMALL = 4, 60                 # 6a, 6b
    P_LARGE, RUNS_LARGE = 8, (20, 40, 80, 160)  # 6c
    DESIGNS = 6                                 # random designs per bar in 6c
    CORRELATION_MAP = LinearSegmentedColormap.from_list(
        "correlation", ["#257de0", "#efefef", "#ec4647"])

    # ---- helpers --------------------------------------------------------------
    @staticmethod
    def _cases(p: int) -> list[tuple[str, np.ndarray, Verdict]]:
        """(name, correlation of the gradients, true verdict on the weakest direction)."""
        return [
            ("Independent", GradientCorrelation.independent(p), Verdict.ACTIVE),
            ("Pair, ρ = 0.95", GradientCorrelation.pair(p, 0.95), Verdict.ACTIVE),
            ("Pair, ρ = 0.999", GradientCorrelation.pair(p, 0.999), Verdict.REDUNDANT),
            ("Hidden triple", GradientCorrelation.hidden_triple(p), Verdict.REDUNDANT),
        ]

    def _toy(self, C: np.ndarray) -> MultiParameterToy:
        return MultiParameterToy(C, noise_sd=self.SOLVER_NOISE)

    def _examine(self, toy: MultiParameterToy, runs: int, seed: int) -> CollinearityReport:
        """What a user would do: fit the emulator to the runs, ask the diagnostic."""
        gradient = GPEmulatorGradient.from_runs(toy.simulator, toy.x, toy.spread_runs(runs, seed))
        diagnostic = CollinearityDiagnostic(gradient, toy.x, toy.measure.w, toy.box,
                                            self.TOLERANCE)
        return diagnostic.examine(toy.random_t(self.N_EXAMINED, seed=77))

    def _probe(self, toy: MultiParameterToy) -> DirectionProbe:
        return DirectionProbe(toy.simulator, toy.x, toy.measure.w)

    def _centres(self, toy: MultiParameterToy, seed: int) -> np.ndarray:
        return toy.random_t(self.PROBE_CENTRES, seed=500 + seed)

    @staticmethod
    def _style(ax: Axes) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=COLOR_GRID, lw=0.8)
        ax.set_axisbelow(True)

    # ---- figures ----------------------------------------------------------------
    def diagnosis(self) -> Figure:
        """Top: estimated correlations. Bottom: the effect of each direction."""
        p = self.P_SMALL
        names = [f"t{k + 1}" for k in range(p)]
        fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), sharey="row", constrained_layout=True,
                                 height_ratios=(1.15, 1))
        print(f"\n  p = {p}, {self.RUNS_SMALL} runs. Weakest direction of each case "
              f"(+ {2 * self.PROBE_CENTRES} probe runs):")
        for (title, C, _), top, bottom in zip(self._cases(p), *axes):
            toy = self._toy(C)
            report = self._examine(toy, self.RUNS_SMALL, seed=0)
            rho = report.correlation
            image = top.imshow(rho, cmap=self.CORRELATION_MAP, vmin=-1, vmax=1)
            for i in range(p):
                for j in range(p):
                    top.text(j, i, f"{np.round(rho[i, j], 2) + 0.0:.2f}", ha="center",
                             va="center", fontsize=9.5, color=COLOR_TEXT)
            top.set_xticks(range(p), names)
            top.set_yticks(range(p), names)
            top.tick_params(length=0)
            top.spines[:].set_visible(False)
            top.set_title(title, fontsize=11, color=COLOR_TEXT)

            k = np.arange(1, p + 1)
            exact = np.maximum(np.linalg.eigvalsh(C), 1e-5)     # 1e-5: drawn at the bottom
            for i, d in enumerate(report.directions):
                bottom.plot(k[i], d.signal, "o", ms=10, mec="white", zorder=3,
                            color=VERDICT_COLORS[d.verdict])
                bottom.plot([k[i] - 0.28, k[i] + 0.28], [4 * d.noise] * 2, color=COLOR_MUTED,
                            lw=2, zorder=2)
            bottom.plot(k, exact, "o", ms=16, mfc="none", mec=COLOR_EXACT, mew=1.1, zorder=4)
            bottom.axhline(self.TOLERANCE, color=COLOR_MUTED, lw=1.5, ls="--", zorder=1)
            bottom.set_yscale("log")
            bottom.set_ylim(5e-6, 6)
            bottom.set_xticks(k)
            bottom.set_xlabel("direction, from weakest to strongest")
            self._style(bottom)

            weakest = report.weakest
            measured = self._probe(toy).measure(weakest, self._centres(toy, 0))
            verdict = self._probe(toy).verdict(weakest, self._centres(toy, 0), self.TOLERANCE)
            i, j, largest = report.largest_pair()
            print(f"    {title:16s} largest |rho| {abs(largest):.2f} ({names[i]}, {names[j]})   "
                  f"signal {weakest.signal:.4f}  noise {weakest.noise:.4f}  "
                  f"-> {weakest.verdict.value:9s}  probe {measured:.4f} -> {verdict.value}")
            print(f"    {'':16s} direction: {weakest.describe(names)}")
        axes[1, 0].set_ylabel("effect on the output")
        fig.colorbar(image, ax=axes[0, :], shrink=0.8, label="estimated correlation ρ")
        handles = [plt.Line2D([], [], ls="", marker="o", ms=10, mec="white", color=c,
                              label=f"signal: {v.value}") for v, c in VERDICT_COLORS.items()]
        handles += [
            plt.Line2D([], [], color=COLOR_MUTED, lw=2, label="4 × noise (signal must exceed it)"),
            plt.Line2D([], [], ls="", marker="o", ms=14, mfc="none", mec=COLOR_EXACT,
                       label="exact effect (0 drawn at the bottom)"),
            plt.Line2D([], [], color=COLOR_MUTED, lw=1.5, ls="--",
                       label=f"tolerance = {self.TOLERANCE:g}")]
        fig.legend(handles=handles, loc="outside lower center", ncol=6, fontsize=9, frameon=False)
        fig.suptitle(f"Step 6a - The diagnostic from {self.RUNS_SMALL} runs, no exact gradient: "
                     "correlations (top) and effect of each direction (bottom)", fontsize=12,
                     color=COLOR_TEXT)
        return fig

    def moving_along_the_suspect(self) -> Figure:
        """The output when the parameters slide along the suspect, and along t1 alone."""
        p = self.P_SMALL
        toy = self._toy(GradientCorrelation.hidden_triple(p))
        weakest = self._examine(toy, self.RUNS_SMALL, seed=0).weakest
        names = [f"t{k + 1}" for k in range(p)]
        x, centre = np.linspace(0, 1, 401), np.zeros(p)
        suspect = weakest.move / np.max(np.abs(weakest.move))
        steps = (-0.5, -0.25, 0.0, 0.25, 0.5)
        shades = ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e")
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharex=True, sharey=True,
                                 constrained_layout=True)
        for ax, move, title in ((axes[0], np.eye(p)[0], "moving t1 alone"),
                                (axes[1], suspect,
                                 f"moving along the suspect:  {weakest.describe(names)}")):
            for step, color in zip(steps, shades):
                ax.plot(x, toy.clean.f(x, centre + step * move), color=color, lw=1.8,
                        label=f"{step:+g}" if step else "0")
            ax.set_title(title, fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("x")
            self._style(ax)
        axes[0].set_ylabel("output f(x, t)")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5,
                   fontsize=9, frameon=False, title="change of the parameter that moves most",
                   title_fontsize=9)
        fig.suptitle("Step 6b - Hidden triple: three parameters move together, "
                     "and the output stays almost the same", fontsize=12, color=COLOR_TEXT)
        return fig

    def can_we_trust_it(self) -> Figure:
        """Verdict on the weakest direction, over several random designs."""
        p = self.P_LARGE
        cases = self._cases(p)
        fig, axes = plt.subplots(2, len(cases), figsize=(13, 6.4), sharex=True, sharey=True,
                                 constrained_layout=True)
        print(f"\n  p = {p}: verdicts on the weakest direction over {self.DESIGNS} designs "
              "(redundant / undecided / active)")
        for (title, C, truth), column in zip(cases, axes.T):
            toy = self._toy(C)
            probe = self._probe(toy)
            counts = {row: {v: np.zeros(len(self.RUNS_LARGE), int) for v in Verdict}
                      for row in (0, 1)}
            for i, runs in enumerate(self.RUNS_LARGE):
                for seed in range(self.DESIGNS):
                    weakest = self._examine(toy, runs, seed).weakest
                    counts[0][weakest.verdict][i] += 1
                    final = probe.verdict(weakest, self._centres(toy, seed), self.TOLERANCE)
                    counts[1][final][i] += 1
                a, b = ("/".join(str(counts[row][v][i]) for v in Verdict) for row in (0, 1))
                print(f"    {title:16s} (truth: {truth.value:9s}) {runs:4d} runs   "
                      f"emulator alone {a}   with probe {b}")
            for row, ax in enumerate(column):
                bottom = np.zeros(len(self.RUNS_LARGE))
                for v in (Verdict.ACTIVE, Verdict.UNDECIDED, Verdict.REDUNDANT):
                    ax.bar(range(len(self.RUNS_LARGE)), counts[row][v], bottom=bottom, width=0.5,
                           color=VERDICT_COLORS[v], edgecolor="white", linewidth=1.5,
                           label=v.value)
                    bottom += counts[row][v]
                ax.set_xticks(range(len(self.RUNS_LARGE)), self.RUNS_LARGE)
                self._style(ax)
                ax.grid(axis="x", visible=False)
            column[0].set_title(f"{title}\ntruth: {truth.value}", fontsize=11, color=COLOR_TEXT)
            column[1].set_xlabel("runs given to the GP")
        axes[0, 0].set_ylabel("emulator alone\n(designs)")
        axes[1, 0].set_ylabel(f"emulator + {2 * self.PROBE_CENTRES} probe runs\n(designs)")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
                   fontsize=9, frameon=False, title="verdict on the weakest direction",
                   title_fontsize=9)
        fig.suptitle(f"Step 6c - With few runs the emulator alone does not guess; the probe "
                     f"settles it (p = {p})", fontsize=12, color=COLOR_TEXT)
        return fig

    def two_causes(self) -> Figure:
        """Condition number of H against the measured effect of the weakest direction."""
        p, runs = self.P_LARGE, 80
        fig, ax = plt.subplots(figsize=(8.5, 5.4), constrained_layout=True)
        print(f"\n  Two causes of a nearly singular H (p = {p}, {runs} runs + probe):")
        for name, C, color in (
                ("independent parameters", GradientCorrelation.independent(p), COLOR_GP),
                ("hidden triple", GradientCorrelation.hidden_triple(p), "#6a4ce2")):
            toy = self._toy(C)
            weakest = self._examine(toy, runs, seed=0).weakest
            effect = self._probe(toy).measure(weakest, self._centres(toy, 0))
            conditions = []
            for lengthscale, marker in ((0.05, "o"), (0.13, "s")):
                pb = CalibrationProblem(p, C, bias_lengthscale=lengthscale)
                # the exact gradient is used here only to show the true H
                cond = np.linalg.cond(pb.H(toy.exact.gradient(toy.x, pb.theta)))
                conditions.append(min(cond, 1e17))              # beyond: numerically infinite
                ax.plot(conditions[-1], effect, marker, color=color, ms=12, mec="white",
                        label=f"{name}, {'rough' if lengthscale < 0.1 else 'smooth'} bias prior")
                print(f"    {name:24s} bias lengthscale {lengthscale:4g}   "
                      f"cond(H) {cond:8.1e}   measured effect {effect:.4f}")
        ax.axhline(self.TOLERANCE, color=COLOR_MUTED, lw=1.5, ls="--")
        ax.annotate(f"tolerance = {self.TOLERANCE:g}: redundant below", (1.5, self.TOLERANCE),
                    xytext=(0, 5), textcoords="offset points", fontsize=9, color=COLOR_MUTED)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1, 1e18)
        ax.set_ylim(1e-4, 4)
        ax.set_xlabel("condition number of H")
        ax.set_ylabel("effect of the weakest direction, measured by the probe")
        self._style(ax)
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 6d - A badly conditioned H does not mean redundant parameters",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    # ---- run ----------------------------------------------------------------------
    def run(self) -> None:
        """Print the numbers and save the figures of step 6."""
        print("\n" + "=" * 78 + "\nSTEP 6 - Finding redundant parameters from estimated "
              "gradients\n" + "=" * 78)
        for figure, name in ((self.diagnosis, "step6a_diagnosis"),
                             (self.moving_along_the_suspect, "step6b_suspect"),
                             (self.can_we_trust_it, "step6c_trust"),
                             (self.two_causes, "step6d_two_causes")):
            figure().savefig(FIGURE_DIR / f"{name}.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step6().run()
    plt.show()


if __name__ == "__main__":
    main()
