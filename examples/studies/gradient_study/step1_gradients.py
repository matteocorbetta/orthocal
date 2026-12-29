"""
Step 1 - How good is a gradient we have to estimate?
====================================================

The orthogonal prior needs df/dt. A real simulator does not provide it, so we
estimate it, in three ways, on the toy where the exact answer is known:

    forward difference   slope between runs at t and t + h
    central difference   slope between runs at t - h and t + h
    GP emulator          fit a GP to a few runs, differentiate the GP

Figures:
    step1a  the three estimates against the exact gradient, and their errors
    step1b  the GP learning the gradient as runs are added, with its error bar
    step1c  error against the step h, without and with solver noise
    step1d  error of the GP against the number of runs

What to look for
----------------
* Finite differences have a step to choose, and two ways to get it wrong.
  Too large: a chord is not a tangent. Too small: the difference between two
  runs is mostly solver noise e, and the slope error grows like e / h.
* The GP has no step. It looks at ALL runs at once, and its nugget lets it
  treat small wiggles as noise. Its price is a minimum number of runs. Below
  it the emulator is wrong, and its error bar, though wide, is too optimistic
  (over random designs of 4-6 runs, "2 sd" covers about 80-90% of the errors,
  sometimes only half; from 10 runs on, 90% or more on average).
* WHERE the runs are matters as much as how many: well-spread runs need far
  fewer than random ones. BO's runs will not be well spread.
* The cost is counted differently. Finite differences pay extra runs at EVERY
  candidate t. The GP reuses the runs BO makes anyway.

Run with:   uv run --group examples python examples/studies/gradient_study/step1_gradients.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from gradient_core import RunCounter
from section32_toy import (
    COLOR_CENTRAL,
    COLOR_EXACT,
    COLOR_FORWARD,
    COLOR_GP,
    COLOR_GRID,
    COLOR_MUTED,
    COLOR_TEXT,
    FIGURE_DIR,
    Section32GradientToy,
)


class Step1:
    """Step 1: accuracy of the numerical gradients against the analytic one."""

    REL_STEP = 0.01                     # finite-difference step, fraction of the range
    N_RUNS = 10                         # runs given to the emulator in 1a
    N_RUNS_1B = (6, 8, 10)
    NOISE_SDS = (0.0, 1e-4, 1e-2)       # solver noise, in units of the output
    STEPS = np.logspace(-5, np.log10(0.3), 25)
    N_RUNS_1D = (4, 6, 8, 10, 12, 15, 20, 30)
    N_RANDOM = 20                       # random designs per point in 1d

    def __init__(self, toy: Section32GradientToy):
        self.toy = toy
        self.t = toy.t_test[:, 0]

    # ---- helpers --------------------------------------------------------------
    @staticmethod
    def _style(ax: Axes) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=COLOR_GRID, lw=0.8)
        ax.set_axisbelow(True)

    @staticmethod
    def _noise_title(sd: float) -> str:
        return "no solver noise" if sd == 0 else f"solver noise sd = {sd:g}"

    def _methods(self) -> list[tuple[str, str, object]]:
        """(title, colour, provider) for the three estimates compared in 1a."""
        toy = self.toy
        return [
            (f"Forward difference, step {self.REL_STEP:.0%} of range", COLOR_FORWARD,
             toy.forward(self.REL_STEP)),
            (f"Central difference, step {self.REL_STEP:.0%} of range", COLOR_CENTRAL,
             toy.central(self.REL_STEP)),
            (f"GP emulator, {self.N_RUNS} runs", COLOR_GP,
             toy.emulator(toy.even_design(self.N_RUNS))),
        ]

    # ---- figures ----------------------------------------------------------------
    def gradients_and_errors(self) -> Figure:
        """Top: the estimate on top of the exact gradient, at both inputs.
        Bottom: the size of the error at each t (log scale, same for all)."""
        toy = self.toy
        fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), sharex=True, sharey="row",
                                 constrained_layout=True)
        for (title, color, provider), top, bottom in zip(self._methods(), *axes):
            G = toy.on_test_points(provider)
            for j, x in enumerate(toy.x):
                top.plot(self.t, toy.G_exact[:, j], color=COLOR_EXACT, lw=6, alpha=0.18,
                         label="exact" if j == 0 else None)
                top.plot(self.t, G[:, j], color=color, lw=1.8,
                         label="estimate" if j == 0 else None)
                top.annotate(f"x = {x:g}", (0, toy.G_exact[len(self.t) // 2, j]),
                             xytext=(0, 7), textcoords="offset points", ha="center",
                             fontsize=9, color=COLOR_TEXT)
            top.set_title(title, fontsize=11, color=COLOR_TEXT)
            top.legend(loc="lower center", ncol=2, fontsize=9, frameon=False)

            # one number per t: root mean square over the two inputs
            error = np.sqrt(np.mean((G - toy.G_exact) ** 2, axis=1))
            bottom.semilogy(self.t, error, color=color, lw=1.8, label="actual error")
            if color == COLOR_GP:
                sd = np.array([provider.gradient_sd(toy.x, t)[:, 0] for t in toy.t_test])
                bottom.semilogy(self.t, 2 * np.sqrt(np.mean(sd**2, axis=1)), color=COLOR_MUTED,
                                lw=1.2, ls="--", label="GP error bar (2 sd)")
                bottom.plot(provider.emulator.T[:, 0], np.full(self.N_RUNS, 0.02), "|",
                            color=COLOR_TEXT, ms=9, transform=bottom.get_xaxis_transform(),
                            label="runs")
                bottom.legend(loc="upper center", ncol=2, fontsize=8.5, frameon=False)
            bottom.set_xlabel("t")
        axes[0, 0].set_ylim(-2.7, 2.9)
        axes[1, 0].set_ylim(3e-6, 20)
        axes[0, 0].set_ylabel("∂f/∂t")
        axes[1, 0].set_ylabel("size of the error in ∂f/∂t")
        for ax in axes.flat:
            self._style(ax)
        fig.suptitle("Step 1a - Three numerical gradients against the exact one",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    def emulator_learning(self) -> Figure:
        """Top: the emulated OUTPUT. Bottom: its slope, the gradient we want.
        One column per number of runs, at x = 2 (the harder input)."""
        toy, j = self.toy, 1
        exact_f = np.array([toy.simulator.f(toy.x, t)[j] for t in toy.t_test])
        fig, axes = plt.subplots(2, len(self.N_RUNS_1B), figsize=(13, 6.6), sharex=True,
                                 sharey="row", constrained_layout=True)
        for n_runs, top, bottom in zip(self.N_RUNS_1B, *axes):
            provider = toy.emulator(toy.even_design(n_runs))
            em = provider.emulator
            f = np.array([em.mean(t)[j] for t in toy.t_test])
            g = np.array([provider.gradient(toy.x, t)[j, 0] for t in toy.t_test])
            sd = np.array([provider.gradient_sd(toy.x, t)[j, 0] for t in toy.t_test])

            top.plot(self.t, exact_f, color=COLOR_EXACT, lw=6, alpha=0.18, label="exact")
            top.plot(self.t, f, color=COLOR_GP, lw=1.8, label="GP emulator")
            top.plot(em.T[:, 0], em.F[:, j], "o", color=COLOR_TEXT, ms=8, mec="white",
                     mew=1.5, label="model runs", zorder=4)
            top.set_title(f"{n_runs} runs", fontsize=11, color=COLOR_TEXT)

            bottom.fill_between(self.t, g - 2 * sd, g + 2 * sd, color=COLOR_GP, alpha=0.15,
                                lw=0, label="GP error bar (± 2 sd)")
            bottom.plot(self.t, toy.G_exact[:, j], color=COLOR_EXACT, lw=6, alpha=0.18)
            bottom.plot(self.t, g, color=COLOR_GP, lw=1.8)
            bottom.set_xlabel("t")
        axes[1, 0].set_ylim(-4.5, 4.5)
        axes[0, 0].set_ylabel("output f(x = 2, t)")
        axes[1, 0].set_ylabel("gradient ∂f/∂t at x = 2")
        for ax in axes.flat:
            self._style(ax)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        band, band_label = axes[1, 0].get_legend_handles_labels()
        fig.legend(handles + band, labels + band_label, loc="outside lower center",
                   ncol=4, fontsize=9, frameon=False)
        fig.suptitle("Step 1b - The GP learns the output from the runs; "
                     "its slope is the gradient", fontsize=12, color=COLOR_TEXT)
        return fig

    def error_against_step(self) -> Figure:
        """Relative error against the finite-difference step, one panel per noise level."""
        toy = self.toy
        fig, axes = plt.subplots(1, len(self.NOISE_SDS), figsize=(13, 4.4), sharex=True,
                                 sharey=True, constrained_layout=True)
        print("\nBest finite-difference step for each noise level (fraction of the range):")
        for ax, sd in zip(axes, self.NOISE_SDS):
            for build, color, name in ((toy.forward, COLOR_FORWARD, "forward difference"),
                                       (toy.central, COLOR_CENTRAL, "central difference")):
                errors = np.array([toy.relative_error(build(h, sd)) for h in self.STEPS])
                ax.loglog(self.STEPS, errors, color=color, lw=2, label=name)
                b = int(np.argmin(errors))
                if sd > 0:              # without noise, smaller is simply better
                    ax.plot(self.STEPS[b], errors[b], "o", color=color, ms=8, mec="white",
                            mew=1.5, zorder=4)
                    print(f"  noise {sd:<7g} {name:20s} step {self.STEPS[b]:.1e}"
                          f"   error {errors[b]:.2%}")
            gp = toy.relative_error(toy.emulator(toy.even_design(12), sd))
            ax.axhline(gp, color=COLOR_GP, lw=2, label="GP emulator, 12 runs (no step to choose)")
            print(f"  noise {sd:<7g} {'GP emulator, 12 runs':20s}  {'':12s}   error {gp:.2%}")
            ax.axhline(1, color=COLOR_MUTED, lw=1.2, ls="--")
            ax.set_title(self._noise_title(sd), fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("step h, as a fraction of the range of t")
            self._style(ax)
        axes[0].set_ylim(1e-6, 1e3)
        axes[0].annotate("error as large as the gradient itself", (self.STEPS[0], 1),
                         xytext=(0, 4), textcoords="offset points", fontsize=8.5,
                         color=COLOR_MUTED)
        axes[0].set_ylabel("relative error of the gradient")
        fig.legend(*axes[-1].get_legend_handles_labels(), loc="outside lower center",
                   ncol=3, fontsize=9, frameon=False)
        fig.suptitle("Step 1c - With solver noise, a finite-difference step can be too small "
                     "as well as too large (dot: best step)", fontsize=12, color=COLOR_TEXT)
        return fig

    def error_against_runs(self) -> Figure:
        """Relative error of the GP against the number of runs.

        BO does not place its runs on an even grid, so besides the even design
        we try N_RANDOM random ones: the band covers the middle 80% of them.
        """
        toy = self.toy
        fig, axes = plt.subplots(1, len(self.NOISE_SDS), figsize=(13, 4.4), sharex=True,
                                 sharey=True, constrained_layout=True)
        print("\nGP error against the number of runs (even design | random: median, worst 10%):")
        for ax, sd in zip(axes, self.NOISE_SDS):
            even = [toy.relative_error(toy.emulator(toy.even_design(n), sd))
                    for n in self.N_RUNS_1D]
            rand = np.array([[toy.relative_error(toy.emulator(toy.random_design(n, s), sd))
                              for s in range(self.N_RANDOM)] for n in self.N_RUNS_1D])
            low, mid, high = np.quantile(rand, [0.1, 0.5, 0.9], axis=1)
            ax.fill_between(self.N_RUNS_1D, low, high, color=COLOR_GP, alpha=0.15, lw=0,
                            label="GP, random runs (middle 80%)")
            ax.semilogy(self.N_RUNS_1D, mid, color=COLOR_GP, lw=2, ls="--",
                        label="GP, random runs (median)")
            ax.semilogy(self.N_RUNS_1D, even, "o-", color=COLOR_GP, lw=2, ms=7, mec="white",
                        label="GP, evenly spaced runs")
            for build, color, name in (
                    (toy.forward, COLOR_FORWARD, "forward difference, 1% step: 1 extra run per t"),
                    (toy.central, COLOR_CENTRAL, "central difference, 1% step: 2 extra runs per t"),
            ):
                ax.axhline(toy.relative_error(build(self.REL_STEP, sd)), color=color, lw=1.5,
                           label=name)
            ax.set_title(self._noise_title(sd), fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("model runs given to the GP, in total")
            self._style(ax)
            for n, e, m, h in zip(self.N_RUNS_1D, even, mid, high):
                print(f"  noise {sd:<7g} {n:3d} runs   {e:9.3%} | {m:9.3%} {h:9.3%}")
        axes[0].set_ylabel("relative error of the gradient")
        fig.legend(*axes[-1].get_legend_handles_labels(), loc="outside lower center",
                   ncol=3, fontsize=9, frameon=False)
        fig.suptitle("Step 1d - The GP needs enough runs, and well-spread runs "
                     "count for much more than random ones", fontsize=12, color=COLOR_TEXT)
        return fig

    # ---- run ----------------------------------------------------------------------
    def _print_costs(self, n_candidates: int = 20) -> None:
        """The bill for a calibration that visits n_candidates values of t.

        Every method needs the run f(., t) at each candidate. Finite
        differences add their own runs; the emulator learns from the
        candidates' runs and adds none.
        """
        toy = self.toy
        print(f"Gradient at {n_candidates} candidates t: total model runs (f itself included), "
              "error over Θ")
        for name, build in (("forward difference, 1% step", toy.forward),
                            ("central difference, 1% step", toy.central)):
            provider = build(self.REL_STEP)
            provider.simulator = counter = RunCounter(provider.simulator)
            for t in toy.random_design(n_candidates, seed=0):
                counter.f(toy.x, t)
                provider.gradient(toy.x, t)
            runs = counter.runs
            print(f"  {name:42s} runs {runs:3d}   error {toy.relative_error(provider):8.3%}")
        for name, design in (("GP emulator, candidates evenly spaced",
                              toy.even_design(n_candidates)),
                             ("GP emulator, candidates at random",
                              toy.random_design(n_candidates, seed=0))):
            print(f"  {name:42s} runs {len(design):3d}   "
                  f"error {toy.relative_error(toy.emulator(design)):8.3%}")

    def run(self) -> None:
        """Print the numbers and save the figures of step 1."""
        print("=" * 78 + "\nSTEP 1 - Numerical gradients against the analytic one\n" + "=" * 78)
        self._print_costs()
        for figure, name in ((self.gradients_and_errors, "step1a_gradients"),
                             (self.emulator_learning, "step1b_emulator"),
                             (self.error_against_step, "step1c_step_size"),
                             (self.error_against_runs, "step1d_number_of_runs")):
            figure().savefig(FIGURE_DIR / f"{name}.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step1(Section32GradientToy()).run()
    plt.show()


if __name__ == "__main__":
    main()
