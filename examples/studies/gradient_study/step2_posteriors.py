"""
Step 2 - Does an estimated gradient change the calibration?
===========================================================

Step 1 measured the error of the gradient. What we care about is the posterior
of the parameter, pi(t | Y). Here every gradient is plugged into the SAME
orthogonal prior, and the posteriors are compared with the exact-gradient one.
Kennedy & O'Hagan (no orthogonality, no gradient) is the reference to beat.

Only the gradient changes. The output f(., t) in the likelihood is the true
one, as in a BO loop where the model is run at every candidate t.

Figures:
    step2a  posteriors with good numerical gradients, and K&O'H
    step2b  posteriors with bad ones: three ways to get it wrong
    step2c  the mechanism: where on Theta a gradient error hurts, and why
    step2d  posterior error against gradient error, for many settings

How a gradient error enters
---------------------------
For a candidate t, let e = Y - f(., t) be the residual. The orthogonal prior
allows no bias along the gradient g, so the part of e along g can only be
explained by observation noise. That part is penalised heavily, by 1 / noise
variance (orthogonal_gp_regression.md, section 6.1).

A wrong LENGTH of g changes nothing: only its direction defines "along g".
A wrong DIRECTION, by a small angle a, sends a piece of the residual to the
wrong side of that split. The size of the piece is about

        leak  =  |e| * sin(a).

If the leak is much smaller than the noise sd, nobody notices. So the same
gradient error is harmless where the model fits well (small |e|: near the best
parameter) and harmful where it fits badly (large |e|).

Consequence: treatments of sigma^2 that tolerate large biases (log-uniform,
profile) leave more probability on badly fitting t, and so need a more
accurate gradient. Compare the three blocks of the printed table.

How two posteriors are compared
-------------------------------
"Misplaced probability" (total variation distance): how much probability must
be moved to turn one posterior into the other. 0 = identical, 1 = no overlap.

Run with:   uv run --group examples python examples/studies/gradient_study/step2_posteriors.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from gradient_core import GradientProvider
from section32_toy import (
    COLOR_CENTRAL,
    COLOR_EXACT,
    COLOR_FORWARD,
    COLOR_GP,
    COLOR_GRID,
    COLOR_KOH,
    COLOR_MUTED,
    COLOR_TEXT,
    FIGURE_DIR,
    Section32GradientToy,
)

# section32_toy makes unified_formulation/ importable, so it must come first
from section32_core import (  # isort: skip
    InverseGammaSigma2,
    LogUniformSigma2,
    ParameterPosterior,
    ProfileSigma2,
    Sigma2Treatment,
)


def misplaced_probability(a: ParameterPosterior, b: ParameterPosterior) -> float:
    """Total variation distance: 1/2 integral |pi_a(t) - pi_b(t)| dt."""
    return float(0.5 * np.trapezoid(np.abs(a.density - b.density), a.t))


class Step2:
    """Step 2: the posterior of t under each gradient."""

    #: Step 5 of unified_formulation compares three ways to handle sigma^2.
    #: The figures use the first; the printed table shows all of them.
    TREATMENTS = (InverseGammaSigma2(), LogUniformSigma2(), ProfileSigma2())
    OBSERVATION_NOISES = (0.05, 0.01)      # 0.05 is the value used so far

    def __init__(self, toy: Section32GradientToy):
        self.toy = toy
        self.treatment: Sigma2Treatment = self.TREATMENTS[0]
        self.theta = toy.example.thetas[toy.example.loss_2.name]
        self.exact = toy.posterior(toy.exact, self.treatment)
        self.good: list[tuple[str, str, GradientProvider | None]] = [
            ("Forward difference, 1% step", COLOR_FORWARD, toy.forward(0.01)),
            ("Central difference, 1% step", COLOR_CENTRAL, toy.central(0.01)),
            ("GP emulator, 10 runs", COLOR_GP, toy.emulator(toy.even_design(10))),
            ("K&O'H (no gradient)", COLOR_KOH, None),
        ]
        self.bad: list[tuple[str, str, GradientProvider | None]] = [
            ("Forward difference, step too large (10%)", COLOR_FORWARD, toy.forward(0.1)),
            ("Central difference, step too small (0.1%)\nfor solver noise 0.01", COLOR_CENTRAL,
             toy.central(0.001, noise_sd=0.01)),
            ("GP emulator, too few runs (6)", COLOR_GP, toy.emulator(toy.even_design(6))),
        ]

    # ---- helpers --------------------------------------------------------------
    @staticmethod
    def _style(ax: Axes) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=COLOR_GRID, lw=0.8)
        ax.set_axisbelow(True)

    def _near_theta(self, post: ParameterPosterior, radius: float = 0.4) -> float:
        """Posterior probability of the peak at theta: P(|t - theta| < radius)."""
        inside = np.abs(post.t - self.theta) < radius
        return float(np.trapezoid(post.density[inside], post.t[inside]))

    def _compare(self, ax: Axes, title: str, color: str, provider) -> None:
        """One posterior drawn over the exact-gradient one."""
        post = self.toy.posterior(provider, self.treatment)
        ax.fill_between(self.exact.t, self.exact.density, color=COLOR_EXACT, alpha=0.18, lw=0,
                        label="exact gradient")
        ax.plot(post.t, post.density, color=color, lw=1.8, label="this gradient"
                if provider is not None else "K&O'H")
        ax.axvline(self.theta, color=COLOR_MUTED, lw=1.2, ls="--", zorder=1,
                   label=f"best parameter θ = {self.theta:.3f}")
        ax.set_title(f"{title}\nmisplaced probability "
                     f"{misplaced_probability(post, self.exact):.1%}",
                     fontsize=10.5, color=COLOR_TEXT)
        ax.set_xlabel("t")
        ax.legend(loc="upper left", fontsize=8.5, frameon=False)
        self._style(ax)

    def leak(self, provider: GradientProvider, t_grid: np.ndarray) -> np.ndarray:
        """|e| sin(angle between the estimated and the exact gradient), for each t."""
        toy, Y = self.toy, self.toy.example.observation
        out = np.empty(len(t_grid))
        for i, t in enumerate(t_grid):
            g = toy.exact.gradient(toy.x, [t])[:, 0]
            h = provider.gradient(toy.x, np.array([t]))[:, 0]
            # what is left of h after removing its part along g
            off = h - g * (g @ h) / (g @ g)
            out[i] = np.linalg.norm(Y - toy.simulator.f(toy.x, t)) * (
                np.linalg.norm(off) / np.linalg.norm(h))
        return out

    # ---- figures ----------------------------------------------------------------
    def good_gradients(self) -> Figure:
        """The three estimates at sensible settings, and K&O'H."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), sharex=True, sharey=True,
                                 constrained_layout=True)
        for ax, choice in zip(axes.flat, self.good):
            self._compare(ax, *choice)
        for ax in axes[0]:
            ax.set_xlabel("")
        for ax in axes[:, 0]:
            ax.set_ylabel("π(t | Y)")
        axes[0, 0].set_ylim(bottom=0)
        fig.suptitle("Step 2a - With a decent numerical gradient the posterior "
                     "barely changes; without orthogonality it does\n"
                     f"({self.treatment.label})", fontsize=12, color=COLOR_TEXT)
        return fig

    def bad_gradients(self) -> Figure:
        """One typical mistake per method."""
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharex=True, sharey=True,
                                 constrained_layout=True)
        for ax, choice in zip(axes, self.bad):
            self._compare(ax, *choice)
        axes[0].set_ylabel("π(t | Y)")
        axes[0].set_ylim(bottom=0)
        fig.suptitle("Step 2b - Three ways to get the gradient, and then the posterior, wrong\n"
                     f"({self.treatment.label})",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    def mechanism(self) -> Figure:
        """Top: the leak over Theta for each method, against the noise sd.
        Bottom: where the exact posterior has its probability, for two sigma^2 treatments."""
        toy, noise = self.toy, self.toy.example.NOISE_SD
        t = toy.t_test[:, 0]
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                          constrained_layout=True, height_ratios=(1.3, 1))
        for title, color, provider in self.good[:3]:
            top.semilogy(t, self.leak(provider, t), color=color, lw=1.8, label=title)
        top.axhline(noise, color=COLOR_MUTED, lw=1.5, ls="--",
                    label=f"observation noise sd = {noise:g}")
        top.set_ylim(1e-6, 30)
        top.set_ylabel("leak = |residual| × sin(angle error)")
        top.set_title("The gradient error does harm where the leak gets close to the noise",
                      fontsize=11, color=COLOR_TEXT)
        top.legend(loc="upper center", ncol=2, fontsize=9, frameon=False)

        for tr, ls in zip(self.TREATMENTS[:2], ("-", ":")):
            post = toy.posterior(toy.exact, tr)
            bottom.plot(post.t, post.density, color=COLOR_EXACT, lw=1.6, ls=ls, label=tr.label)
        bottom.set_ylim(bottom=0)
        bottom.set_xlabel("t")
        bottom.set_ylabel("π(t | Y), exact gradient")
        bottom.set_title("Where the probability is: the more on poorly fitting t, "
                         "the more a gradient error matters", fontsize=11, color=COLOR_TEXT)
        bottom.legend(loc="upper left", fontsize=8.5, frameon=False)
        for ax in (top, bottom):
            self._style(ax)
        fig.suptitle("Step 2c - The peak at θ is robust because the model fits well there",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    def posterior_error_against_gradient_error(self) -> Figure:
        """One dot per setting of each method; one panel per observation noise."""
        toy = self.toy
        settings = (
            [("forward difference, step 0.03% to 20%", COLOR_FORWARD, "o", toy.forward(h))
             for h in np.logspace(-3.5, np.log10(0.2), 9)]
            + [("central difference, step 0.3% to 20%", COLOR_CENTRAL, "s", toy.central(h))
               for h in np.logspace(-2.5, np.log10(0.2), 9)]
            + [("GP emulator, 6 to 20 runs, random", COLOR_GP, "^",
                toy.emulator(toy.random_design(n, seed)))
               for n in (6, 8, 10, 15, 20) for seed in range(3)])
        gradient_error = np.array([toy.relative_error(s[3]) for s in settings])

        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True,
                                 constrained_layout=True)
        print("\nPosterior error against gradient error (all methods pooled):")
        for ax, sd in zip(axes, self.OBSERVATION_NOISES):
            ex = toy.with_observation_noise(sd)
            exact = toy.posterior(toy.exact, self.treatment, example=ex)
            misplaced = np.array([misplaced_probability(
                toy.posterior(s[3], self.treatment, example=ex), exact) for s in settings])
            koh = misplaced_probability(toy.posterior(None, self.treatment, example=ex), exact)
            seen = set()
            for (name, color, marker, _), g, m in zip(settings, gradient_error, misplaced):
                ax.loglog(g, m, marker, color=color, ms=8, mec="white", mew=1,
                          label=None if name in seen else name)
                seen.add(name)
            ax.axhline(koh, color=COLOR_KOH, lw=1.5, ls="--",
                       label="K&O'H (no gradient)")
            ax.set_title(f"observation noise sd = {sd:g}", fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("relative error of the gradient (step 1)")
            self._style(ax)
            for low, high in ((0, 0.01), (0.01, 0.1), (0.1, np.inf)):
                m = misplaced[(gradient_error > low) & (gradient_error <= high)]
                print(f"  obs. noise {sd:<5g} gradient error {low:4.0%} to "
                      f"{high:4.0%}: misplaced {m.min():6.1%} to {m.max():6.1%}"
                      f"   (K&O'H {koh:.1%})")
        axes[0].set_ylabel("misplaced probability")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
                   ncol=4, fontsize=9, frameon=False)
        fig.suptitle("Step 2d - The more accurate the measurements, the more accurate "
                     f"the gradient has to be\n({self.treatment.label})", fontsize=12,
                     color=COLOR_TEXT)
        return fig

    # ---- run ----------------------------------------------------------------------
    def _print_table(self) -> None:
        toy = self.toy
        print(f"theta = {self.theta:.3f}.  P(peak) = posterior probability within 0.4 of theta.")
        for tr in self.TREATMENTS:
            exact = toy.posterior(toy.exact, tr)
            print(f"\n  sigma^2: {tr.label}")
            print(f"    {'gradient':44s} {'misplaced':>9} {'P(peak)':>8} {'mean':>7} {'sd':>6}")
            for title, _, provider in [("exact", "", toy.exact), *self.good, *self.bad]:
                post = toy.posterior(provider, tr)
                print(f"    {title.splitlines()[0]:44s} {misplaced_probability(post, exact):9.1%} "
                      f"{self._near_theta(post):8.3f} {post.mean():+7.3f} {post.sd():6.3f}")

    def run(self) -> None:
        """Print the numbers and save the figures of step 2."""
        print("\n" + "=" * 78 + "\nSTEP 2 - The posterior of t under each gradient\n" + "=" * 78)
        self._print_table()
        for figure, name in ((self.good_gradients, "step2a_good_gradients"),
                             (self.bad_gradients, "step2b_bad_gradients"),
                             (self.mechanism, "step2c_mechanism"),
                             (self.posterior_error_against_gradient_error,
                              "step2d_posterior_error")):
            figure().savefig(FIGURE_DIR / f"{name}.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step2(Section32GradientToy()).run()
    plt.show()


if __name__ == "__main__":
    main()
