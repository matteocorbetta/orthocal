"""
Step 3 - Unknown hyperparameters AND an estimated gradient
==========================================================

Steps 1 and 2 used the exact gradient. In practice it comes from an emulator fitted to
the model runs, and it has errors. gradient_study/ showed that these errors hurt when
the bias is smooth, because some constraints are then faint; and it assumed that we
knew how smooth. Here we know neither.

Two problems, both with 8 parameters unless noted:

    A  the bias is drawn from the prior, so the true hyperparameters are known
    B  the problem of gradient_study/: a fixed bias curve, with and without redundant
       parameters. There the lengthscale was set by hand to 0.05 or to 0.1

and three ways to impose the constraints with an estimated gradient:

    impose all         as if the gradient were exact
    soft constraint    impose each one only as well as it is known
    drop diagnosed     leave out the redundant directions (the choice of gradient_study/)

and three ways to treat the hyperparameters:

    fixed              at their true values (A), or at the values set by hand (B)
    averaged           over all lengthscales, sds and noises (step 2)
    trusted only       averaged, but only over the lengthscales with eta <= 1

Figures:
    step3a  eta against the lengthscale, and which lengthscales the data find plausible
    step3b  A: what the gradient error costs, hyperparameters known or averaged
    step3c  B: the same, with redundant parameters
    step3d  the untrusted share as a warning light

What to look for
----------------
* 3a, top: eta is a curve, not a number. It rises by orders of magnitude with the
  lengthscale. The sd of the bias cancels in it, and the noise does not enter. For long
  lengthscales the GP says eta is too small, by up to 100 times, but it crosses 1 at the
  right place, and that is all we use.
* 3a, bottom right: when the bias is smooth, the estimated gradient moves the probability
  away from the long lengthscales. There the constraints are mostly error, they
  explain the data worse, and the likelihood notices.
* 3b: so for a smooth bias (0.2) averaging HELPS, even compared with knowing the true
  hyperparameters: whoever knows the true lengthscale is stuck with bad constraints. For
  a rougher bias (0.1) it costs a little: some probability goes to longer
  lengthscales, where the constraints are bad.
* 3b: averaging only over the lengthscales with eta <= 1 is good in both cases.
  With 12 data sets the medians still move, so here they are for 40 other data sets
  (8 parameters, 160 runs, impose all, misplaced probability):

      true lengthscale     fixed     averaged     trusted only
            0.1              1%          7%            4%
            0.2             72%         14%            5%

* 3b, 3c: the soft constraint is the best one when the bias really comes from the prior
  and nothing is redundant, and one of the worst with redundant parameters and averaging.
  Dropping the diagnosed directions and imposing the rest is the safer choice.
* 3c: a correction to gradient_study/. The "smooth" prior there (lengthscale 0.1) is one
  that the data reject: the best lengthscale is 0.05, and its log-likelihood is about 16
  units higher (printed below). Part of the damage reported there for the smooth prior
  came from fixing a wrong lengthscale. Averaging avoids it.
* 3d: the untrusted share is a useful warning with 160 runs, and useless with few runs.
  Then the gradient is wrong in ways that this number does not see.
* The noise is unknown in every average here, and measuring it is still not a requirement.

How it is scored
----------------
Misplaced probability (half the sum of the differences between two posteriors), against
the posterior with the EXACT gradient and the same treatment of the hyperparameters. So it
measures the gradient error only.

CAVEATS. The model output is exact, only the gradient is estimated. The runs are clustered
around the true theta. Lengthscales stop at 0.3: beyond, with 8 parameters, the arithmetic
is not reliable (see HyperparameterRange). Few data sets for each case: enough to see large
differences, not enough to check how often the true theta is in the 90% region.

Run with (one line):
    uv run --group examples python
        examples/studies/bias_hyperparameter_estimation/step3_estimated_gradient.py
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy.stats import multivariate_t

from bias_likelihood import (
    MANY_PARAMETERS,
    BiasHyperparameters,
    BiasLikelihood,
    LikelihoodAtT,
    MaximumLikelihood,
)
from bias_toy import BiasToy
from gradient_trust import TrustReport, lengthscale_probability
from hyperparameter_treatment import AverageOver

from constraint_regularizer import (  # isort: skip
    ConstraintRegularizer,
    DropRedundant,
    EigenvalueTruncation,
    HardConstraint,
    SoftConstraint,
)
from gradient_core import GPEmulatorGradient, GradientProvider, NoisySimulator  # isort: skip
from multi_parameter_toy import GradientCorrelation  # isort: skip
from section32_toy import (  # isort: skip
    COLOR_EXACT,
    COLOR_FORWARD,
    COLOR_GP,
    COLOR_GRID,
    COLOR_TEXT,
)
from step7_regularization import Case  # isort: skip

FIGURE_DIR = Path(__file__).resolve().parent / "figures"

#: the colours of gradient_study/, step 7
COLORS = {HardConstraint.name: COLOR_FORWARD, SoftConstraint.name: "#c98a00",
          DropRedundant.name: COLOR_GP}
MARKERS = {"fixed": "o", "averaged": "o", "trusted only": "D"}
KNOWN, AVERAGED, TRUSTED = "fixed", "averaged", "trusted only"
#: what is compared
COLUMNS = ((HardConstraint.name, KNOWN), (HardConstraint.name, AVERAGED),
           (HardConstraint.name, TRUSTED),
           (SoftConstraint.name, KNOWN), (SoftConstraint.name, AVERAGED),
           (DropRedundant.name, KNOWN), (DropRedundant.name, AVERAGED),
           (DropRedundant.name, TRUSTED))


@dataclass(frozen=True)
class Evaluation:
    """log p(Y | t, psi) at every sample of t."""

    fixed: np.ndarray           # at one given psi, shape (T,)
    surface: np.ndarray         # on the grid MANY_PARAMETERS, shape (T, *size)

    def averaged(self, keep: np.ndarray | None = None) -> np.ndarray:
        """J(t), averaged over psi. keep: the lengthscales that take part."""
        return AverageOver(MANY_PARAMETERS, keep).log_average(self.surface)

    def J(self) -> dict[str, np.ndarray]:
        return {KNOWN: self.fixed, AVERAGED: self.averaged()}


class SampledPosterior:
    """Posteriors of t on shared samples, drawn from q (needed for 8 parameters).

    likelihood(t, provider, regularizer) gives the LikelihoodAtT at t.
    """

    def __init__(self, samples: np.ndarray, log_q: np.ndarray,
                 likelihood: Callable[..., LikelihoodAtT]):
        self.samples, self.log_q, self.likelihood = samples, log_q, likelihood

    def evaluate(self, provider: GradientProvider, regularizer: ConstraintRegularizer,
                 fixed: BiasHyperparameters) -> Evaluation:
        """Everything that does not depend on which lengthscales we trust."""
        at_fixed, surface = [], []
        for t in self.samples:
            candidate = self.likelihood(t, provider, regularizer)
            at_fixed.append(candidate(fixed))
            surface.append(candidate.on_grid(MANY_PARAMETERS))
        return Evaluation(np.array(at_fixed), np.array(surface))

    def weights(self, J: np.ndarray) -> np.ndarray:
        log_w = J - self.log_q
        w = np.exp(log_w - log_w.max())
        return w / w.sum()

    def misplaced(self, J: np.ndarray, J_reference: np.ndarray) -> float:
        return float(0.5 * np.abs(self.weights(J) - self.weights(J_reference)).sum())


@dataclass
class ResultA:
    """One data set of problem A."""

    misplaced: dict[tuple[str, str], float]     # (regularizer, treatment)
    report: TrustReport                         # at the best t, estimated gradient
    probability_exact: np.ndarray               # of the lengthscales, with the exact gradient
    eta_actual: np.ndarray                      # from the true gradient error


@dataclass(frozen=True)
class ProblemA:
    """The bias is a draw from the prior."""

    p: int
    lengthscale: float
    runs: int

    @property
    def name(self) -> str:
        return f"{self.p} parameters, {self.runs} runs\nbias lengthscale {self.lengthscale}"

    @property
    def truth(self) -> BiasHyperparameters:
        return BiasHyperparameters(0.3, self.lengthscale, 0.1)

    def solve(self, seed: int) -> ResultA:
        toy = BiasToy(33, p=self.p)
        Y = toy.draw(self.truth, 5000 + seed)
        simulator = NoisySimulator(toy.toy.clean, 1e-3)
        gp = GPEmulatorGradient.from_runs(simulator, toy.x,
                                          toy.toy.clustered_runs(toy.theta, self.runs, seed))

        def likelihood(t, provider, regularizer):
            return toy.setup.at(Y - toy.model(t), provider.gradient(toy.x, t), regularizer,
                                lambda A: provider.expected_error(toy.x, A, t))

        posterior = SampledPosterior(*self._samples(toy, Y, seed), likelihood)
        hard, soft = HardConstraint(), SoftConstraint()
        exact = posterior.evaluate(toy.toy.exact, hard, self.truth).J()
        imposed = {r: posterior.evaluate(gp, r, self.truth) for r in (hard, soft)}
        J = {(r.name, how): v for r, e in imposed.items() for how, v in e.J().items()}
        # the best t we would have found, and what eta says there
        best = posterior.samples[np.argmax(J[hard.name, AVERAGED])]
        at_best = likelihood(best, gp, hard)
        report = TrustReport.of(at_best, MANY_PARAMETERS)
        J[hard.name, TRUSTED] = imposed[hard].averaged(report.trusted)
        exact[TRUSTED] = exact[AVERAGED]                    # the reference uses all of them
        error = gp.gradient(toy.x, best) - toy.gradient(best)
        actual = toy.setup.at(at_best.residual, toy.gradient(best),
                              gradient_error=lambda A: error.T @ A @ error)
        return ResultA(
            {(name, how): posterior.misplaced(v, exact[how]) for (name, how), v in J.items()},
            report,
            lengthscale_probability(toy.likelihood(Y, best, True), MANY_PARAMETERS),
            np.array([actual.constraints(float(v)).eta for v in MANY_PARAMETERS.axes[1]]))

    def _samples(self, toy: BiasToy, Y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Half around the orthogonal posterior, half around K&O'H's, both made wider."""
        rng = np.random.default_rng(seed)
        G = toy.gradient(toy.theta)
        G_X = np.array([np.interp(toy.X, toy.x, g) for g in G.T]).T
        e, parts = Y - toy.model(toy.theta), []
        for orthogonal, wider in ((True, 2.0), (False, 1.3)):
            K = (self.truth.sd**2 * toy.likelihood(Y, toy.theta, orthogonal).shape(self.lengthscale)
                 + self.truth.noise_sd**2 * np.eye(len(Y)))
            cov = np.linalg.inv(G_X.T @ np.linalg.solve(K, G_X))
            mean = toy.theta + cov @ G_X.T @ np.linalg.solve(K, e)
            parts.append(multivariate_t(mean, wider * cov, df=6, seed=rng))
        n = 100 + 60 * self.p
        T = np.vstack([q.rvs(n) for q in parts])
        T = T[np.all(np.abs(T) <= 1, axis=1)]
        return T, np.log(sum(q.pdf(T) for q in parts))


@dataclass(frozen=True)
class ProblemB:
    """The problem of gradient_study/, step 7."""

    name: str
    runs: int
    assumed: float                      # the lengthscale set by hand

    CORRELATIONS = {"Independent": GradientCorrelation.independent(8),
                    "Pair, ρ = 0.95": GradientCorrelation.pair(8, 0.95),
                    "Hidden triple": GradientCorrelation.hidden_triple(8)}

    def solve(self, seed: int) -> dict[tuple[str, str], float]:
        """Misplaced probability, for every way to impose the constraints."""
        case = Case(self.name, self.CORRELATIONS[self.name], self.assumed)
        pb, comparison = case.problem, case.comparison
        gp = case.emulator(self.runs, seed)
        setup = BiasLikelihood(pb.X, pb.xi, pb.w)

        def likelihood(t, provider, regularizer):
            return setup.at(pb.Y - pb.toy.clean.f(pb.X, t), provider.gradient(pb.xi, t),
                            regularizer, lambda A: provider.expected_error(pb.xi, A, t))

        chosen = np.random.default_rng(seed).choice(len(comparison.samples), 700, replace=False)
        chosen = chosen[[pb.toy.box.contains(t) for t in comparison.samples[chosen]]]
        posterior = SampledPosterior(comparison.samples[chosen], comparison._log_q[chosen],
                                     likelihood)
        assumed = BiasHyperparameters(pb.BIAS_SD, self.assumed, pb.NOISE_SD)
        # 1e-12: with the exact gradient, skip a constraint only if it is 0 = 0
        exact = posterior.evaluate(pb.toy.exact, EigenvalueTruncation(1e-12), assumed).J()
        out = {}
        exact[TRUSTED] = exact[AVERAGED]
        for regularizer in (HardConstraint(), SoftConstraint(), case.diagnose(gp, seed)):
            try:
                imposed = posterior.evaluate(gp, regularizer, assumed)
            except np.linalg.LinAlgError:       # K not positive: these constraints cannot hold
                continue
            J = imposed.J()
            if isinstance(regularizer, DropRedundant):
                best = posterior.samples[np.argmax(J[AVERAGED])]
                keep = TrustReport.of(likelihood(best, gp, regularizer), MANY_PARAMETERS).trusted
                J[TRUSTED] = imposed.averaged(keep)
            out |= {(regularizer.name, how): posterior.misplaced(J[how], exact[how])
                    for how in J}
        return out


def solve(problem: ProblemA | ProblemB, seed: int):
    """One data set, in another process."""
    return problem.solve(seed)


class Step3:
    """Step 3: estimated gradients with unknown hyperparameters."""

    A = (ProblemA(4, 0.2, 20), ProblemA(8, 0.1, 60), ProblemA(8, 0.1, 160), ProblemA(8, 0.2, 160))
    B = tuple(ProblemB(name, runs, 0.05) for name in ProblemB.CORRELATIONS for runs in (80, 160)
              ) + (ProblemB("Independent", 160, 0.1),)
    DATA_SETS, SEEDS_B = 12, range(3)       # A: for each case, all different
    WORKERS = 6

    def __init__(self):
        self.a: dict[ProblemA, list[ResultA]] = {}
        self.b: dict[ProblemB, list[dict]] = {}

    @staticmethod
    def _style(ax: Axes) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=COLOR_GRID, lw=0.8)
        ax.set_axisbelow(True)

    def _compute(self) -> None:
        with ProcessPoolExecutor(self.WORKERS) as pool:
            b = {q: [pool.submit(solve, q, s) for s in self.SEEDS_B] for q in self.B}
            a = {q: [pool.submit(solve, q, self.DATA_SETS * k + s) for s in range(self.DATA_SETS)]
                 for k, q in reversed(list(enumerate(self.A)))}
            self.a = {q: [job.result() for job in a[q]] for q in self.A}
            self.b = {q: [job.result() for job in b[q]] for q in self.B}

    @staticmethod
    def _warning_points(results: list[ResultA]) -> tuple[list[float], list[float]]:
        return ([r.report.untrusted_share for r in results],
                [r.misplaced[HardConstraint.name, AVERAGED] for r in results])

    def _print(self) -> None:
        def cell(values) -> str:
            return f"{np.median(values):6.0%} ({max(values):4.0%})"

        print("\n  What the gradient error costs: misplaced probability, median (worst)")
        print(f"\n  {'':50s}" + "".join(f"{name:>{w}s}" for name, w in zip(COLORS, (42, 28, 42))))
        print(f"  {'':50s}" + "".join(f"{how:>14s}" for _, how in COLUMNS))
        rows = [(f"A  {q.name.replace(chr(10), ', ')}", [r.misplaced for r in results])
                for q, results in self.a.items()]
        rows += [(f"B  {q.name}, {q.runs} runs, by hand {q.assumed}", results)
                 for q, results in self.b.items()]
        for name, results in rows:
            print(f"  {name:50s}" + "".join(
                f"{cell([r[c] for r in results if c in r]) if c in results[0] else '':>14s}"
                for c in COLUMNS))

        pb = Case("", ProblemB.CORRELATIONS["Independent"], 0.1).problem
        at_theta = BiasLikelihood(pb.X, pb.xi, pb.w).at(
            pb.Y - pb.toy.clean.f(pb.X, pb.theta), pb.toy.exact.gradient(pb.xi, pb.theta))
        best = MaximumLikelihood(MANY_PARAMETERS).fit(at_theta)
        print(f"\n  B: the best lengthscale is {best.psi.lengthscale:.3f} (log-likelihood "
              f"{best.log_likelihood:.1f}). Set by hand: " + ", ".join(
                  f"{v} ({at_theta(BiasHyperparameters(0.3, v, 0.1)):.1f})" for v in (0.05, 0.1)))

        print("\n  A: untrusted share, and misplaced probability (impose all, averaged)")
        for label, wanted in (("few runs", lambda q: q.runs < 160),
                              ("160 runs", lambda q: q.runs == 160)):
            share, cost = (np.concatenate(v) for v in zip(
                *(self._warning_points(r) for q, r in self.a.items() if wanted(q))))
            for low, high in ((0, 0.5), (0.5, 1.01)):
                chosen = (share >= low) & (share < high)
                print(f"    {label}, share {low:.1f} to {min(high, 1):.1f}: {chosen.sum():3d} data "
                      f"sets, misplaced {cell(cost[chosen])}")

    # ---- figures ----------------------------------------------------------------
    def eta_curves(self) -> Figure:
        """eta and the plausible lengthscales, for a rough and a smooth bias."""
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), sharex=True, sharey="row",
                                 constrained_layout=True)
        for problem, (top, bottom) in zip(self.A[2:], axes.T):
            results = self.a[problem]
            x = results[0].report.lengthscales
            for values, ls, label in (([r.report.eta for r in results], "-", "expected by the GP"),
                                      ([r.eta_actual for r in results], "--", "actual")):
                top.plot(x, np.median(values, axis=0), color=COLOR_FORWARD, lw=2, ls=ls,
                         label=f"η, {label}")
            top.axhline(1, color=COLOR_TEXT, lw=1.2, ls=":", label="error as large as constraint")
            for values, color, label in (
                    ([r.probability_exact for r in results], COLOR_EXACT,
                     "with the exact gradient"),
                    ([r.report.probability for r in results], COLOR_GP,
                     "with the estimated gradient")):
                bottom.plot(x, np.mean(values, axis=0), color=color, lw=2, marker="o", ms=6,
                            mec="white", label=label)
            for ax in (top, bottom):
                ax.axvline(problem.lengthscale, color=COLOR_TEXT, lw=1, ls="-.",
                           label="true lengthscale")
                ax.set_xscale("log")
                self._style(ax)
            top.set_yscale("log")
            top.set_title(f"True lengthscale {problem.lengthscale}", fontsize=11, color=COLOR_TEXT)
            bottom.set_xlabel("lengthscale of the bias")
            bottom.set_xticks([0.02, 0.05, 0.1, 0.2, 0.3], ["0.02", "0.05", "0.1", "0.2", "0.3"])
            bottom.minorticks_off()
        axes[0, 0].set_ylabel("η")
        axes[1, 0].set_ylabel("probability given the data")
        axes[0, 0].legend(fontsize=9, frameon=False)
        axes[1, 0].legend(fontsize=9, frameon=False)
        fig.suptitle("Step 3a - η depends on the lengthscale (top). Where it is large, an "
                     "estimated gradient\nchanges which lengthscales look plausible (bottom)  "
                     f"[8 parameters, 160 runs, {self.DATA_SETS} data sets]", fontsize=12,
                     color=COLOR_TEXT)
        return fig

    @staticmethod
    def _comparison(ax: Axes, table: dict, labels: list[str]) -> None:
        """One group for each problem. All values, and their median."""
        for k, results in enumerate(table.values()):
            columns = [c for c in COLUMNS if any(c in r for r in results)]
            step = 0.84 / len(columns)
            for m, (name, how) in enumerate(columns):
                values, color = [r[name, how] for r in results if (name, how) in r], COLORS[name]
                at = k + (m - (len(columns) - 1) / 2) * step
                ax.plot(np.full(len(values), at), values, ls="", marker=MARKERS[how], ms=7,
                        alpha=0.8, mec=color, mfc="white" if how == KNOWN else color, mew=1.5)
                ax.plot([at - 0.4 * step, at + 0.4 * step], [np.median(values)] * 2,
                        color=COLOR_TEXT, lw=2.5)
        ax.set_xticks(range(len(table)), labels, fontsize=9)
        ax.set_ylim(-0.03, 1.03)
        ax.set_ylabel("misplaced probability")
        Step3._style(ax)
        ax.grid(axis="x", visible=False)

    @staticmethod
    def _legend(fig: Figure, names: list[str], fixed: str) -> None:
        fig.legend(handles=[
            *(plt.Line2D([], [], lw=6, color=COLORS[n], label=n) for n in names),
            plt.Line2D([], [], ls="", marker=MARKERS[KNOWN], ms=8, mfc="white", mec=COLOR_TEXT,
                       mew=1.5, label=fixed),
            plt.Line2D([], [], ls="", marker=MARKERS[AVERAGED], ms=8, color=COLOR_TEXT,
                       label="averaged"),
            plt.Line2D([], [], ls="", marker=MARKERS[TRUSTED], ms=8, color=COLOR_TEXT,
                       label="averaged where η ≤ 1"),
            plt.Line2D([], [], color=COLOR_TEXT, lw=2.5, label="median")],
            loc="outside lower center", ncol=7, fontsize=9, frameon=False)

    def cost_a(self) -> Figure:
        """Problem A."""
        fig, ax = plt.subplots(figsize=(12.5, 5.6), constrained_layout=True)
        self._comparison(ax, {q: [r.misplaced for r in rs] for q, rs in self.a.items()},
                         [q.name for q in self.a])
        self._legend(fig, [HardConstraint.name, SoftConstraint.name], "true hyperparameters")
        fig.suptitle("Step 3b - What the gradient error costs when the bias comes from the prior\n"
                     f"(one point per data set, {self.DATA_SETS} data sets each)", fontsize=12,
                     color=COLOR_TEXT)
        return fig

    def cost_b(self) -> Figure:
        """Problem B."""
        fig, ax = plt.subplots(figsize=(14.5, 5.6), constrained_layout=True)
        self._comparison(ax, self.b, [
            f"{q.name}\n{q.runs} runs, by hand {q.assumed}" for q in self.b])
        self._legend(fig, list(COLORS), "set by hand")
        fig.suptitle("Step 3c - The same on the problem of gradient_study, with redundant "
                     f"parameters\n(one point per set of runs, {len(self.SEEDS_B)} sets)",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    def warning_light(self) -> Figure:
        """Untrusted share against what actually went wrong."""
        fig, ax = plt.subplots(figsize=(8, 5.6), constrained_layout=True)
        for (problem, results), color, marker in zip(
                self.a.items(), ("#666666", COLOR_FORWARD, COLOR_GP, "#f47230"), "sDo^"):
            ax.plot(*self._warning_points(results), ls="", marker=marker, ms=8, color=color,
                    mec="white", label=problem.name.replace("\n", ", "))
        ax.set_xlabel("untrusted share: probability of the lengthscales with η > 1")
        ax.set_ylabel("misplaced probability (impose all, averaged)")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(0, None)
        fig.legend(loc="outside lower center", ncol=2, fontsize=9, frameon=False)
        self._style(ax)
        fig.suptitle("Step 3d - The warning light when the lengthscale is unknown", fontsize=12,
                     color=COLOR_TEXT)
        return fig

    # ---- run ----------------------------------------------------------------------
    def run(self) -> None:
        """Print the numbers and save the figures of step 3."""
        print("\n" + "=" * 78 + "\nSTEP 3 - Unknown hyperparameters and an estimated gradient\n"
              + "=" * 78)
        self._compute()
        self._print()
        for figure, name in ((self.eta_curves, "step3a_eta_curves"),
                             (self.cost_a, "step3b_bias_from_prior"),
                             (self.cost_b, "step3c_redundant"),
                             (self.warning_light, "step3d_warning_light")):
            figure().savefig(FIGURE_DIR / f"{name}.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step3().run()
    plt.show()


if __name__ == "__main__":
    main()
