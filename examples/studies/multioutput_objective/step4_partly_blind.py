"""
Step 4 - Four parameters, partly blind outputs, nothing known
=============================================================

Step 3 had two simplifications. An output saw a direction of t well, or not at all; and the
hyperparameters were known. Now there are four parameters, each output has its own unknown
bias size, lengthscale and noise (averaged as in step 2), and blindness is a matter of
degree. Along its weak direction an output reacts with a STRENGTH between 1 (as much as
along any other) and 0 (blind). Two scenes (phase_toy.PartlyBlindScene):

    both outputs weak along t1 - t2     nobody sees that direction well
    weak in different directions        t1 - t2 for the temperature, t3 - t4 for the
                                        pressure drop: somebody always sees it

Why a faint direction is dangerous
----------------------------------
The condition along a direction v says: the bias must not look like the effect of v. If that
effect is tiny, the emulator gets its SHAPE wrong, because its error is as large as the
effect itself. We then forbid the bias to look like some random curve. The data contain a
bit of that random curve, for most t, and those t are punished for no reason.

Three things to do with the estimated conditions
------------------------------------------------
There is one condition for each direction v of t:  sum_j < g_j v, z_j > = 0, "the bias must
not look like the change of the outputs when t moves along v". We only have an estimate of
the gradient g. What do we tell the bias about a faint direction?

    impose all              "exactly 0", as if the estimate were exact. All 4 conditions
                            are used:  C = R - h H^-1 h^T.
    soft constraint         "about 0, give or take the expected error D of the estimate":
                            H + D in place of H. A dial for each direction: with a tiny
                            error it is "impose all", with a huge one it is "drop".
    drop faint directions   nothing. The rule of step 3: find the directions with almost no
                            effect on the SUM of the outputs, leave their conditions out,
                            and impose the others exactly. A switch, not a dial.

Dropping a condition does not remove or fix a parameter. t1 - t2 is still calibrated, but
the bias is free to imitate its effect, so the posterior is wide along t1 - t2. That is
honest: the data say almost nothing about it.

"Almost no effect" is a limit of 0.01 on the SQUARE of the effect. So in this toy strength
0.1 is always kept, and 0.03 always dropped.

Figures:
    step4a  what a weak direction looks like
    step4b  the warning light eta
    step4c  misplaced probability against the strength
    step4d  90% intervals along the weak direction, for 40 data sets

What to look for
----------------
* 4b, 4c, right: weak in different directions is no problem at any strength, even with
  completely blind outputs. The conclusion of step 3 survives: judge the SUM.
* 4c, orange: with a shared weak direction, "impose all" gets worse as the direction gets
  fainter. At strength 0.01 and 0 about half of the probability is misplaced, with 20 runs
  as with 40.
* 4d: and it does not look wrong. Some intervals are very short, and miss theta: only 26 of
  40 contain it. The other two ways contain it in 40 of 40. Their mistake is on the safe
  side: "we do not know t1 - t2", which is what the exact gradient says too.
* 4c, strength 0.03: no way is good, 22% to 45% misplaced. The direction is strong enough to
  matter and too faint to be estimated. But the mistakes are not equal. With 20 runs
  "impose all" contains theta 72% of the time, the other two always, with an interval about
  1.6 times too wide.
* 4c, strength 0.1: visible, but it needs runs: 25% misplaced with 20 runs, 4% with 40.
  Here the soft constraint is the worst (37% and 13%). It is too cautious.

So: keep the rule of step 3. Dropping is as good as the soft constraint or better, except at
0.03 with 40 runs (37% against 22%), and it needs no extra formula. eta alone is not
enough: at strength 0.01 with 40 runs it is 0.66, below 1, and "impose all" is 46% wrong.

How it is scored
----------------
As in step 3: the share of the posterior that is in a different place than with the exact
gradient. If both outputs are blind the reference leaves out that direction. The posterior
is computed from 300 samples of t with weights, because a grid in 4 dimensions is too large.

CAVEATS. 40 data sets for each number: a percentage of intervals is known to within about
5 points. One pair of outputs, a rough bias, theta fixed; half of the runs are near theta.
Checking an undecided direction costs up to 6 more runs, not counted. The output at each t
is the model's own, only its gradient is estimated.
Tried separately, not shown: averaging only over the hyperparameters with eta <= 1 changes
nothing (40 data sets); dropping where eta > 1 instead of where the effect is faint is
better in some cases and worse in others (8 data sets only); a smoother bias gives a
similar picture (12 data sets).

Takes about 2 minutes. Run with (one line):
    uv run --group examples python
        examples/studies/multioutput_objective/step4_partly_blind.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.stats import multivariate_t

from multi_output_core import SummedConstraint
from multi_output_trust import ConditionError, ConditionTrust, soften
from output_hyperparameters import (
    BiasHyperparameters,
    HyperparameterRange,
    OutputEvidence,
    OutputOnGrid,
    OwnSets,
)
from phase_toy import PartlyBlindScene, PhaseToy
from stacked_gradient import PerOutputEmulator
from step1_two_outputs import COLOR_GRID, COLOR_TEXT, FIGURE_DIR, OUTPUT_COLORS

from collinearity import CollinearityDiagnostic, DirectionProbe  # isort: skip
from constraint_regularizer import DropRedundant  # isort: skip

#: as in the single-output study: with several parameters no lengthscale above 0.3
RANGE = HyperparameterRange(high=BiasHyperparameters(5.0, 0.3, 2.0), size=(12, 9, 10))
AVERAGE = OwnSets(1024, sweeps=1)

EXACT = "exact gradient"
#: what we do with an estimated gradient -> colour and marker
WAYS = {"impose all": ("#f47230", "s"),
        "soft constraint": ("#257de0", "^"),
        "drop faint directions": ("#00b894", "o")}
#: directions of t, as columns: the weak one (t1 - t2), and three that everybody sees
DIRECTIONS = np.array([[1, -1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, -1]]).T / np.sqrt(2)


class ParameterSamples:
    """Values of t that cover the posterior, and their weights.

    In 4 dimensions a grid is too large. We draw ONE set of samples from a wide distribution
    around the best fit, and every posterior gives its own weights to the same samples, as
    in gradient_study/multi_parameter_calibration.py.
    """

    def __init__(self, toy: PhaseToy, Y: np.ndarray, size: int, seed: int):
        rows = np.concatenate([toy.measured + j * len(toy.x) for j in range(toy.model.q)])
        G = toy.long_gradient(toy.theta)[rows]
        e = np.concatenate(list(toy.scaled_residual(Y, toy.theta)[0].T))
        box = np.eye(len(toy.theta)) / 0.6**2       # along a blind direction: the whole box
        C = np.linalg.inv(G.T @ G / np.mean(np.square(toy.noise)) + box)
        centre = np.clip(toy.theta + np.linalg.solve(G.T @ G + 1e-2 * box, G.T @ e), -0.9, 0.9)
        parts = [multivariate_t(centre, k * C, df=6, seed=np.random.default_rng([seed, 4, k]))
                 for k in (2, 10)]
        T = np.vstack([q.rvs(20 * size) for q in parts])
        inside = np.all(np.abs(T) <= 1, axis=1)
        T = np.vstack([T[:20 * size][inside[:20 * size]][:size // 2],
                       T[20 * size:][inside[20 * size:]][:size // 2]])
        self.T, self.log_q = T, np.log(sum(q.pdf(T) for q in parts))

    def weights(self, J: np.ndarray) -> np.ndarray:
        """Normalised weights for the posterior proportional to exp(J)."""
        w = np.exp(J - self.log_q - np.max(J - self.log_q))
        return w / w.sum()


@dataclass
class Score:
    """One posterior, compared with the one that uses the exact gradient."""

    misplaced: float
    width: float                # sd along t1 - t2, relative to the exact gradient
    contains: bool              # theta inside the central 90% along t1 - t2?
    rest: float                 # largest shift along the other directions, in sd
    interval: np.ndarray        # central 90% along t1 - t2, relative to theta

    @classmethod
    def of(cls, T: np.ndarray, w: np.ndarray, exact: np.ndarray, theta: np.ndarray) -> Score:
        """T: samples of t.  w, exact: their weights under the two posteriors."""
        along = (T - theta) @ DIRECTIONS

        def mean_sd(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return v @ along, np.sqrt(v @ (along - v @ along) ** 2)

        (mean, sd), (mean0, sd0) = mean_sd(w), mean_sd(exact)
        order = np.argsort(along[:, 0])
        low, high = np.interp([0.05, 0.95], np.cumsum(w[order]) - 0.5 * w[order],
                              along[order, 0])
        return cls(float(0.5 * np.abs(w - exact).sum()), float(sd[0] / sd0[0]),
                   bool(low < 0 < high), float(np.max(np.abs(mean - mean0)[1:] / sd0[1:])),
                   np.array([low, high]))


@dataclass
class Result:
    """One data set and one set of model runs."""

    scores: dict[str, Score]
    eta: float                  # typical, over the posterior, with all conditions
    untrusted: float            # probability of the combinations with eta > 1
    dropped: int


def diagnose(toy: PhaseToy, gp: PerOutputEmulator, seed: int) -> tuple[SummedConstraint, int]:
    """Look for redundant directions near the best t, on both outputs together."""
    rng = np.random.default_rng([seed, 3])
    near = np.clip(toy.theta + 0.1 * toy.box.width * rng.standard_normal((40, len(toy.theta))),
                   toy.box.low, toy.box.high)
    rows, w = toy.clean.rows, toy.clean.w
    report = CollinearityDiagnostic(gp, rows, w, toy.box).examine(near)
    n = DirectionProbe(toy.simulator, rows, w).count_redundant(report, near[:3], 0.01)
    return SummedConstraint(DropRedundant(report, n, toy.box).kept if n else None), n


def evaluate(scene: PartlyBlindScene, n_runs: int, seed: int, n_samples: int = 300) -> Result:
    toy, one = scene.toy(), range(seed, seed + 1)
    Y = toy.measure_noisily(toy.truths(one), toy.noise, one)
    gp = toy.emulator(n_runs, seed)
    samples = ParameterSamples(toy, Y, n_samples, seed)
    grids = [RANGE] * toy.model.q
    outputs = [OutputOnGrid(toy.X, toy.measure, RANGE)] * toy.model.q

    def evidence(G: np.ndarray, t: np.ndarray) -> list[OutputEvidence]:
        e = toy.scaled_residual(Y, t)
        return [o.at(e[:, :, j], G[:, j]) for j, o in enumerate(outputs)]

    def J(evidences: list[list[OutputEvidence]], rule: SummedConstraint) -> np.ndarray:
        return np.array([AVERAGE.log_evidence(o, rule)[0] for o in evidences])

    error, everything = ConditionError(gp, grids, toy.measure), SummedConstraint()
    errors = [error.at(t) for t in samples.T]
    estimated = [evidence(gp.curves(t), t) for t in samples.T]
    rule, dropped = diagnose(toy, gp, seed)
    values = {EXACT: J([evidence(toy.scaled_gradient(t), t) for t in samples.T], scene.rule),
              "impose all": J(estimated, everything),
              "soft constraint": J([soften(o, D) for o, D in zip(estimated, errors)], everything)}
    values["drop faint directions"] = J(estimated, rule) if dropped else values["impose all"]

    best = int(np.argmax(values["impose all"]))
    light = ConditionTrust(estimated[best], errors[best], everything)
    c = AVERAGE.combinations(estimated[best], everything)
    eta, w = light.eta(c.pick)[0], np.exp(c.log_weights[0] - c.log_weights[0].max())
    order = np.argsort(eta)
    typical = eta[order][np.searchsorted(np.cumsum(w[order]), 0.5 * w.sum())]
    exact = samples.weights(values[EXACT])
    return Result({way: Score.of(samples.T, samples.weights(v), exact, toy.theta)
                   for way, v in values.items()},
                  float(typical), float(np.sum(w * (eta > 1)) / np.sum(w)), dropped)


class Step4:
    """Step 4: four parameters, a weak direction, and unknown hyperparameters."""

    RUNS = (20, 40)
    SEEDS = range(40)                   # each data set has its own set of model runs
    #: the second scene hardly depends on the strength: two values are enough
    CASES = {True: (1.0, 0.1, 0.03, 0.01, 0.0), False: (1.0, 0.1, 0.0)}
    MOVE = 0.5                          # length of the step along t1 - t2, figure 4a
    EXAMPLE = (0.01, 20)                # strength and runs, figure 4d
    WORKERS = 7
    TITLES = {True: "both outputs weak along t₁ − t₂", False: "weak in different directions"}

    def __init__(self):
        self.results: dict[tuple[bool, float, int], list[Result]] = {}

    @staticmethod
    def _style(ax: Axes) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=COLOR_GRID, lw=0.8)
        ax.set_axisbelow(True)

    # ---- numbers ------------------------------------------------------------------
    def _compute(self) -> None:
        with ProcessPoolExecutor(self.WORKERS) as pool:
            jobs = {(shared, s, n): [pool.submit(evaluate, PartlyBlindScene(shared, s), n, seed)
                                     for seed in self.SEEDS]
                    for shared, strengths in self.CASES.items() for n in self.RUNS
                    for s in strengths if shared or s < 1}
            self.results = {key: [job.result() for job in row] for key, row in jobs.items()}
        for n in self.RUNS:                     # strength 1: nothing is weak, the same scene
            self.results[False, 1.0, n] = self.results[True, 1.0, n]

    def _scores(self, key: tuple[bool, float, int], way: str, what: str) -> np.ndarray:
        return np.array([getattr(r.scores[way], what) for r in self.results[key]], dtype=float)

    def _print(self) -> None:
        ways = tuple(WAYS)
        print(f"\n  {len(self.SEEDS)} data sets, each with its own model runs. "
              "Misplaced probability: median (90% of the cases are below)")
        for shared, title in self.TITLES.items():
            print(f"\n  {title.upper()}\n  {'strength':>8s}{'runs':>5s}{'eta':>7s}{'eta > 1':>9s}"
                  f"{'dropped':>9s}" + "".join(f"{way:>27s}" for way in ways))
            for n in self.RUNS:
                for s in self.CASES[shared]:
                    row = self.results[shared, s, n]
                    cells = [self._scores((shared, s, n), way, "misplaced") for way in ways]
                    print(f"  {s:8g}{n:5d}{np.median([r.eta for r in row]):7.2f}"
                          f"{np.mean([r.untrusted for r in row]):9.0%}"
                          f"{sum(r.dropped > 0 for r in row):6d}/{len(row)}" + "".join(
                              f"{f'{np.median(c):.0%} ({np.quantile(c, 0.9):.0%})':>27s}"
                              for c in cells))
        print("\n  Along t1 - t2, both outputs weak: width relative to the exact gradient "
              "(median), and how often the 90% interval contains theta")
        print(f"  {'strength':>8s}{'runs':>5s}" + "".join(f"{w:>27s}" for w in (EXACT, *ways)))
        for n in self.RUNS:
            for s in self.CASES[True]:
                key = (True, s, n)
                print(f"  {s:8g}{n:5d}" + "".join(
                    f"{np.median(self._scores(key, w, 'width')):20.2f}"
                    f"{np.mean(self._scores(key, w, 'contains')):7.0%}" for w in (EXACT, *ways)))
        rest = {way: max(np.median(self._scores(key, way, "rest")) for key in self.results)
                for way in ways}
        print("\n  Largest shift along the other three directions, in sd (worst median): "
              + ", ".join(f"{way} {v:.2f}" for way, v in rest.items()))

    # ---- figures ------------------------------------------------------------------
    def _strength_axis(self, ax: Axes, strengths: tuple[float, ...]) -> None:
        """Equal steps from "sees well" to "blind"; the positions are those of CASES[True]."""
        ax.set_xticks([self.CASES[True].index(s) for s in strengths],
                      ["1\nsees well" if s == 1 else "0\nblind" if s == 0 else f"{s:g}"
                       for s in strengths])
        ax.set_xlim(-0.3, len(self.CASES[True]) - 0.7)
        ax.set_xlabel("strength of the weak direction")

    def what_is_weak(self) -> Figure:
        """What the temperature does when t moves along t1 - t2."""
        strengths = self.CASES[True][:4]
        fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.2), sharey=True, constrained_layout=True)
        x = np.linspace(0, 1, 300)
        for ax, s in zip(axes, strengths):
            scene = PartlyBlindScene(True, s)
            toy, (bias_sd, _, noise_sd) = scene.toy(), scene.truth[0]
            move = self.MOVE * PartlyBlindScene.WEAK[0]
            change = (toy.model.f(x, toy.theta + move) - toy.model.f(x, toy.theta))[:, 0]
            for sd, alpha, label in ((bias_sd, 0.18, "± size of the bias"),
                                     (noise_sd, 0.45, "± noise of one measurement")):
                size = sd * toy.scales.s[0]
                ax.fill_between(x, -size, size, color="#8a8a86", alpha=alpha, lw=0, label=label)
            ax.plot(x, change, color=OUTPUT_COLORS[0], lw=2, label="change of the temperature")
            ax.set_title(f"strength {s:g}", fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("x (operating point)")
            self._style(ax)
        axes[0].set_ylabel("change [K]")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
                   fontsize=9, frameon=False)
        fig.suptitle(f"Step 4a - A weak direction: t₁ up and t₂ down, a step of {self.MOVE:g}",
                     fontsize=12, color=COLOR_TEXT)
        return fig

    def warning_light(self) -> Figure:
        """eta of the summed condition against the strength."""
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True, constrained_layout=True)
        for ax, (shared, strengths) in zip(axes, self.CASES.items()):
            for n, color, marker in zip(self.RUNS, ("#8e6bd1", "#00a3a3"), "so"):
                eta = [np.median([r.eta for r in self.results[shared, s, n]]) for s in strengths]
                ax.plot([self.CASES[True].index(s) for s in strengths], eta, marker + "-", lw=2,
                        ms=8, color=color, mec="white", label=f"{n} model runs")
            ax.axhline(1, color=COLOR_TEXT, lw=1.2, ls=":", label="η = 1: mostly error above")
            ax.set_yscale("log")
            ax.set_title(self.TITLES[shared], fontsize=11, color=COLOR_TEXT)
            self._strength_axis(ax, strengths)
            self._style(ax)
        axes[0].set_ylabel("η, typical over the hyperparameters")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
                   fontsize=9, frameon=False)
        fig.suptitle("Step 4b - Can we trust the summed conditions?", fontsize=12,
                     color=COLOR_TEXT)
        return fig

    def damage(self) -> Figure:
        """Misplaced probability against the strength."""
        panels = [(True, n) for n in self.RUNS] + [(False, self.RUNS[0])]
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), sharey=True, constrained_layout=True)
        for ax, (shared, n) in zip(axes, panels):
            strengths = self.CASES[shared]
            for shift, (way, (color, marker)) in zip((-0.09, 0, 0.09), WAYS.items()):
                values = [self._scores((shared, s, n), way, "misplaced") for s in strengths]
                low, mid, high = np.array([np.quantile(v, [0.1, 0.5, 0.9]) for v in values]).T
                ax.errorbar([self.CASES[True].index(s) + shift for s in strengths], mid,
                            yerr=[mid - low, high - mid], fmt=marker + "-", ms=8, lw=2,
                            color=color, mec="white", label=way)
            ax.set_title(f"{self.TITLES[shared]}, {n} runs", fontsize=11, color=COLOR_TEXT)
            ax.set_ylim(-0.03, 1.03)
            self._strength_axis(ax, strengths)
            self._style(ax)
        axes[0].set_ylabel("misplaced probability")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
                   fontsize=9, frameon=False)
        fig.suptitle(f"Step 4c - What the gradient error costs (median, and 10% to 90% of "
                     f"{len(self.SEEDS)} data sets)", fontsize=12, color=COLOR_TEXT)
        return fig

    def intervals(self) -> Figure:
        """90% intervals along the weak direction, one line for each data set."""
        fig, axes = plt.subplots(1, 4, figsize=(14.5, 5.6), sharey=True, sharex=True,
                                 constrained_layout=True)
        row = self.results[True, *self.EXAMPLE]
        for ax, way in zip(axes, (EXACT, *WAYS)):
            scores = [r.scores[way] for r in row]
            for k, score in enumerate(scores):
                ax.plot(score.interval, [k, k], lw=2.6, solid_capstyle="round",
                        color="#8a8a86" if score.contains else "#d03b3b")
            ax.axvline(0, color=COLOR_TEXT, lw=1.4)
            ax.set_title(f"{way}\ncontains θ: {sum(s.contains for s in scores)} of {len(row)}",
                         fontsize=11, color=COLOR_TEXT)
            ax.set_xlabel("(t₁ − t₂) / √2, relative to θ")
            self._style(ax)
        axes[0].set_ylabel("data set")
        handles = [Line2D([], [], color="#8a8a86", lw=2.6, label="90% interval that contains θ"),
                   Line2D([], [], color="#d03b3b", lw=2.6, label="90% interval that misses θ")]
        fig.legend(handles=handles, loc="outside lower center", ncol=2, fontsize=9, frameon=False)
        fig.suptitle("Step 4d - A false condition gives false certainty (both outputs weak, "
                     "strength {:g}, {} runs)".format(*self.EXAMPLE), fontsize=12,
                     color=COLOR_TEXT)
        return fig

    # ---- run ------------------------------------------------------------------------
    def run(self) -> None:
        """Print the numbers and save the figures of step 4."""
        print("\n" + "=" * 78 + "\nSTEP 4 - Four parameters, partly blind outputs, nothing known\n"
              + "=" * 78)
        self._compute()
        self._print()
        for figure, name in ((self.what_is_weak, "step4a_what_is_weak"),
                             (self.warning_light, "step4b_warning_light"),
                             (self.damage, "step4c_damage"),
                             (self.intervals, "step4d_intervals")):
            figure().savefig(FIGURE_DIR / f"{name}.png", dpi=150)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    Step4().run()
    plt.show()


if __name__ == "__main__":
    main()
