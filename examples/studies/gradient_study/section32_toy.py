"""
The Section 3.2 toy, set up for the gradient study
==================================================

    f(x, t)     = t/4 + 2x + sin(t x),      x in {1, 2},   t in [-pi, pi]
    df/dt(x, t) = 1/4 + x cos(t x)          known here, so we can score the others

The model comes unchanged from unified_formulation/. This module wraps it as a
black-box Simulator, keeps the analytic gradient apart as the reference, and
measures how wrong any other gradient is.
"""

from __future__ import annotations

import copy
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

# The examples are scripts, not a package: make the sibling folder importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "unified_formulation"))

from section32_core import (  # noqa: E402
    GaussianProcessPrior,
    ParameterPosterior,
    Section32Example,
    Sigma2Treatment,
)
from two_parameter_core import (  # noqa: E402
    ConditionedKernel,
    ParameterMask,
    orthogonality_functionals,
)

from gradient_core import (  # noqa: E402
    AnalyticGradient,
    CentralDifference,
    ForwardDifference,
    GPEmulatorGradient,
    GradientProvider,
    NoisySimulator,
    ScalarModelSimulator,
    Simulator,
)

FIGURE_DIR = Path(__file__).parent / "figures"

# One fixed colour per method, used in every figure of the study.
COLOR_EXACT = "#191919"     # near-black -- the analytic gradient
COLOR_FORWARD = "#257de0"   # blue
COLOR_CENTRAL = "#f47230"   # orange
COLOR_GP = "#00b894"        # aqua
COLOR_KOH = "#666666"       # grey -- no gradient at all: the reference to beat
COLOR_TEXT = "#191919"
COLOR_MUTED = "#666666"
COLOR_GRID = "#e7e7e7"


class Section32GradientToy:
    """The simulator, the exact gradient, and a score for the approximate ones."""

    def __init__(self, n_test: int = 401):
        self.example = Section32Example()
        self.x = self.example.system.x
        self.simulator = ScalarModelSimulator(self.example.model)
        self.box = self.simulator.box
        self.exact = AnalyticGradient(
            lambda x, t: self.example.model.df_dt(x, t[0])[:, None])

        #: Values of t, all over Theta, where gradients are compared.
        self.t_test = np.linspace(self.box.low, self.box.high, n_test)      # (n_test, 1)
        self.G_exact = self.on_test_points(self.exact)

    # ---- building the competitors --------------------------------------------
    def noisy(self, sd: float) -> Simulator:
        """The same simulator with solver noise (sd = 0: the clean one)."""
        return NoisySimulator(self.simulator, sd) if sd > 0 else self.simulator

    def forward(self, rel_step: float, noise_sd: float = 0.0) -> ForwardDifference:
        return ForwardDifference(self.noisy(noise_sd), rel_step)

    def central(self, rel_step: float, noise_sd: float = 0.0) -> CentralDifference:
        return CentralDifference(self.noisy(noise_sd), rel_step)

    def emulator(self, T: np.ndarray, noise_sd: float = 0.0) -> GPEmulatorGradient:
        """A GP emulator trained on runs at the rows of T."""
        return GPEmulatorGradient.from_runs(self.noisy(noise_sd), self.x, T)

    def even_design(self, n_runs: int) -> np.ndarray:
        """n_runs values of t, evenly spaced over Theta."""
        return np.linspace(self.box.low, self.box.high, n_runs)

    def random_design(self, n_runs: int, seed: int) -> np.ndarray:
        """n_runs values of t, scattered uniformly at random over Theta."""
        u = np.random.default_rng(seed).random((n_runs, self.box.p))
        return self.box.low + u * self.box.width

    # ---- scoring --------------------------------------------------------------
    def on_test_points(self, provider: GradientProvider) -> np.ndarray:
        """The gradient curves over Theta, shape (n_test, n_x)."""
        return np.array([provider.gradient(self.x, t)[:, 0] for t in self.t_test])

    def relative_error(self, provider: GradientProvider) -> float:
        """Typical error divided by the typical size of the true gradient:

            sqrt( mean (G_approx - G_exact)^2 ) / sqrt( mean G_exact^2 ),

        averaged over Theta and over the inputs x. 0.01 means "1% off".
        """
        E = self.on_test_points(provider) - self.G_exact
        return float(np.sqrt(np.mean(E**2) / np.mean(self.G_exact**2)))

    # ---- calibration ----------------------------------------------------------
    def prior_for(self, provider: GradientProvider | None
                  ) -> Callable[[float], GaussianProcessPrior]:
        """The prior on the bias for each candidate t, from ANY gradient.

        This is the plug: the formulas of unified_formulation/ are untouched,
        they just receive `provider` where they expected the model. With None
        there is no orthogonality: Kennedy & O'Hagan's prior.
        """
        ex = self.example
        if provider is None:
            return lambda t: ex.koh_prior
        measure, mask = ex.loss_2.measure, ParameterMask((True,))
        return lambda t: GaussianProcessPrior(ConditionedKernel(
            ex.base_kernel, orthogonality_functionals(provider, measure, np.array([t]), mask)))

    def posterior(self, provider: GradientProvider | None, treatment: Sigma2Treatment,
                  n_grid: int = 1201, example: Section32Example | None = None
                  ) -> ParameterPosterior:
        """pi(t | Y) on an even grid over Theta. `example` can change the data."""
        t_grid = np.linspace(self.box.low[0], self.box.high[0], n_grid)
        return ParameterPosterior(example or self.example, self.prior_for(provider),
                                  treatment, t_grid)

    def with_observation_noise(self, sd: float) -> Section32Example:
        """The same data problem with more, or less, accurate measurements:
        the same random draw, rescaled to the new noise sd."""
        ex = copy.copy(self.example)
        ex.NOISE_SD = sd
        ex.observation = ex.system.y + (self.example.observation - ex.system.y) * (
            sd / self.example.NOISE_SD)
        return ex
