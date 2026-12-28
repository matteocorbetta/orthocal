"""
Calibration with several inputs: what is new
============================================

An operating point is now a list of d numbers, x = (x_1, ..., x_d): a flow rate, a wall
temperature, a pressure, ... Arrays of points have shape (n, d), one row for each point.
We scale every input to [0, 1], so that a lengthscale is a fraction of the input's range.

The formulas do not change. The model, the conditions and the likelihood
(multioutput_objective/multi_output_core.py) see x only through two objects, and only these
two are new:

1. The kernel: one lengthscale for each input
---------------------------------------------
The bias may change quickly with the flow and slowly with the wall temperature:

    r(x, x') = sd^2 exp( -1/2 sum_i (x_i - x'_i)^2 / l_i^2 ).

A large l_i means "input i hardly matters for the bias".

2. The measure mu: the average over x
-------------------------------------
The loss, and so theta, is an average over operating points:

    L(t) = average over mu of ( y(x) - f(x, t) )^2.

With one input, mu was a fine grid on a line. With d inputs there are two natural choices:

    the region      every point of the box counts the same. The average becomes a sum over
                    points spread evenly in the box. A grid with k points for each input has
                    k^d points, so we use a Sobol sequence: any number of points, in any d.
    the points      only the measured points count, all the same. Nothing to choose.

They define DIFFERENT best parameters, see step1_which_average.py.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.stats import qmc

# The examples are scripts, not a package: make the sibling folder importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "multioutput_objective"))

import multi_output_core  # noqa: E402, F401  (also finds unified_formulation/)

from section32_core import DiscreteMeasure, Kernel  # noqa: E402  isort: skip


class KernelPerInput(Kernel):
    """Squared exponential, with one lengthscale for each of the d inputs."""

    def __init__(self, sd: float, lengthscales: Sequence[float]):
        self.sd, self.lengthscales = sd, np.asarray(lengthscales, dtype=float)

    def __call__(self, x, x_prime):
        d = (x[:, None, :] - x_prime[None, :, :]) / self.lengthscales
        return self.sd**2 * np.exp(-0.5 * np.sum(d**2, axis=-1))


class OperatingRegion:
    """The box [0, 1]^d of the (scaled) operating points."""

    def __init__(self, d: int):
        self.d = d

    def spread(self, n: int, seed: int | None = 0) -> np.ndarray:
        """n points spread evenly (Sobol). Best if n is a power of 2."""
        sampler = qmc.Sobol(self.d, scramble=seed is not None, rng=seed)
        return sampler.random(n)

    def grid(self, k: int) -> np.ndarray:
        """k^d points: the centres of k^d equal cells."""
        axis = (np.arange(k) + 0.5) / k
        return np.stack(np.meshgrid(*[axis] * self.d, indexing="ij"), axis=-1).reshape(-1, self.d)


def equal_weights(points: np.ndarray) -> DiscreteMeasure:
    """mu = the average over these points. The region: pass points spread over it.
    The measured points: pass them."""
    return DiscreteMeasure(points, np.full(len(points), 1 / len(points)))
