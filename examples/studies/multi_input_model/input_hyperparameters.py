"""
Unknown bias size, noise, and one lengthscale for each input
============================================================

With one input we averaged over a grid of three numbers: bias sd, lengthscale, noise sd.
With d inputs there are d lengthscales, and a grid with 14 values for each needs 14^d
points. Two remarks keep it cheap:

1. Bias sd and noise sd are almost free. For given lengthscales, ONE decomposition of the
   kernel matrix serves every pair of them (multioutput_objective/output_hyperparameters.py).
   So they stay on a grid.
2. The lengthscales do not need a grid. We take a list of vectors (l_1, ..., l_d) spread
   evenly in the log (a Sobol sequence), and average over the list. The length of the list
   does not have to grow like 14^d.

LengthscaleList says which vectors are allowed, and so what we believe:

    per_input    every input has its own lengthscale            (d unknowns)
    shared       the same lengthscale for every input           (1 unknown)
    fixed        one vector, known or guessed                   (0 unknowns)

InputsOnGrid gives the same OutputEvidence as OutputOnGrid. So everything built on top of it
works with several inputs too: the conditions, and the averaging over several outputs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.stats import qmc

from multi_input_core import KernelPerInput

from output_hyperparameters import OutputOnGrid  # isort: skip
from section32_core import DiscreteMeasure  # isort: skip


@dataclass(frozen=True)
class LengthscaleList:
    """The lengthscale vectors we average over, shape (L, d). All count the same."""

    vectors: np.ndarray
    name: str = ""

    #: as fractions of the range of an input. At 3 the input hardly matters for the bias.
    LOW, HIGH = 0.05, 3.0

    @classmethod
    def per_input(cls, d: int, n: int = 128) -> LengthscaleList:
        u = qmc.Sobol(d, rng=0).random(n)
        return cls(cls.LOW * (cls.HIGH / cls.LOW) ** u, "one per input")

    @classmethod
    def shared(cls, d: int, n: int = 24) -> LengthscaleList:
        u = (np.arange(n) + 0.5) / n
        return cls(np.outer(cls.LOW * (cls.HIGH / cls.LOW) ** u, np.ones(d)), "one for all inputs")

    @classmethod
    def fixed(cls, vector: Sequence[float], name: str = "fixed") -> LengthscaleList:
        return cls(np.atleast_2d(np.asarray(vector, dtype=float)), name)


@dataclass(frozen=True)
class InputRange:
    """The values of (bias sd, lengthscale vector, noise sd) that we average over."""

    lengthscales: LengthscaleList
    sds: np.ndarray = field(default_factory=lambda: np.geomspace(0.03, 3.0, 14))
    noises: np.ndarray = field(default_factory=lambda: np.geomspace(0.01, 1.0, 20))

    @property
    def axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.sds, self.lengthscales.vectors, self.noises

    @property
    def size(self) -> tuple[int, int, int]:
        return len(self.sds), len(self.lengthscales.vectors), len(self.noises)

    def unpack(self, pick: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Grid point numbers -> (bias sd, number of the vector, noise sd)."""
        a, v, c = np.unravel_index(pick, self.size)
        return self.sds[a], v, self.noises[c]


class InputsOnGrid(OutputOnGrid):
    """One output, d inputs. See OutputOnGrid: only the kernels differ."""

    def __init__(self, X: np.ndarray, measure: DiscreteMeasure, grid: InputRange):
        self.grid, self.w = grid, measure.w
        kernels = [KernelPerInput(1.0, v) for v in grid.lengthscales.vectors]
        self._decompose(X, measure.xi, kernels)

    @cached_property
    def log_prior(self) -> np.ndarray:
        """Flat in the log of every hyperparameter; the ends of the two grids count half."""
        def ends(n: int) -> np.ndarray:
            return np.where(np.isin(np.arange(n), (0, n - 1)) & (n > 1), 0.5, 1.0)

        a, v, c = self.grid.size
        w = (ends(a)[:, None, None] * np.ones(v)[:, None] * ends(c)).ravel()
        return np.log(w / w.sum())
