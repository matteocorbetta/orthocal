"""
Two outputs, two parameters, and a dial for what each output can see
====================================================================

Each output is a curve made of two waves, and the parameters shift the waves sideways, as
in gradient_study/multi_parameter_toy.py:

    f_j(x, t) = offset_j + size_j * sum_k sqrt(2) sin( 2 pi k x + shift_j + w (B_j t)_k ).

The two outputs have different units, but after scaling they have the same size and react
equally strongly to t. So neither dominates the objective.

The dial is the correlation rho_j between the effects of t1 and t2 on output j:

    rho_j =  0     output j sees t1 and t2 separately
    rho_j = +1     output j sees only t1 + t2
    rho_j = -1     output j sees only t1 - t2

Alone, an output with rho = 1 or -1 cannot tell which of the two parameters has moved.
Three pairs of outputs:

    both see everything      rho = ( 0,  0)
    complementary            rho = (+1, -1)     each is blind, but in different directions
    same blind spot          rho = (+1, +1)     nobody sees t1 - t2

With 4 parameters (PartlyBlindScene) blindness is a matter of degree: along its weak
direction an output still reacts, with a strength between 0 and 1.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from multi_output_core import MultiOutputModel, SummedConstraint
from stacked_gradient import PerOutputEmulator, StackedModel  # also finds gradient_study/
from two_output_toy import TwoOutputToy

from gradient_core import NoisySimulator, ParameterBox  # isort: skip
from multi_parameter_toy import GradientCorrelation, PhaseWaves  # isort: skip


class PhaseOutputs(MultiOutputModel):
    """q = 2 outputs, p parameters; see the top of this file.

    mixing   the matrices B_1 and B_2, shape (p, p)
    """

    names = ("temperature", "pressure drop")
    units = ("K", "bar")
    OFFSET, SIZE, SHIFT = np.array([350.0, 2.0]), np.array([10.0, 0.5]), (0.0, 0.8)
    W = 1.5

    def __init__(self, mixing: Sequence[np.ndarray]):
        self.mixing, p = mixing, len(mixing[0])
        self.box = ParameterBox(-np.ones(p), np.ones(p))

    def _angles(self, x: np.ndarray, t: np.ndarray) -> list[np.ndarray]:
        cycles = np.arange(1, self.box.p + 1)
        return [2 * np.pi * np.outer(x, cycles) + shift + self.W * (B @ t)
                for B, shift in zip(self.mixing, self.SHIFT)]

    def f(self, x, t):
        curves = [np.sqrt(2) * np.sin(a).sum(axis=1) for a in self._angles(x, t)]
        return self.OFFSET + self.SIZE * np.column_stack(curves)

    def gradient(self, x, t):
        slopes = [self.W * np.sqrt(2) * np.cos(a) @ B
                  for B, a in zip(self.mixing, self._angles(x, t))]
        return self.SIZE[None, :, None] * np.stack(slopes, axis=1)


@dataclass(frozen=True)
class Scene:
    """A pair of outputs with 2 parameters.
    `active`: the directions of t that at least one of them sees."""

    name: str
    rho: tuple[float, float]
    active: np.ndarray

    def toy(self) -> PhaseToy:
        return PhaseToy([PhaseWaves(GradientCorrelation.pair(2, r)).B for r in self.rho],
                        SummedConstraint(self.active), theta=(0.3, -0.2))


@dataclass(frozen=True)
class PartlyBlindScene:
    """A pair of outputs with 4 parameters. Along one direction v_j, output j reacts with
    only a fraction `strength` of the usual effect: 1 sees everything, 0 is blind.

        B_j = I - (1 - strength) v_j v_j^T

    shared   True: both outputs have the same weak direction, t1 - t2.
             False: t1 - t2 for the first output, t3 - t4 for the second.
    smooth   True: a smoother bias, which makes the conditions fainter
    """

    shared: bool
    strength: float
    smooth: bool = False

    WEAK = np.array([[1, -1, 0, 0], [0, 0, 1, -1]]) / np.sqrt(2)
    #: true hyperparameters of the two outputs: sd, lengthscale, noise sd
    ROUGH = ((0.15, 0.12, 0.05), (0.30, 0.08, 0.10))
    SMOOTH = ((0.30, 0.25, 0.05), (0.15, 0.20, 0.10))

    @property
    def truth(self) -> tuple[tuple[float, float, float], ...]:
        return self.SMOOTH if self.smooth else self.ROUGH

    @property
    def rule(self) -> SummedConstraint:
        """The conditions that exist: all, unless nobody sees t1 - t2 at all."""
        if self.shared and self.strength == 0:
            return SummedConstraint(np.linalg.svd(self.WEAK[:1])[2][1:].T)
        return SummedConstraint()

    def toy(self) -> PhaseToy:
        weak = self.WEAK[[0, 0]] if self.shared else self.WEAK
        return PhaseToy([np.eye(4) - (1 - self.strength) * np.outer(v, v) for v in weak],
                        self.rule, theta=(0.3, -0.2, 0.1, 0.4), n_data=33,
                        bias=tuple(psi[:2] for psi in self.truth),
                        noise=tuple(psi[2] for psi in self.truth))


class EmulatedToy(TwoOutputToy):
    """Truth and data for any model, plus what is needed to estimate its gradient."""

    SOLVER_NOISE = 1e-3             # of the model runs, in scaled units

    def __init__(self, model: MultiOutputModel, noise: tuple[float, ...] = (0.1, 0.1),
                 **options):
        """model: with a `box`, the range of its parameters. noise: of the measurements, in
        scaled units. options: see TwoOutputToy."""
        super().__init__(model=model, **options)
        self.noise, self.box = noise, model.box
        self.clean = StackedModel(self.model, self.scales, self.measure, self.box)
        self.simulator = NoisySimulator(self.clean, self.SOLVER_NOISE)

    def runs(self, n: int, seed: int) -> np.ndarray:
        """Half spread over the box, half around theta: like a BO that has begun to find
        the best region. Shape (n, p)."""
        rng, half = np.random.default_rng([seed, 2]), (n // 2, self.box.p)
        spread = (np.argsort(rng.random(half), axis=0) + rng.random(half)) / (n // 2)
        near = self.theta + 0.1 * self.box.width * rng.standard_normal((n - n // 2, self.box.p))
        return np.clip(np.vstack([self.box.low + spread * self.box.width, near]),
                       self.box.low, self.box.high)

    def emulator(self, n: int, seed: int) -> PerOutputEmulator:
        return PerOutputEmulator.from_runs(self.simulator, self.clean.rows, self.runs(n, seed),
                                           self.model.q)

    def long_gradient(self, t: np.ndarray) -> np.ndarray:
        """The exact gradient of the long curve, (m q, p)."""
        return np.concatenate(list(np.moveaxis(self.scaled_gradient(t), 1, 0)))


class PhaseToy(EmulatedToy):
    """The two waves."""

    def __init__(self, mixing: Sequence[np.ndarray], rule: SummedConstraint,
                 theta: tuple[float, ...], noise: tuple[float, float] = (0.1, 0.1), **options):
        super().__init__(PhaseOutputs(mixing), noise, theta=theta, rule=rule, **options)


SCENES = (Scene("both see everything", (0.0, 0.0), np.eye(2)),
          Scene("complementary", (1.0, -1.0), np.eye(2)),
          Scene("same blind spot", (1.0, 1.0), np.array([[1.0], [1.0]]) / np.sqrt(2)))
