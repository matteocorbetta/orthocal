"""
Everything together: four inputs, four parameters, two outputs
==============================================================

A heat exchanger, much simplified. An operating point is a list of four numbers, all scaled
to [0, 1]:

    x_1  flow rate          x_2  wall temperature
    x_3  inlet temperature  x_4  viscosity of the fluid

and one run, or one measurement, gives two outputs:

    outlet temperature  T = T_in + (T_wall - T_in) (1 - exp(-U)),
                        U = 1.2 exp( 0.5 t_1 + 0.25 t_3 ) F^(-0.4 + 0.3 t_2) V^-0.3
    pressure drop       P = exp( 0.5 t_3 ) F^(1.8 + 0.4 t_4) V^0.25

with F and V the flow and the viscosity in physical units. The parameters, from -1 to 1:

    t_1  heat transfer      t_2  how it changes with the flow
    t_3  roughness: it acts on BOTH outputs
    t_4  how the pressure drop changes with the flow

In a second version, "redundant", t_2 is instead a second factor of the heat transfer: only
t_1 + t_2 matters, and no output can tell the two apart. In practice we would not know that.

The plant is measured at 40 operating points: half of them near one condition, where the
plant usually runs, and half anywhere. theta is the best parameter for THESE points.
"""

from __future__ import annotations

import numpy as np

from multi_input_core import KernelPerInput, OperatingRegion, equal_weights

from multi_output_core import MultiOutputModel, SummedConstraint  # isort: skip
from phase_toy import EmulatedToy  # isort: skip
from gradient_core import ParameterBox  # isort: skip


class HeatExchanger(MultiOutputModel):
    """d = 4 inputs, p = 4 parameters, q = 2 outputs."""

    names, units = ("temperature", "pressure drop"), ("K", "bar")
    box = ParameterBox(-np.ones(4), np.ones(4))

    def __init__(self, redundant: bool = False):
        self.redundant = redundant

    def _parts(self, x: np.ndarray, t: np.ndarray):
        log_F, log_V = np.log(0.4 + 1.2 * x[:, 0]), 0.6 * (x[:, 3] - 0.5)
        inlet = 290 + 30 * x[:, 2]
        heating = 360 + 40 * x[:, 1] - inlet
        # d log U / d t and d log P / d t, one column for each parameter
        one, zero = np.ones(len(x)), np.zeros(len(x))
        slope_U = np.column_stack([0.5 * one, 0.5 * one if self.redundant else 0.3 * log_F,
                                   0.25 * one, zero])
        slope_P = np.column_stack([zero, zero, 0.5 * one, 0.4 * log_F])
        U = 1.2 * np.exp(slope_U @ t - 0.4 * log_F - 0.3 * log_V)
        P = np.exp(slope_P @ t + 1.8 * log_F + 0.25 * log_V)
        return inlet, heating, U, P, slope_U, slope_P

    def f(self, x, t):
        inlet, heating, U, P, _, _ = self._parts(x, t)
        return np.column_stack([inlet + heating * (1 - np.exp(-U)), P])

    def gradient(self, x, t):
        _, heating, U, P, slope_U, slope_P = self._parts(x, t)
        return np.stack([(heating * np.exp(-U) * U)[:, None] * slope_U, P[:, None] * slope_P],
                        axis=1)


class HeatExchangerToy(EmulatedToy):
    """Truths, data, model runs and emulators.

    The bias is drawn from the prior with the summed condition over the measured points, at
    those points and at some unseen ones together.
    """

    #: for each output: bias sd (scaled), one lengthscale per input
    BIAS = ((0.25, (0.4, 1.0, 2.0, 0.7)), (0.35, (0.3, 3.0, 3.0, 0.8)))
    THETA, NOISE = (0.2, -0.3, 0.1, 0.4), (0.05, 0.1)

    def __init__(self, redundant: bool = False, n_data: int = 40, n_unseen: int = 64):
        self.unseen = OperatingRegion(4).spread(n_unseen, seed=9)
        active = np.eye(4)
        if redundant:                           # only t_1 + t_2, t_3 and t_4 can be seen
            active = np.array([[1, 1, 0, 0], [0, 0, np.sqrt(2), 0], [0, 0, 0, np.sqrt(2)]]).T
            active = active / np.sqrt(2)
        super().__init__(HeatExchanger(redundant), self.NOISE, theta=self.THETA,
                         bias=self.BIAS, n_data=n_data, rule=SummedConstraint(active))

    def _kernel(self, sd, lengthscale):
        return KernelPerInput(sd, lengthscale)

    def _points(self, n_data):
        """Our own set of x: every point is measured, and all count the same."""
        rng, near = np.random.default_rng(1), n_data // 2
        usual = np.clip([0.3, 0.7, 0.4, 0.5] + 0.12 * rng.standard_normal((near, 4)), 0, 1)
        X = np.vstack([usual, OperatingRegion(4).spread(n_data - near, seed=1)])
        return equal_weights(X), np.arange(n_data)

    def bias_everywhere(self, seeds: range) -> tuple[np.ndarray, np.ndarray]:
        """The true bias, scaled, at the measured points (N, n, q) and the unseen (N, u, q)."""
        x, n = np.vstack([self.X, self.unseen]), len(self.X)
        C = self.prior(self.rule).covariance(x, self.scaled_gradient(self.theta))
        values, vectors = np.linalg.eigh(C)
        root = vectors * np.sqrt(np.clip(values, 0, None))
        z = np.array([root @ np.random.default_rng([s, 0]).standard_normal(len(C)) for s in seeds])
        z = z.reshape(len(seeds), self.model.q, -1).transpose(0, 2, 1)
        return z[:, :n], z[:, n:]

    def draw_bias(self, rule, seeds):
        return self.bias_everywhere(seeds)[0]
