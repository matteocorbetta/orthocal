"""
Checks of heat_exchanger_toy.py and full_calibration.py. Run with (one line):
    uv run --group examples python
        examples/studies/multi_input_model/test_full_calibration.py
"""

from __future__ import annotations

import unittest

import numpy as np

from full_calibration import FullCalibration
from heat_exchanger_toy import HeatExchanger, HeatExchangerToy
from input_hyperparameters import InputRange, LengthscaleList
from multi_input_core import OperatingRegion

from multi_output_core import stack  # isort: skip


class TestToy(unittest.TestCase):
    def test_gradient(self):
        x, t, h = OperatingRegion(4).spread(16), np.array([0.3, -0.5, 0.2, 0.6]), 1e-5
        for redundant in (False, True):
            model = HeatExchanger(redundant)
            for k, step in enumerate(h * np.eye(4)):
                difference = (model.f(x, t + step) - model.f(x, t - step)) / (2 * h)
                np.testing.assert_allclose(model.gradient(x, t)[:, :, k], difference, atol=1e-6)

    def test_theta_is_the_best_parameter(self):
        """The pulls of the two outputs cancel, for every parameter."""
        for redundant in (False, True):
            toy = HeatExchangerToy(redundant)
            z, G = toy.bias_everywhere(range(3))[0], toy.scaled_gradient(toy.theta)
            np.testing.assert_allclose(np.einsum("Nnq,nqp->Np", z, G) / 40, 0, atol=1e-6)

    def test_redundant(self):
        """Only t_1 + t_2 matters."""
        x, model = OperatingRegion(4).spread(8), HeatExchanger(redundant=True)
        np.testing.assert_allclose(model.f(x, np.array([0.5, -0.1, 0.3, 0.2])),
                                   model.f(x, np.array([0.1, 0.3, 0.3, 0.2])))


class TestFullCalibration(unittest.TestCase):
    """With known hyperparameters there are formulas to compare with."""

    def setUp(self):
        self.toy = toy = HeatExchangerToy(n_unseen=8)
        self.Y = toy.measure_noisily(toy.truths(range(1)), toy.noise, range(1))
        grids = [InputRange(LengthscaleList.fixed(v), np.array([sd]), np.array([noise]))
                 for (sd, v), noise in zip(toy.BIAS, toy.noise)]
        self.T = np.array([toy.theta, toy.theta + [0.02, 0, -0.03, 0.05]])
        self.calibration = FullCalibration(toy, grids, self.Y, toy.scaled_gradient, toy.rule,
                                           self.T, np.zeros(2))

    def test_weights(self):
        """The same ratio as the likelihood with the big covariance matrix."""
        likelihood = self.toy.likelihood(self.toy.rule, self.toy.noise)
        J = [likelihood(self.Y, t)[0] for t in self.T]
        w = self.calibration.weights
        self.assertAlmostEqual(np.log(w[1] / w[0]), J[1] - J[0], places=6)

    def test_prediction(self):
        """The condition as p more data, equal to 0 and without noise: the same prediction."""
        toy, t = self.toy, self.T[0]
        both, n = np.vstack([toy.X, toy.unseen]), len(toy.X)
        prior, A = toy.prior(toy.rule), stack(toy.scaled_gradient(t)) / n
        R_all, R_X = prior.base(both, both), prior.base(both, toy.X)
        K = np.block([[prior.base(toy.X, toy.X) + np.diag(np.repeat(np.square(toy.noise), n)),
                       prior.base(toy.X, toy.X) @ A],
                      [A.T @ prior.base(toy.X, toy.X), A.T @ prior.base(toy.X, toy.X) @ A]])
        k = np.hstack([R_X, R_X @ A])
        data = np.append(stack(toy.scaled_residual(self.Y, t)[0]), np.zeros(4))
        unseen = (np.arange(len(k)) % len(both)) >= n
        one = FullCalibration(toy, self.calibration.grids, self.Y, toy.scaled_gradient, toy.rule,
                              self.T[:1], np.zeros(1)).predict_bias(toy.unseen, draws=2)
        np.testing.assert_allclose(stack(one.mean), (k @ np.linalg.solve(K, data))[unseen],
                                   atol=1e-7)
        variance = np.diag(R_all - k @ np.linalg.solve(K, k.T))[unseen]
        np.testing.assert_allclose(stack(one.sd) ** 2, variance, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
