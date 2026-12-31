"""
Checks of input_hyperparameters.py, bias_prediction.py and OwnPointsToy. Run with (one line):
    uv run --group examples python
        examples/studies/multi_input_model/test_bias_prediction.py
"""

from __future__ import annotations

import unittest

import numpy as np

from bias_prediction import OwnPointsCalibration
from input_hyperparameters import InputRange, InputsOnGrid, LengthscaleList
from multi_input_core import OperatingRegion
from operating_toy import DESIGNS, OwnPointsToy

from multi_output_core import StackedBiasPrior, SummedConstraint  # isort: skip
from output_hyperparameters import SharedSet  # isort: skip


class TestOwnPoints(unittest.TestCase):
    def setUp(self):
        self.toy = OwnPointsToy(DESIGNS["clustered"](32), (0.2, 1.5))
        self.seeds = range(3)
        self.Y = self.toy.measure(self.toy.truths(self.seeds), self.seeds)
        self.known = InputRange(LengthscaleList.fixed((0.2, 1.5)), np.array([0.3]),
                                np.array([0.1]))
        self.prior = StackedBiasPrior([self.toy.kernel], SummedConstraint(), self.toy.points)

    def test_theta_is_one(self):
        """Average of gradient x bias over the measured points is zero."""
        z, g = self.toy.bias(self.seeds, self.toy.X), self.toy.scaled_gradient(self.toy.THETA)
        np.testing.assert_allclose(z @ g[:, 0] / 32, 0, atol=1e-8)

    def test_likelihood(self):
        """With one grid point: the same J as the big covariance matrix."""
        likelihood = self.toy.likelihood(SummedConstraint(), self.toy.points)
        output = InputsOnGrid(self.toy.X, self.toy.points, self.known)
        for t in (np.array([0.9]), np.array([1.05])):
            e = output.at(self.toy.residual(self.Y, t), self.toy.scaled_gradient(t))
            np.testing.assert_allclose(SharedSet().log_evidence([e], SummedConstraint()),
                                       likelihood(self.Y, t), rtol=1e-7)

    def test_prediction(self):
        """Known t and hyperparameters: plain GP regression with the conditioned kernel."""
        toy, t, x = self.toy, np.array([1.02]), OperatingRegion(2).spread(16, seed=3)
        n, G = len(toy.X), toy.scales.scaled(toy.model.gradient(toy.X, t))
        C = self.prior.covariance(np.vstack([toy.X, x]), G)
        weights = np.linalg.solve(C[:n, :n] + 0.01 * np.eye(n), C[:n, n:])
        p = OwnPointsCalibration(toy, self.known, self.Y, t, draws=2).predict_bias(x)
        np.testing.assert_allclose(p.mean, toy.residual(self.Y, t) @ weights, atol=1e-8)
        np.testing.assert_allclose(p.sd**2, np.tile(np.diag(C[n:, n:] - C[n:, :n] @ weights),
                                                    (3, 1)), atol=1e-8)

    def test_lengthscales(self):
        """Every list stays in the range; `shared` gives equal numbers."""
        lists = LengthscaleList.per_input(3, 64), LengthscaleList.shared(3)
        for v in (a.vectors for a in lists):
            self.assertEqual(v.shape[1], 3)
            self.assertTrue(np.all((v >= LengthscaleList.LOW) & (v <= LengthscaleList.HIGH)))
        self.assertTrue(np.all(lists[1].vectors == lists[1].vectors[:, :1]))

    def test_many_grid_points_one_by_one(self):
        """The grid gives, point by point, what a grid with that single point gives."""
        t, vectors = np.array([1.0]), np.array([[0.1, 0.5], [0.7, 0.2]])
        args = self.toy.residual(self.Y, t), self.toy.scaled_gradient(t)
        grid = InputRange(LengthscaleList(vectors), np.array([0.2, 0.5]), np.array([0.05, 0.3]))
        every = InputsOnGrid(self.toy.X, self.toy.points, grid).at(*args)
        for k in range(8):
            sd, v, noise = grid.unpack(np.array([k]))
            one = InputRange(LengthscaleList(vectors[v]), sd, noise)
            e = InputsOnGrid(self.toy.X, self.toy.points, one).at(*args)
            np.testing.assert_allclose(every.log_likelihood[:, k], e.log_likelihood[:, 0])
            np.testing.assert_allclose(every.pulls.covariance[k], e.pulls.covariance[0],
                                       atol=1e-12)


if __name__ == "__main__":
    unittest.main()
