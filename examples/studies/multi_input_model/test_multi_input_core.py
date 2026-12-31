"""
Checks of multi_input_core.py and operating_toy.py. Run with (one line):
    uv run --group examples python
        examples/studies/multi_input_model/test_multi_input_core.py
"""

from __future__ import annotations

import unittest

import numpy as np

from multi_input_core import KernelPerInput, OperatingRegion, equal_weights
from operating_toy import DESIGNS, HeatedPipe2, OperatingToy

from multi_output_core import StackedBiasPrior, SummedConstraint  # isort: skip
from two_parameter_core import SquaredExponentialKernel  # isort: skip


class TestKernel(unittest.TestCase):
    def test_one_input_is_the_old_kernel(self):
        x = np.linspace(0, 1, 7)
        np.testing.assert_allclose(KernelPerInput(0.3, [0.2])(x[:, None], x[:, None]),
                                   SquaredExponentialKernel(0.09, 0.2)(x, x))

    def test_a_long_lengthscale_switches_an_input_off(self):
        x = OperatingRegion(2).spread(16)
        np.testing.assert_allclose(KernelPerInput(1, [0.2, 1e6])(x, x),
                                   KernelPerInput(1, [0.2])(x[:, :1], x[:, :1]))


class TestRegion(unittest.TestCase):
    def test_averages(self):
        """Average of x1^2 x2 over the unit square: 1/6."""
        for points in (OperatingRegion(2).grid(30), OperatingRegion(2).spread(1024)):
            mu = equal_weights(points)
            self.assertAlmostEqual(mu.w @ (points[:, 0] ** 2 * points[:, 1]), 1 / 6, places=3)


class TestToy(unittest.TestCase):
    def setUp(self):
        self.toy = OperatingToy(DESIGNS["clustered"](32))

    def test_gradient(self):
        x, t, h = OperatingRegion(2).spread(16), np.array([0.8]), 1e-5
        difference = (HeatedPipe2().f(x, t + h) - HeatedPipe2().f(x, t - h)) / (2 * h)
        np.testing.assert_allclose(HeatedPipe2().gradient(x, t)[:, :, 0], difference, rtol=1e-7)

    def test_theta_of_the_region_is_one(self):
        """Average of gradient x bias over the region is zero, for every truth."""
        toy = self.toy
        z = toy.bias(range(5), toy.region.xi)
        g = toy.model.gradient(toy.region.xi, toy.THETA)[:, 0, 0]
        size = np.sqrt(np.mean(g**2) * np.mean(z**2, axis=1))
        np.testing.assert_allclose((z @ (toy.region.w * g)) / size, 0, atol=1e-6)

    def test_the_plant_does_not_depend_on_where_we_measure(self):
        x, other = OperatingRegion(2).spread(16, seed=5), OperatingToy(DESIGNS["spread"](32))
        np.testing.assert_allclose(self.toy.truths(range(3), x), other.truths(range(3), x))

    def test_bias_between_the_nodes(self):
        """The continued bias has the covariance of the prior, away from the nodes too."""
        toy, x = self.toy, OperatingRegion(2).spread(64, seed=5)
        prior = StackedBiasPrior([toy.kernel], SummedConstraint(), toy.region)
        G, M = toy.scales.scaled(toy.model.gradient(toy.region.xi, toy.THETA)), toy.between_nodes(x)
        np.testing.assert_allclose(M @ prior.covariance(toy.region.xi, G) @ M.T,
                                   prior.covariance(x, G), atol=1e-8)

    def test_best_for_points(self):
        """There the slope of the loss over the measured points is zero."""
        toy, T = self.toy, np.linspace(0.4, 1.8, 281)
        at_X = toy.truths(range(5))
        for y, theta in zip(at_X, toy.best_for_points(at_X, T)):
            t = np.array([theta])
            z, g = y - toy.model.f(toy.X, t)[:, 0], toy.model.gradient(toy.X, t)[:, 0, 0]
            self.assertLess(abs(z @ g) / np.linalg.norm(z) / np.linalg.norm(g), 1e-3)

    def test_points_leave_only_noise_along_the_gradient(self):
        """Why the lengthscales do not matter in 1c: C g = 0 at the measured points."""
        toy, t = self.toy, np.array([0.9])
        G = toy.scales.scaled(toy.model.gradient(toy.X, t))
        for lengthscales in ([0.1, 0.1], [0.5, 2.0]):
            prior = StackedBiasPrior([KernelPerInput(0.3, lengthscales)], SummedConstraint(),
                                     toy.points)
            np.testing.assert_allclose(prior.covariance(toy.X, G) @ G[:, 0, 0], 0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
