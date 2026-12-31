"""
Checks of bias_likelihood.py and bias_toy.py. Each one compares against something
computed in a different way.

Run with (one line):
    uv run --group examples python
        examples/studies/bias_hyperparameter_estimation/test_bias_likelihood.py
"""

import unittest

import numpy as np
from scipy.stats import multivariate_normal

from bias_likelihood import (
    MANY_PARAMETERS,
    BiasHyperparameters,
    BiasLikelihood,
    HyperparameterRange,
    MaximumLikelihood,
)
from bias_toy import BiasToy

from multi_parameter_calibration import CalibrationProblem  # isort: skip
from two_parameter_core import SquaredExponentialKernel  # isort: skip


class TestLikelihood(unittest.TestCase):
    """The formula, for one t."""

    def setUp(self):
        self.toy = BiasToy(n_data=17)
        self.psi = BiasHyperparameters(0.3, 0.15, 0.1)
        self.data = self.toy.draw(self.psi, seed=0)
        self.t = self.toy.theta + [0.1, -0.05]

    def test_agrees_with_scipy(self):
        """K written out with explicit loops, density from scipy."""
        likelihood = self.toy.likelihood(self.data, self.t, orthogonal=True)
        x, w, X = self.toy.x, self.toy.w, self.toy.X
        G = self.toy.gradient(self.t)
        r = SquaredExponentialKernel(0.3**2, 0.15)
        p = G.shape[1]
        h = np.array([[sum(w[j] * G[j, k] * r(X[i], x[j])[0, 0] for j in range(len(x)))
                       for k in range(p)] for i in range(len(X))])
        H = np.array([[np.sum(np.outer(w * G[:, a], w * G[:, b]) * r(x, x)) for b in range(p)]
                      for a in range(p)])
        K = r(X, X) - h @ np.linalg.solve(H, h.T) + 0.1**2 * np.eye(len(X))
        expected = multivariate_normal(self.toy.model(self.t), K).logpdf(self.data)
        self.assertAlmostEqual(likelihood(self.psi), expected, places=7)

    def test_agrees_with_gradient_study(self):
        """Same differences between two t as J of gradient_study, for both priors."""
        problem = CalibrationProblem(2, bias_lengthscale=0.15)
        setup = BiasLikelihood(problem.X, problem.xi, problem.w)
        psi = BiasHyperparameters(problem.BIAS_SD, 0.15, problem.NOISE_SD)
        a, b = problem.theta, problem.theta + 0.07
        for provider in (None, problem.toy.exact):
            def ours(t):
                G = None if provider is None else provider.gradient(problem.xi, t)
                return setup.at(problem.Y - problem.toy.clean.f(problem.X, t), G)(psi)
            self.assertAlmostEqual(ours(a) - ours(b),
                                   problem.J(provider, a) - problem.J(provider, b), places=7)

    def test_grid_agrees_with_formula(self):
        """The shortcut gives the same numbers as one Cholesky per psi."""
        grid = HyperparameterRange(size=(4, 5, 3))
        for orthogonal in (False, True):
            likelihood = self.toy.likelihood(self.data, self.t, orthogonal)
            surface = likelihood.on_grid(grid)
            for (i, j, k), value in np.ndenumerate(surface):
                sd, lengthscale, noise = (a[n] for a, n in zip(grid.axes, (i, j, k)))
                if noise > 0.05:                # below, K itself is close to singular
                    direct = likelihood(BiasHyperparameters(sd, lengthscale, noise))
                    self.assertLess(abs(value - direct), 1e-5 * max(1, abs(direct)))

    def test_only_the_space_of_the_gradients_matters(self):
        """Rescaling or mixing the parameters does not change the prior."""
        setup, G = self.toy.setup, self.toy.gradient(self.t)
        e = self.data - self.toy.model(self.t)
        mixed = G @ np.array([[2.0, 1.0], [0.0, 30.0]])
        self.assertAlmostEqual(setup.at(e, G)(self.psi), setup.at(e, mixed)(self.psi), places=6)


class TestOrthogonality(unittest.TestCase):
    """The orthogonal prior forbids the gradients, at every lengthscale we search."""

    def test_forbidden_directions_have_no_variance(self):
        toy = BiasToy(n_data=65)                # X = x, so C is the prior on the points of mu
        G = toy.gradient(toy.theta)
        A = toy.w[:, None] * G
        likelihood = toy.setup.at(np.zeros(65), G)
        for lengthscale in HyperparameterRange().axes[1]:
            R = SquaredExponentialKernel(1.0, lengthscale)(toy.x, toy.x)
            left = np.abs(A.T @ likelihood.shape(lengthscale) @ A).max()
            self.assertLess(left, 1e-6 * np.abs(A.T @ R @ A).max(), f"at {lengthscale:.3g}")

    def test_drawn_bias_is_orthogonal(self):
        toy = BiasToy(n_data=17)
        z = toy.draw_bias(BiasHyperparameters(0.3, 0.1, 0.1), np.random.default_rng(0))
        G = toy.gradient(toy.theta)
        self.assertLess(np.abs((toy.w * z) @ G).max(), 1e-9)
        self.assertGreater(np.sqrt(toy.w @ z**2), 0.05)


class TestManyParameters(unittest.TestCase):
    """With 8 parameters H is nearly singular. Is C still right on the range we use?"""

    def test_against_60_digits(self):
        try:
            import mpmath as mp
        except ImportError:
            self.skipTest("mpmath is not installed")
        toy, lengthscale = BiasToy(n_data=9, p=8), MANY_PARAMETERS.high.lengthscale
        G = toy.gradient(toy.theta)
        with mp.workdps(60):
            def r(a, b):
                return mp.matrix([[mp.exp(-(mp.mpf(float(u)) - mp.mpf(float(v))) ** 2
                                          / (2 * mp.mpf(lengthscale) ** 2)) for v in b]
                                  for u in a])
            A = mp.matrix((toy.w[:, None] * G).tolist())
            h = r(toy.X, toy.x) * A
            C = r(toy.X, toy.X) - h * mp.inverse(A.T * r(toy.x, toy.x) * A) * h.T
            exact = np.array(C.tolist(), dtype=float)
        ours = toy.setup.at(np.zeros(9), G).shape(lengthscale)
        # the bias has sd 0.3 and the noise 0.1 in the toys: compare 0.09 C with 0.01
        self.assertLess(0.09 * np.abs(ours - exact).max(), 0.1 * 0.01)


class TestFit(unittest.TestCase):
    """The estimate."""

    def test_no_neighbour_is_better(self):
        toy = BiasToy(n_data=33)
        truth = BiasHyperparameters(0.3, 0.1, 0.1)
        for seed in range(5):
            likelihood = toy.likelihood(toy.draw(truth, seed), toy.theta, orthogonal=True)
            fit = MaximumLikelihood().fit(likelihood)
            self.assertGreaterEqual(fit.log_likelihood, likelihood(truth))
            for step in np.vstack([np.eye(3), -np.eye(3)]) * 0.05:
                u = np.clip(fit.psi.to_log() + step, HyperparameterRange().low.to_log(),
                            HyperparameterRange().high.to_log())
                self.assertGreaterEqual(fit.log_likelihood + 1e-4,
                                        likelihood(BiasHyperparameters.from_log(u)))

    def test_recovers_the_truth_on_average(self):
        toy = BiasToy(n_data=65)
        truth = BiasHyperparameters(0.3, 0.1, 0.1)
        logs = [MaximumLikelihood().fit(toy.likelihood(toy.draw(truth, seed), toy.theta, True)
                                        ).psi.to_log() for seed in range(40)]
        ratio = np.exp(np.median(logs, axis=0) - truth.to_log())
        np.testing.assert_allclose(ratio, 1.0, atol=0.2)

    def test_edges_are_reported(self):
        search = HyperparameterRange()
        psi = BiasHyperparameters(0.3, search.high.lengthscale, 0.1)
        self.assertEqual(search.at_edge(psi).tolist(), [False, True, False])


if __name__ == "__main__":
    unittest.main()
