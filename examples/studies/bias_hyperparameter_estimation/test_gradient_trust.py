"""
Checks of gradient_trust.py and of estimated gradients in bias_likelihood.py.

Run with (one line):
    uv run --group examples python
        examples/studies/bias_hyperparameter_estimation/test_gradient_trust.py
"""

import unittest

import numpy as np

from bias_likelihood import (
    MANY_PARAMETERS,
    BiasHyperparameters,
    BiasLikelihood,
    HyperparameterRange,
)
from gradient_trust import TrustReport, lengthscale_probability
from hyperparameter_treatment import AverageOver

from constraint_regularizer import SoftConstraint  # isort: skip
from gradient_core import GPEmulatorGradient  # isort: skip
from multi_parameter_calibration import CalibrationProblem  # isort: skip


class TestEstimatedGradient(unittest.TestCase):

    def setUp(self):
        self.problem = pb = CalibrationProblem(4, bias_lengthscale=0.2)
        self.gradient = GPEmulatorGradient.from_runs(
            pb.toy.simulator, pb.toy.x, pb.toy.clustered_runs(pb.theta, 30, seed=0))
        self.setup = BiasLikelihood(pb.X, pb.xi, pb.w)

    def at(self, t, regularizer=SoftConstraint()):
        pb = self.problem
        return self.setup.at(pb.Y - pb.toy.clean.f(pb.X, t), self.gradient.gradient(pb.xi, t),
                             regularizer, lambda A: self.gradient.expected_error(pb.xi, A, t))

    def test_soft_constraint_agrees_with_gradient_study(self):
        pb, psi = self.problem, BiasHyperparameters(0.3, 0.2, 0.1)
        a, b = pb.theta, pb.theta + 0.05
        self.assertAlmostEqual(
            self.at(a)(psi) - self.at(b)(psi),
            pb.J(self.gradient, a, SoftConstraint()) - pb.J(self.gradient, b, SoftConstraint()),
            places=6)

    def test_eta_agrees_with_gradient_study(self):
        """gradient_study includes the bias sd; it must not matter."""
        pb = self.problem
        self.assertAlmostEqual(self.at(pb.theta).constraints(0.2).eta,
                               pb.expected_eta(self.gradient, pb.theta), places=6)

    def test_report(self):
        report = TrustReport.of(self.at(self.problem.theta), MANY_PARAMETERS)
        self.assertAlmostEqual(report.probability.sum(), 1.0)
        self.assertTrue(np.all(np.diff(report.eta[3:]) > 0))    # smoother bias, larger eta
        self.assertTrue(0 <= report.untrusted_share <= 1)

    def test_average_over_trusted_lengthscales(self):
        """The lengthscales left out have no influence, the others keep their weights."""
        likelihood = self.at(self.problem.theta)
        full, m = MANY_PARAMETERS, 6
        short = HyperparameterRange(high=BiasHyperparameters(5.0, full.axes[1][m - 1], 2.0),
                                    size=(16, m, 20))
        keep = np.arange(full.size[1]) < m
        surface = likelihood.on_grid(full)[:, keep]
        np.testing.assert_allclose(surface, likelihood.on_grid(short), rtol=1e-9)
        # by hand: half weight at the ends of the FULL range only
        half = [np.r_[0.5, np.ones(n - 2), 0.5] for n in full.size]
        w = np.einsum("i,j,k->ijk", half[0], half[1][keep], half[2])
        by_hand = np.log(np.sum(w * np.exp(surface)) / w.sum())
        self.assertAlmostEqual(AverageOver(full, keep).log_evidence([likelihood])[0], by_hand)
        self.assertAlmostEqual(AverageOver(full, keep | True).log_evidence([likelihood])[0],
                               AverageOver(full).log_evidence([likelihood])[0])

    def test_missing_error_is_reported(self):
        likelihood = self.setup.at(self.problem.Y, self.gradient.gradient(
            self.problem.xi, self.problem.theta), SoftConstraint())
        with self.assertRaises(ValueError):
            likelihood.shape(0.2)

    def test_data_prefer_the_true_lengthscale(self):
        """On average over data sets from the prior (exact gradient)."""
        from bias_toy import BiasToy
        toy = BiasToy(65)
        psi = BiasHyperparameters(0.3, 0.1, 0.1)
        p = np.mean([lengthscale_probability(toy.likelihood(toy.draw(psi, s), toy.theta, True),
                                             MANY_PARAMETERS) for s in range(20)], axis=0)
        best = MANY_PARAMETERS.axes[1][np.argmax(p)]
        self.assertLess(abs(np.log(best / 0.1)), 0.4)


if __name__ == "__main__":
    unittest.main()
