"""
Checks of hyperparameter_treatment.py, each against another way to compute the same.

Run with (one line):
    uv run --group examples python
        examples/studies/bias_hyperparameter_estimation/test_hyperparameter_treatment.py
"""

import unittest

import numpy as np
from scipy.stats import qmc

from bias_likelihood import BiasHyperparameters, HyperparameterRange, MaximumLikelihood
from bias_toy import BiasToy
from hyperparameter_treatment import (
    AverageOver,
    KnownHyperparameters,
    RefitAtEachT,
    SharedEstimate,
)

TRUTH = BiasHyperparameters(0.3, 0.1, 0.1)


class TestTreatments(unittest.TestCase):

    def setUp(self):
        self.toy = BiasToy(n_data=17)
        self.Y = np.array([self.toy.draw(TRUTH, seed) for seed in range(3)])
        self.T = self.toy.theta + np.array([[0, 0], [0.03, -0.02], [0.2, 0.1]])
        self.candidates = [self.toy.likelihood(self.Y, t, orthogonal=True) for t in self.T]
        self.ranges = (HyperparameterRange(), HyperparameterRange().with_known_noise(0.1))

    def test_refit_agrees_with_the_optimiser(self):
        """Never above the true maximum, and little below. Near the true t and far from it,
        for both priors: the likelihood can have long ridges and cliffs."""
        for n_data, lengthscale in ((9, 0.1), (17, 0.03), (17, 0.4)):
            toy = BiasToy(n_data)
            Y = toy.draw(BiasHyperparameters(0.3, lengthscale, 0.1), seed=1)
            for shift in ([0, 0], [0.02, -0.02], [-0.3, 0.1], [0.6, 0], [-1.2, -0.8]):
                for orthogonal in (True, False):
                    for search in self.ranges:
                        one = toy.likelihood(Y, toy.theta + shift, orthogonal)
                        gap = (MaximumLikelihood(search).fit(one).log_likelihood
                               - RefitAtEachT(search).log_evidence([one])[0])
                        self.assertGreater(gap, -1e-3)
                        self.assertLess(gap, 0.25)

    def test_average_agrees_with_random_points(self):
        """The same integral with 2^14 scattered values of psi instead of a grid."""
        for search in self.ranges:
            low, high = search.low.to_log(), search.high.to_log()
            U = low + (high - low) * qmc.Sobol(3, rng=0).random_base2(14)
            one = self.toy.likelihood(self.Y[0], self.T[1], orthogonal=True)
            values = np.array([one(BiasHyperparameters.from_log(u)) for u in U])
            expected = values.max() + np.log(np.mean(np.exp(values - values.max())))
            self.assertAlmostEqual(AverageOver(search).log_evidence([one])[0], expected, delta=0.05)

    def test_shared_uses_the_best_pair(self):
        shared = SharedEstimate()
        J = shared.log_evidence(self.candidates)
        refit = np.array([[MaximumLikelihood().fit(c.data_set(k)).log_likelihood
                           for k in range(3)] for c in self.candidates])
        np.testing.assert_allclose(J.max(axis=0), refit.max(axis=0), atol=1e-6)
        self.assertTrue(np.all(J <= refit + 1e-6))      # nobody does better than its own best

    def test_one_data_set_or_many(self):
        """Several data sets at once give the same as one at a time."""
        for treatment in (KnownHyperparameters(TRUTH), RefitAtEachT(), SharedEstimate(),
                          AverageOver()):
            together = treatment.log_evidence(self.candidates)
            alone = treatment.log_evidence([c.data_set(1) for c in self.candidates])
            np.testing.assert_allclose(together[:, 1], alone, rtol=1e-9)

    def test_known_noise_is_used(self):
        for psi in SharedEstimate(self.ranges[1]).estimate(self.candidates):
            self.assertAlmostEqual(psi.noise_sd, 0.1, places=12)


if __name__ == "__main__":
    unittest.main()
