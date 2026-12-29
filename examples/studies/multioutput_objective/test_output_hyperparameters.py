"""
Checks of output_hyperparameters.py. Each one compares against something computed in a
different way.

Run with (one line):
    uv run --group examples python
        examples/studies/multioutput_objective/test_output_hyperparameters.py
"""

import unittest

import numpy as np
from scipy.special import logsumexp

from multi_output_core import NoConstraint, SeparateConstraints, SummedConstraint
from output_hyperparameters import (
    BiasHyperparameters,
    EveryPair,
    HyperparameterRange,
    OutputEvidence,
    OutputOnGrid,
    OwnSets,
    SharedSet,
    known,
)
from two_output_toy import TwoOutputToy, Waves

RULES = (NoConstraint(), SeparateConstraints(), SummedConstraint())
#: (sd, lengthscale) of the bias and noise, for each output
DIFFERENT = (((0.1, 0.4), (0.4, 0.15)), (0.02, 0.15))
COARSE = HyperparameterRange(size=(10, 8, 8))


def evidence(toy, Y, t, grids) -> list[OutputEvidence]:
    e, G = toy.scaled_residual(Y, t), toy.scaled_gradient(t)
    return [OutputOnGrid(toy.X, toy.measure, grid).at(e[:, :, j], G[:, j])
            for j, grid in enumerate(grids)]


def data(toy, noise, seeds=range(4)):
    return toy.measure_noisily(toy.truths(seeds), noise, seeds)


class TestOutputHyperparameters(unittest.TestCase):
    def test_pulls_give_the_same_likelihood(self):
        """One output at a time, or one big matrix: the same number. Also for q = 3, p = 2."""
        bias, noise = DIFFERENT
        three = ((0.1, 0.4), (0.4, 0.15), (0.2, 0.2)), (0.05, 0.15, 0.1)
        for toy, sds, t in (
                (TwoOutputToy(bias=bias), noise, np.array([1.1])),
                (TwoOutputToy(theta=(1.0, 0.5), bias=three[0], model=Waves(3, 2)), three[1],
                 np.array([1.1, 0.4]))):
            Y = data(toy, sds)
            grids = [known(BiasHyperparameters(r.sigma2**0.5, r.lengthscale, s))
                     for r, s in zip(toy.kernels, sds)]
            outputs = evidence(toy, Y, t, grids)
            for rule in RULES:
                expected = toy.likelihood(rule, sds)(Y, t)
                for treatment in (OwnSets(2), SharedSet()):
                    np.testing.assert_allclose(treatment.log_evidence(outputs, rule), expected,
                                               rtol=1e-7)

    def test_sampled_average_against_every_pair(self):
        """At good and at wrong t, also where one output has to take the blame."""
        for bias, noise in (DIFFERENT, (((0.25, 0.2),) * 2, (0.1, 0.02))):
            toy = TwoOutputToy(bias=bias)
            Y = data(toy, noise)
            for t in (0.7, 0.95, 1.0, 1.05, 1.3):
                outputs = evidence(toy, Y, np.array([t]), [COARSE] * 2)
                expected = EveryPair().log_evidence(outputs, SummedConstraint())
                for sweeps in (1, 2):
                    sampled = OwnSets(4096, sweeps).log_evidence(outputs, SummedConstraint())
                    np.testing.assert_allclose(sampled, expected, atol=0.1)

    def test_more_outputs_and_parameters(self):
        """q = 4, p = 2: two independent sets of random numbers must agree."""
        toy = TwoOutputToy(theta=(1.0, 0.5), bias=((0.25, 0.2),) * 4, model=Waves(4, 2))
        Y = data(toy, (0.1,) * 4)
        for t, tolerance in (([1.0, 0.5], 0.1), ([1.1, 0.5], 0.3), ([1.5, 0.0], 1.0)):
            outputs = evidence(toy, Y, np.array(t), [COARSE] * 4)
            a, b = (OwnSets(8192, seed=seed).log_evidence(outputs, SummedConstraint())
                    for seed in (0, 1))
            np.testing.assert_allclose(a, b, atol=tolerance)

    def test_separate_rule_needs_no_samples(self):
        """The exact product against the average over all pairs."""
        toy = TwoOutputToy()
        outputs = evidence(toy, data(toy, (0.1, 0.1)), np.array([1.05]), [COARSE] * 2)
        rule = SeparateConstraints()
        single = [logsumexp(o.log_likelihood + o.log_prior + rule.log_correction([o.pulls]), axis=1)
                  for o in outputs]
        np.testing.assert_allclose(OwnSets().log_evidence(outputs, rule), sum(single))

    def test_typical_values_of_a_known_grid(self):
        toy, psi = TwoOutputToy(), BiasHyperparameters(0.25, 0.2, 0.1)
        grids = [known(psi)] * 2
        outputs = evidence(toy, data(toy, (0.1, 0.1)), toy.theta, grids)
        typical = OwnSets(4).combinations(outputs, SummedConstraint()).typical(grids)
        np.testing.assert_allclose(typical, np.broadcast_to([0.25, 0.2, 0.1], typical.shape))


if __name__ == "__main__":
    unittest.main()
