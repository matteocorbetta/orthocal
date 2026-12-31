"""
Checks of multi_output_core.py and two_output_toy.py. Each one compares against something
computed in a different way.

Run with (one line):
    uv run --group examples python
        examples/studies/multioutput_objective/test_multi_output_core.py
"""

import unittest

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import multivariate_normal

from multi_output_core import (
    MultiOutputLikelihood,
    NoConstraint,
    OutputScales,
    SeparateConstraints,
    StackedBiasPrior,
    SummedConstraint,
    stack,
)
from two_output_toy import HeatedPipe, TwoOutputToy

from two_parameter_core import (  # isort: skip
    ConditionedKernel,
    ParameterMask,
    SquaredExponentialKernel,
    orthogonality_functionals,
)

RULES = (NoConstraint(), SeparateConstraints(), SummedConstraint())


class HeatedPipeOtherUnits(HeatedPipe):
    """The same pipe in Celsius and pascal."""

    def f(self, x, t):
        return super().f(x, t) * [1, 1e5] - [273.15, 0]

    def gradient(self, x, t):
        return super().gradient(x, t) * np.array([1, 1e5])[None, :, None]


class OneOutput:
    """The temperature alone, as the single-output model of unified_formulation/."""

    names = ("t",)

    def __init__(self, toy):
        self.toy = toy

    def gradient(self, x, t):
        return self.toy.scales.scaled(self.toy.model.gradient(x, t))[:, 0]


class TestMultiOutput(unittest.TestCase):
    def setUp(self):
        self.toy = TwoOutputToy()

    def test_gradient(self):
        toy, t, d = self.toy, np.array([0.8]), 1e-6
        slope = (toy.model.f(toy.x, t + d) - toy.model.f(toy.x, t - d)) / (2 * d)
        np.testing.assert_allclose(toy.model.gradient(toy.x, t)[:, :, 0], slope, atol=1e-6)

    def test_stack_order(self):
        curves = np.array([[1, 10], [2, 20], [3, 30]])
        self.assertEqual(stack(curves).tolist(), [1, 2, 3, 10, 20, 30])

    def test_separate_is_plumlee_for_each_output(self):
        """The first block must be the single-output orthogonal prior we already had."""
        toy, n = self.toy, len(self.toy.X)
        kernel = SquaredExponentialKernel(toy.BIAS_SD**2, toy.LENGTHSCALE)
        old = ConditionedKernel(kernel, orthogonality_functionals(
            OneOutput(toy), toy.measure, toy.theta, ParameterMask((True,))))(toy.X, toy.X)
        C = toy.prior(SeparateConstraints()).covariance(toy.X, toy.scaled_gradient(toy.theta))
        np.testing.assert_allclose(C[:n, :n], old, atol=1e-10)
        np.testing.assert_allclose(C[:n, n:], 0, atol=1e-12)

    def test_draws_satisfy_their_conditions(self):
        toy = self.toy
        G, w = toy.scaled_gradient(toy.theta)[:, :, 0], toy.measure.w
        pulls = {type(r): np.einsum("m,mq,nmq->nq", w, G, toy.draw_bias(r, range(20)))
                 for r in RULES}
        np.testing.assert_allclose(pulls[SeparateConstraints], 0, atol=1e-6)
        np.testing.assert_allclose(pulls[SummedConstraint].sum(axis=1), 0, atol=1e-6)
        self.assertGreater(np.abs(pulls[SummedConstraint]).max(), 0.05)     # but they do pull

    def test_theta_minimises_the_sum_only(self):
        toy = self.toy
        for truth in toy.truths(range(20)):
            loss = toy.loss(truth)

            def best(term):
                return minimize_scalar(lambda t: term(np.array([t])), bounds=(0.2, 2.5),
                                       method="bounded", options={"xatol": 1e-8}).x

            self.assertAlmostEqual(best(loss), 1.0, places=5)
            alone = [best(lambda t, j=j: loss.per_output(t)[j]) for j in (0, 1)]
            self.assertLess((alone[0] - 1) * (alone[1] - 1), 0)             # opposite sides

    def test_likelihood(self):
        toy, noise, t = self.toy, (0.02, 0.1), np.array([1.1])
        Y = toy.measure_noisily(toy.truths(range(3)), noise, range(3))
        for rule in RULES:
            C = toy.prior(rule).covariance(toy.X, toy.scaled_gradient(t))
            K = C + np.diag(np.repeat(np.square(noise), len(toy.X)))
            residual = [stack((y - toy.model.f(toy.X, t)) / toy.scales.s) for y in Y]
            np.testing.assert_allclose(toy.likelihood(rule, noise)(Y, t),
                                       multivariate_normal(cov=K).logpdf(residual), rtol=1e-8)

    def test_units_do_not_matter(self):
        toy, other = self.toy, HeatedPipeOtherUnits()
        Y = toy.measure_noisily(toy.truths(range(3)), (0.05, 0.1), range(3))
        scales = OutputScales.typical_size(other.f(toy.x, toy.theta))
        likelihood = MultiOutputLikelihood(
            other, toy.X, scales, toy.prior(SummedConstraint()), scales.s * [0.05, 0.1])
        t = np.array([0.9])
        np.testing.assert_allclose(likelihood(Y * [1, 1e5] - [273.15, 0], t),
                                   toy.likelihood(SummedConstraint(), (0.05, 0.1))(Y, t))

    def test_independent_kernels_per_output(self):
        """Each output may have its own kernel."""
        toy = self.toy
        kernels = [SquaredExponentialKernel(0.1, 0.2), SquaredExponentialKernel(0.4, 0.5)]
        R = StackedBiasPrior(kernels, NoConstraint(), toy.measure).covariance(
            toy.X, toy.scaled_gradient(toy.theta))
        n = len(toy.X)
        np.testing.assert_allclose(R[n:, n:], kernels[1](toy.X, toy.X))
        self.assertTrue(np.all(R[:n, n:] == 0))


if __name__ == "__main__":
    unittest.main()
