"""
Checks of stacked_gradient.py, multi_output_trust.py and phase_toy.py.

Run with (one line):
    uv run --group examples python
        examples/studies/multioutput_objective/test_stacked_gradient.py
"""

import unittest

import numpy as np
from scipy.stats import multivariate_normal

from multi_output_core import (
    SeparateConstraints,
    SummedConstraint,
    log_density_at_zero,
    stack,
)
from multi_output_trust import ConditionError, ConditionTrust, soften
from output_hyperparameters import BiasHyperparameters, OutputOnGrid, OwnSets, known
from phase_toy import SCENES, PartlyBlindScene
from stacked_gradient import constraints_at

from collinearity import CollinearityDiagnostic, DirectionProbe, Verdict  # isort: skip
from constraint_regularizer import DropRedundant  # isort: skip


class TestStackedGradient(unittest.TestCase):
    def test_exact_gradient(self):
        for scene in SCENES:
            toy, t, d = scene.toy(), np.array([0.4, 0.1]), 1e-6
            slope = [(toy.clean.f(toy.clean.rows, t + d * e)
                      - toy.clean.f(toy.clean.rows, t - d * e)) / (2 * d) for e in np.eye(2)]
            np.testing.assert_allclose(toy.long_gradient(t), np.transpose(slope), atol=1e-6)

    def test_outputs_are_balanced(self):
        """Both outputs react equally strongly to t."""
        for scene in SCENES:
            toy = scene.toy()
            effect = [np.sum(toy.measure.w @ toy.scaled_gradient(toy.theta)[:, j] ** 2)
                      for j in (0, 1)]
            self.assertAlmostEqual(effect[0] / effect[1], 1, places=1)

    def test_emulated_gradient_improves(self):
        toy = SCENES[0].toy()
        exact = toy.long_gradient(toy.theta)
        few, many = (np.abs(toy.emulator(n, 0).gradient(toy.clean.rows, toy.theta) - exact).max()
                     for n in (10, 60))
        self.assertLess(many, 0.1)
        self.assertLess(many, few)

    def test_expected_error_has_the_right_size(self):
        """Expected against actual error of the conditions, over 20 designs."""
        toy = SCENES[0].toy()
        prior, exact = toy.prior(SummedConstraint()), toy.long_gradient(toy.theta)
        ratio = []
        for seed in range(20):
            gp = toy.emulator(16, seed)
            G = gp.gradient(toy.clean.rows, toy.theta)
            actual = constraints_at(G, prior, [0, 1], true_gradient=exact).error
            expected = constraints_at(G, prior, [0, 1], provider=gp, t=toy.theta).error
            ratio.append(np.trace(actual) / np.trace(expected))
        self.assertTrue(0.2 < np.median(ratio) < 5, np.median(ratio))

    def test_sum_is_never_worse_than_the_worst_output(self):
        for scene in SCENES[:2]:
            toy = scene.toy()
            prior, exact = toy.prior(SummedConstraint()), toy.long_gradient(toy.theta)
            G = toy.emulator(16, 1).gradient(toy.clean.rows, toy.theta)
            both, first, second = (constraints_at(G, prior, o, true_gradient=exact).eta
                                   for o in ([0, 1], [0], [1]))
            self.assertLessEqual(both, max(first, second) * (1 + 1e-6))

    def test_diagnosis(self):
        """Only the shared blind spot is redundant. Alone, a blind output looks redundant."""
        for scene, expected in zip(SCENES, (0, 0, 1)):
            toy = scene.toy()
            gp = toy.emulator(40, 0)
            near = toy.theta + 0.2 * np.random.default_rng(0).standard_normal((20, 2))
            report = CollinearityDiagnostic(gp, toy.clean.rows, toy.clean.w, toy.box).examine(near)
            probe = DirectionProbe(toy.simulator, toy.clean.rows, toy.clean.w)
            self.assertEqual(probe.count_redundant(report, near[:3], 0.01), expected)
            if expected:
                kept = DropRedundant(report, 1, toy.box).kept[:, 0]
                self.assertAlmostEqual(abs(kept @ scene.active[:, 0]) / np.linalg.norm(kept), 1,
                                       places=3)
        first = SCENES[1].toy()
        gp = first.emulator(40, 0).outputs[0]
        alone = CollinearityDiagnostic(gp, np.arange(81), first.measure.w, first.box).examine(
            first.theta)
        self.assertIs(alone.weakest.verdict, Verdict.REDUNDANT)

    def test_directions_in_both_forms(self):
        """Conditions along one direction: big matrix, or one output at a time."""
        toy = SCENES[2].toy()
        rule, t = SummedConstraint(SCENES[2].active), np.array([0.35, -0.1])
        Y = toy.measure_noisily(toy.truths(range(3)), toy.noise, range(3))
        grids = [known(BiasHyperparameters(toy.BIAS_SD, toy.LENGTHSCALE, s)) for s in toy.noise]
        e, G = toy.scaled_residual(Y, t), toy.scaled_gradient(t)
        outputs = [OutputOnGrid(toy.X, toy.measure, g).at(e[:, :, j], G[:, j])
                   for j, g in enumerate(grids)]
        np.testing.assert_allclose(OwnSets(2).log_evidence(outputs, rule),
                                   toy.likelihood(rule, toy.noise)(Y, t), rtol=1e-7)

    def test_exactly_complementary(self):
        """If output 1 sees only t1 + t2 and output 2 only t1 - t2, the summed conditions say
        that each output does not pull along the direction it sees."""
        toy = SCENES[1].toy()
        z = toy.draw_bias(SummedConstraint(), range(5))
        pulls = np.einsum("m,mqp,nmq->nqp", toy.measure.w, toy.scaled_gradient(toy.theta), z)
        np.testing.assert_allclose(pulls, 0, atol=1e-6)
        self.assertEqual(SeparateConstraints().couples_outputs, False)


class TestFourParameters(unittest.TestCase):
    """phase_toy.PartlyBlindScene and multi_output_trust.py."""

    def setUp(self):
        self.toy = PartlyBlindScene(shared=True, strength=0.1).toy()
        self.gp = self.toy.emulator(40, 0)
        self.t = np.array([0.35, -0.1, 0.1, 0.3])
        self.grids = [known(BiasHyperparameters(*psi)) for psi in PartlyBlindScene.ROUGH]
        self.Y = self.toy.measure_noisily(self.toy.truths(range(2)), self.toy.noise, range(2))
        e, G = self.toy.scaled_residual(self.Y, self.t), self.gp.curves(self.t)
        self.outputs = [OutputOnGrid(self.toy.X, self.toy.measure, g).at(e[:, :, j], G[:, j])
                        for j, g in enumerate(self.grids)]
        self.errors = ConditionError(self.gp, self.grids, self.toy.measure).at(self.t)
        self.constraints = constraints_at(self.gp.gradient(self.toy.clean.rows, self.t),
                                          self.toy.prior(SummedConstraint()), [0, 1],
                                          provider=self.gp, t=self.t)

    def test_strength_of_the_weak_direction(self):
        """|G v| along t1 - t2 is `strength` times the effect of the others."""
        G = self.toy.scaled_gradient(self.toy.theta)
        effect = [np.einsum("m,mq->", self.toy.measure.w, (G @ v) ** 2) ** 0.5
                  for v in (PartlyBlindScene.WEAK[0], PartlyBlindScene.WEAK[1])]
        self.assertAlmostEqual(effect[0] / effect[1], 0.1, places=3)

    def test_error_and_eta(self):
        """One output at a time, or the long curve: the same error and the same eta."""
        np.testing.assert_allclose(sum(D[0] for D in self.errors), self.constraints.error,
                                   rtol=1e-8)
        trust = ConditionTrust(self.outputs, self.errors, SummedConstraint())
        self.assertAlmostEqual(float(trust.eta(np.array([0, 0]))) / self.constraints.eta, 1,
                               places=5)

    def test_soft_constraint(self):
        """Adding the error to the pulls, or replacing H by H + D in the big matrix."""
        toy, prior = self.toy, self.toy.prior(SummedConstraint())
        A = SummedConstraint().coefficients(self.gp.curves(self.t), toy.measure.w)
        h = prior.base(toy.X, toy.x) @ A
        H = A.T @ prior.base(toy.x, toy.x) @ A + self.constraints.error
        K = prior.base(toy.X, toy.X) - h @ np.linalg.solve(H, h.T)
        K += np.diag(np.repeat(np.square(toy.noise), len(toy.X)))
        residual = [stack(e) for e in toy.scaled_residual(self.Y, self.t)]
        np.testing.assert_allclose(
            OwnSets(2).log_evidence(soften(self.outputs, self.errors), SummedConstraint()),
            multivariate_normal(cov=K).logpdf(residual), rtol=1e-7)

    def test_density_at_zero(self):
        A = np.random.default_rng(0).standard_normal((5, 4, 4))
        C, m = A @ np.swapaxes(A, 1, 2) + np.eye(4), A[:, 0]
        expected = [multivariate_normal(a, c).logpdf(np.zeros(4)) for a, c in zip(m, C)]
        np.testing.assert_allclose(log_density_at_zero(m, C) - 2 * np.log(2 * np.pi), expected)


if __name__ == "__main__":
    unittest.main()
