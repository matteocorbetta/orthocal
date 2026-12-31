"""ObjectiveFunction with a plain torch function as emulator: no BO package is needed."""

import pytest
import torch

from orthocal import (
    AveragedHyperparameters,
    CurveGradient,
    FittedHyperparameters,
    FixedHyperparameters,
    ObjectiveFunction,
    OrthogonalBias,
)


@pytest.fixture(scope="module")
def gradient(problem):
    return CurveGradient(problem.model, problem.N, problem.Q)


@pytest.fixture(scope="module")
def objective(problem, runs, gradient):
    return ObjectiveFunction(problem.bias, gradient, *runs)


def test_scores_are_the_log_marginals_at_the_runs(problem, runs):
    """With the exact gradient."""
    T, curves = runs
    objective = ObjectiveFunction(problem.bias, problem.gradient, T, curves)
    assert objective.directions.imposed.all()
    for t, curve, score in zip(T, curves, objective.scores):
        expected = problem.bias.given(problem.gradient(t)).log_marginal(curve)
        assert score.item() == pytest.approx(expected.item(), rel=1e-8)


def test_log_prior_is_added(problem, runs, gradient, objective):
    def log_prior(t):
        return -5 * t.square().sum(dim=-1)

    with_prior = ObjectiveFunction(problem.bias, gradient, *runs, log_prior=log_prior)
    torch.testing.assert_close(with_prior.scores, objective.scores + log_prior(runs[0]))


def test_no_directions_is_kennedy_ohagan(problem, runs, gradient):
    found = ObjectiveFunction(problem.bias, gradient, *runs, tolerance=float("inf"))
    without = problem.bias.given(torch.empty(problem.N, problem.Q, 0))
    torch.testing.assert_close(found.scores, without.log_marginal(runs[1]))


def test_bias_at(problem, objective):
    posterior = objective.bias_at(problem.THETA).posterior(
        torch.tensor([0.25, 0.7]), problem.model(problem.THETA))
    assert posterior.mean.shape == (2, problem.Q)


def test_hyperparameters_are_fitted_by_default(problem, runs, gradient):
    """The noise is 0.02 units, the bias about 0.1 units."""
    bias = OrthogonalBias(problem.x, problem.y)
    objective = ObjectiveFunction(bias, gradient, *runs)
    found = objective.bias.hyperparameters
    assert isinstance(found, FixedHyperparameters)
    assert isinstance(bias.hyperparameters, FittedHyperparameters)          # not changed
    assert objective.scores.isfinite().all()


def test_averaged_at_the_end(problem, runs, gradient):
    """The same calls as with one set, and J can be differentiated."""
    bias = OrthogonalBias(problem.x, problem.y, AveragedHyperparameters(draws=64))
    objective = ObjectiveFunction(bias, gradient, *runs)
    assert objective.scores.shape == (20,)
    t = (problem.THETA + torch.tensor([[0.0], [0.1]])).requires_grad_()

    def score(t):
        return objective(problem.model(t), t)

    assert torch.autograd.gradcheck(score, t, eps=1e-5, atol=1e-2, rtol=1e-2)
    posterior = objective.bias_at(problem.THETA).posterior(
        torch.tensor([0.25, 0.7]), problem.model(problem.THETA))
    assert posterior.mean.shape == (2, problem.Q)


def test_single_precision(problem, runs):
    """orthocal computes in double precision, whatever it is given."""
    (T, curves), x = runs, problem.x[:, 0]
    double = ObjectiveFunction(problem.bias, problem.gradient, T, curves)
    single = ObjectiveFunction(problem.bias, lambda t: problem.gradient(t.double()).float(),
                               T.float(), curves.float())
    assert single.scores.dtype == torch.double
    torch.testing.assert_close(single.scores, double.scores, rtol=1e-3, atol=1e-2)
    found, expected = (J.bias_at(T[0].to(kind)).posterior(x.to(kind), curves[0].to(kind)).mean
                       for J, kind in ((single, torch.float), (double, torch.double)))
    torch.testing.assert_close(found, expected, rtol=1e-3, atol=1e-3)


def test_mistakes_are_reported(problem, runs, gradient):
    T, curves = runs
    with pytest.raises(ValueError, match="expected T"):
        ObjectiveFunction(problem.bias, gradient, T, curves[1:])
    with pytest.raises(ValueError, match="same value in all the runs"):
        ObjectiveFunction(problem.bias, gradient, T * torch.tensor([1.0, 0.0, 1.0]), curves)
