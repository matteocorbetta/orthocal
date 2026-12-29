import pytest
import torch
from botorch.acquisition import (
    LogExpectedImprovement,
    qLogExpectedImprovement,
    qLogNoisyExpectedImprovement,
    qUpperConfidenceBound,
)
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from botorch.sampling import SobolQMCNormalSampler

from orthocal import (
    AveragedHyperparameters,
    FittedHyperparameters,
    FixedHyperparameters,
    OrthogonalBias,
)
from orthocal.adapters.botorch import OrthogonalObjective


def sampler():
    return SobolQMCNormalSampler(torch.Size([32]), seed=0)


@pytest.fixture(scope="module")
def objective(problem, runs, emulator):
    return OrthogonalObjective(problem.bias, emulator, *runs)


# ---- the score --------------------------------------------------------------------
def test_scores_are_the_log_marginals_at_the_runs(problem, runs):
    """With the exact gradient."""
    T, curves = runs
    objective = OrthogonalObjective(problem.bias, problem.gradient, T, curves)
    assert objective.directions.imposed.all()
    for t, curve, score in zip(T, curves, objective.scores):
        expected = problem.bias.given(problem.gradient(t)).log_marginal(curve)
        assert score.item() == pytest.approx(expected.item(), rel=1e-8)


def test_log_prior_is_added(problem, runs, emulator, objective):
    def log_prior(t):
        return -5 * t.square().sum(dim=-1)

    with_prior = OrthogonalObjective(problem.bias, emulator, *runs, log_prior=log_prior)
    torch.testing.assert_close(with_prior.scores, objective.scores + log_prior(runs[0]))


def test_no_directions_is_kennedy_ohagan(problem, runs, emulator):
    found = OrthogonalObjective(problem.bias, emulator, *runs, tolerance=float("inf"))
    without = problem.bias.given(torch.empty(problem.N, problem.Q, 0))
    torch.testing.assert_close(found.scores, without.log_marginal(runs[1]))


def test_bias_at(problem, objective):
    posterior = objective.bias_at(problem.THETA).posterior(
        torch.tensor([0.25, 0.7]), problem.model(problem.THETA))
    assert posterior.mean.shape == (2, problem.Q)


def test_hyperparameters_are_fitted_by_default(problem, runs, emulator):
    """The noise is 0.02 units, the bias about 0.1 units."""
    bias = OrthogonalBias(problem.x, problem.y)
    objective = OrthogonalObjective(bias, emulator, *runs)
    found = objective.bias.hyperparameters
    assert isinstance(found, FixedHyperparameters)
    assert isinstance(bias.hyperparameters, FittedHyperparameters)          # not changed
    assert objective.scores.isfinite().all()


# ---- redundant parameters ---------------------------------------------------------
def test_averaged_at_the_end(problem, runs, emulator):
    """The same calls as with one set, and J can be differentiated."""
    bias = OrthogonalBias(problem.x, problem.y, AveragedHyperparameters(draws=64))
    objective = OrthogonalObjective(bias, emulator, *runs)
    assert objective.scores.shape == (20,)
    t = (problem.THETA + torch.tensor([[0.0], [0.1]])).requires_grad_()

    def score(t):
        return objective(emulator.posterior(t).mean.flatten(-1), t)

    assert torch.autograd.gradcheck(score, t, eps=1e-5, atol=1e-2, rtol=1e-2)
    posterior = objective.bias_at(problem.THETA).posterior(
        torch.tensor([0.25, 0.7]), problem.model(problem.THETA))
    assert posterior.mean.shape == (2, problem.Q)


def test_a_redundant_direction_is_dropped(redundant):
    T, curves = redundant.runs(20)
    objective = OrthogonalObjective(redundant.bias, redundant.emulator(T, curves), T, curves)
    assert objective.directions.imposed.tolist() == [False, True, True]
    move = objective.directions.dropped[:, 0]
    assert move[2] / move[0] == pytest.approx(-1, abs=0.1)
    exact = OrthogonalObjective(redundant.bias, redundant.gradient, T, curves)
    best = exact.scores.topk(5).indices
    impose_all = OrthogonalObjective(redundant.bias, redundant.emulator(T, curves), T, curves,
                                     tolerance=0.0)

    def error(o):
        return (o.scores - exact.scores)[best].abs().max()

    assert error(objective) < error(impose_all)


# ---- with BoTorch -----------------------------------------------------------------
def acquisitions(emulator, T, objective):
    return {
        "qLogEI": qLogExpectedImprovement(emulator, best_f=objective.scores.max(),
                                          sampler=sampler(), objective=objective),
        "qLogNEI": qLogNoisyExpectedImprovement(emulator, X_baseline=T, sampler=sampler(),
                                                objective=objective),
        "qUCB": qUpperConfidenceBound(emulator, beta=0.2, sampler=sampler(), objective=objective),
    }


@pytest.mark.parametrize("name", ["qLogEI", "qLogNEI", "qUCB"])
def test_acquisitions_and_their_derivative(problem, runs, emulator, objective, name):
    """3 batches of 2 values of t. The derivative goes through the curves and the gradient."""
    acquisition = acquisitions(emulator, runs[0], objective)[name]
    offsets = torch.randn(3, 2, 3, generator=torch.Generator().manual_seed(0), dtype=torch.double)
    X = (problem.THETA + 0.1 * offsets).requires_grad_()
    value = acquisition(X)
    assert value.shape == (3,)
    value.sum().backward()
    step = 1e-6 * offsets
    with torch.no_grad():
        slope = (acquisition(X + step) - acquisition(X - step)).sum() / 2
    assert (X.grad * step).sum().item() == pytest.approx(slope.item(), rel=1e-3)


@pytest.mark.parametrize("route", ["curves", "score"])
def test_a_short_search(problem, route):
    """From 10 runs, 8 more: the best score must come close to the highest possible one."""
    T, curves = problem.runs(10)
    exact = OrthogonalObjective(problem.bias, problem.gradient, T, curves)
    line = problem.THETA + 0.05 * torch.randn(4000, 3, dtype=torch.double,
                                              generator=torch.Generator().manual_seed(0))
    highest, before = exact(problem.model(line), line).max(), exact.scores.max()
    torch.manual_seed(0)
    for _ in range(8):
        emulator = problem.emulator(T, curves)
        objective = OrthogonalObjective(problem.bias, emulator, T, curves)
        if route == "curves":
            acquisition = qLogExpectedImprovement(emulator, best_f=objective.scores.max(),
                                                  sampler=sampler(), objective=objective)
        else:
            gap = objective.scores.max() - objective.scores
            u = -torch.log1p(gap / gap.median())[:, None]
            acquisition = LogExpectedImprovement(SingleTaskGP(T, u, torch.full_like(u, 1e-6)),
                                                 best_f=u.max())
        t, _ = optimize_acqf(acquisition, problem.BOUNDS, q=1, num_restarts=2, raw_samples=32)
        T, curves = torch.cat([T, t]), torch.cat([curves, problem.model(t)])
    after = exact(curves, T).max()
    assert highest - after < (3.0 if route == "curves" else 0.5 * (highest - before))


# ---- mistakes ---------------------------------------------------------------------
def test_mistakes_are_reported(problem, runs, emulator, objective):
    T, curves = runs
    with pytest.raises(ValueError, match="expected T"):
        OrthogonalObjective(problem.bias, emulator, T, curves[1:])
    with pytest.raises(ValueError, match="same value in all the runs"):
        OrthogonalObjective(problem.bias, emulator, T * torch.tensor([1.0, 0.0, 1.0]), curves)
    with pytest.raises(ValueError, match="depends on t"):
        objective(curves)
