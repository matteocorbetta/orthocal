import pytest
import torch
from botorch.acquisition import (
    LogExpectedImprovement,
    qLogExpectedImprovement,
    qLogNoisyExpectedImprovement,
    qUpperConfidenceBound,
)
from botorch.models import ModelListGP, SingleTaskGP
from botorch.optim import optimize_acqf
from botorch.sampling import SobolQMCNormalSampler

from orthocal import ObjectiveFunction, OrthogonalBias
from orthocal.adapters.botorch import OrthogonalObjective


def sampler():
    return SobolQMCNormalSampler(torch.Size([32]), seed=0)


@pytest.fixture(scope="module")
def objective(problem, runs, emulator):
    return OrthogonalObjective(problem.bias, emulator, *runs)


# ---- the translation --------------------------------------------------------------
@pytest.fixture
def t():
    rng = torch.Generator().manual_seed(1)
    return torch.rand(4, 2, 3, generator=rng, dtype=torch.double) - 0.5


def by_differences(emulator, t, step=1e-5):
    """df/dt of the emulator's mean, one parameter at a time."""
    def mean(t):
        with torch.no_grad():
            return emulator.posterior(t[..., None, :]).mean[..., 0, :]
    return torch.stack([(mean(t + d) - mean(t - d)) / (2 * step)
                        for d in step * torch.eye(3, dtype=torch.double)], dim=-1)


@pytest.mark.parametrize("kind", ["scaled inputs", "plain inputs", "one model per output"])
def test_gradient_of_an_emulator(problem, runs, emulator, t, kind):
    T, curves = runs
    if kind == "plain inputs":
        emulator = SingleTaskGP(T, curves)
    elif kind == "one model per output":
        emulator = ModelListGP(*[SingleTaskGP(T, c[:, None]) for c in curves.T])
    found = OrthogonalObjective(problem.bias, emulator, T, curves).gradient(t)
    torch.testing.assert_close(found.flatten(-3, -2), by_differences(emulator, t),
                               rtol=1e-4, atol=1e-4)


def test_gradient_of_the_emulator_is_close_to_the_model(problem, objective, t):
    found, exact = objective.gradient(t), problem.gradient(t)
    error = (found - exact).square().sum(dim=(0, 1, 2)) / exact.square().sum(dim=(0, 1, 2))
    assert error.max() < 0.2**2


def test_it_is_the_objective_function_of_the_core(problem, runs):
    """The same J, directions and bias, with a gradient given by the user."""
    T, curves = runs
    found = OrthogonalObjective(problem.bias, problem.gradient, T, curves)
    core = ObjectiveFunction(problem.bias, problem.gradient, T, curves)
    torch.testing.assert_close(found(curves, T), core(curves, T))
    torch.testing.assert_close(found.scores, core.scores)
    torch.testing.assert_close(found.directions.kept, core.directions.kept)
    torch.testing.assert_close(found.bias_at(T[0]).log_marginal(curves[0]), core.scores[0])
    assert found.bias is problem.bias


# ---- redundant parameters ---------------------------------------------------------
def test_a_redundant_direction_is_dropped(redundant, emulate):
    T, curves = redundant.runs(20)
    objective = OrthogonalObjective(redundant.bias, emulate(T, curves), T, curves)
    assert objective.directions.imposed.tolist() == [False, True, True]
    move = objective.directions.dropped[:, 0]
    assert move[2] / move[0] == pytest.approx(-1, abs=0.1)
    exact = OrthogonalObjective(redundant.bias, redundant.gradient, T, curves)
    best = exact.scores.topk(5).indices
    impose_all = OrthogonalObjective(redundant.bias, emulate(T, curves), T, curves,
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
def test_a_short_search(problem, emulate, route):
    """From 10 runs, 8 more: the best score must come close to the highest possible one."""
    T, curves = problem.runs(10)
    exact = OrthogonalObjective(problem.bias, problem.gradient, T, curves)
    line = problem.THETA + 0.05 * torch.randn(4000, 3, dtype=torch.double,
                                              generator=torch.Generator().manual_seed(0))
    highest, before = exact(problem.model(line), line).max(), exact.scores.max()
    torch.manual_seed(0)
    for _ in range(8):
        emulator = emulate(T, curves)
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


def test_single_precision(problem, runs):
    """Runs and emulator in float32, torch's default: one full turn of the search."""
    T, curves = (v.float() for v in runs)
    emulator = SingleTaskGP(T, curves)
    objective = OrthogonalObjective(OrthogonalBias(problem.x.float(), problem.y.float()),
                                    emulator, T, curves)
    acquisition = qLogExpectedImprovement(emulator, best_f=objective.scores.max(),
                                          sampler=sampler(), objective=objective)
    t, value = optimize_acqf(acquisition, problem.BOUNDS.float(), q=1, num_restarts=2,
                             raw_samples=16)
    assert t.dtype == torch.float
    assert t.isfinite().all() and value.isfinite()


# ---- mistakes ---------------------------------------------------------------------
def test_mistakes_are_reported(problem, runs, objective):
    T, curves = runs
    with pytest.raises(ValueError, match="depends on t"):
        objective(curves)
    with pytest.raises(ValueError, match="curves of shape"):
        OrthogonalObjective(problem.bias, SingleTaskGP(T, curves[:, :5]), T, curves)
