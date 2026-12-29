import pytest
import torch
from botorch.models import ModelListGP, SingleTaskGP

from orthocal.adapters.botorch.gradient import EmulatorGradient

STEP = 1e-5


@pytest.fixture
def t():
    rng = torch.Generator().manual_seed(1)
    return torch.rand(4, 2, 3, generator=rng, dtype=torch.double) - 0.5


def by_differences(emulator, t):
    """df/dt of the emulator's mean, one parameter at a time."""
    def mean(t):
        with torch.no_grad():
            return emulator.posterior(t[..., None, :]).mean[..., 0, :]
    return torch.stack([(mean(t + d) - mean(t - d)) / (2 * STEP)
                        for d in STEP * torch.eye(3, dtype=torch.double)], dim=-1)


def test_it_is_the_derivative_of_the_mean(problem, emulator, t):
    found = EmulatorGradient(emulator, problem.N, problem.Q)(t)
    assert found.shape == (4, 2, problem.N, problem.Q, 3)
    assert not found.requires_grad
    torch.testing.assert_close(found.flatten(-3, -2), by_differences(emulator, t),
                               rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("kind", ["plain inputs", "one model per output"])
def test_other_emulators(problem, runs, t, kind):
    T, curves = runs
    if kind == "plain inputs":
        emulator = SingleTaskGP(T, curves)
    else:
        emulator = ModelListGP(*[SingleTaskGP(T, c[:, None]) for c in curves.T])
    found = EmulatorGradient(emulator, problem.N, problem.Q)(t)
    torch.testing.assert_close(found.flatten(-3, -2), by_differences(emulator, t),
                               rtol=1e-4, atol=1e-4)


def test_it_is_close_to_the_model(problem, emulator, t):
    found, exact = EmulatorGradient(emulator, problem.N, problem.Q)(t), problem.gradient(t)
    error = (found - exact).square().sum(dim=(0, 1, 2)) / exact.square().sum(dim=(0, 1, 2))
    assert error.max() < 0.2**2


def test_it_can_be_differentiated_again(problem, emulator, t):
    gradient, direction = EmulatorGradient(emulator, problem.N, problem.Q), torch.ones(3)
    t = t[0, 0].clone().requires_grad_()
    gradient(t).square().sum().backward()
    moved = [gradient(t.detach() + s * STEP * direction).square().sum() for s in (1, -1)]
    assert t.grad.sum().item() == pytest.approx(((moved[0] - moved[1]) / (2 * STEP)).item(),
                                                rel=1e-4)


def test_wrong_number_of_outputs_is_reported(problem, emulator):
    with pytest.raises(ValueError, match="24 outputs"):
        EmulatorGradient(emulator, problem.N, 3)
