"""CurveGradient with a plain torch function: no BO package is needed."""

import pytest
import torch

from orthocal.gradients import CurveGradient


@pytest.fixture
def gradient(problem):
    return CurveGradient(problem.model, problem.N, problem.Q)


@pytest.fixture
def t():
    rng = torch.Generator().manual_seed(1)
    return torch.rand(4, 2, 3, generator=rng, dtype=torch.double) - 0.5


def test_it_is_the_derivative(problem, gradient, t):
    found = gradient(t)
    assert found.shape == (4, 2, problem.N, problem.Q, 3)
    assert not found.requires_grad
    torch.testing.assert_close(found, problem.gradient(t))


def test_it_can_be_differentiated_again(gradient, t):
    assert torch.autograd.gradcheck(gradient, t[0].clone().requires_grad_())


def test_wrong_number_of_outputs_is_reported(problem, t):
    with pytest.raises(ValueError, match="curves of shape"):
        CurveGradient(problem.model, problem.N, 3)(t)
