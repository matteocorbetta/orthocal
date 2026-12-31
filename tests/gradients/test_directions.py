import pytest
import torch

from orthocal.gradients import FaintDirections

WIDTH = torch.tensor([2.0, 0.01, 50.0], dtype=torch.double)


@pytest.fixture
def gradients():
    """At 4 t, 10 points, 2 outputs. Every parameter has an effect of about 1 over its range."""
    rng = torch.Generator().manual_seed(0)
    return torch.randn(4, 10, 2, 3, generator=rng, dtype=torch.double) / WIDTH


def test_nothing_is_dropped_if_all_parameters_matter(gradients):
    directions = FaintDirections().examine(gradients, WIDTH)
    assert directions.imposed.all()
    assert torch.linalg.matrix_rank(directions.kept) == 3


def test_two_parameters_that_do_the_same(gradients):
    """Only t1 / 2 + 100 t2 matters. The estimated gradient has an error of 1%."""
    gradients[..., 1] = gradients[..., 0] * WIDTH[0] / WIDTH[1]
    error = 0.01 * torch.randn(gradients.shape, generator=torch.Generator().manual_seed(1)) / WIDTH
    directions = FaintDirections().examine(gradients + error, WIDTH)
    assert directions.imposed.tolist() == [False, True, True]
    move = directions.dropped[:, 0] / WIDTH                 # as fractions of the ranges
    assert move[1] / move[0] == pytest.approx(-1, abs=0.05)
    assert abs(move[2] / move[0]) < 0.05
    assert str(directions).startswith("dropped")


def test_a_parameter_that_does_nothing(gradients):
    gradients[..., 2] *= 1e-3
    directions = FaintDirections().examine(gradients, WIDTH)
    assert directions.imposed.tolist() == [False, True, True]
    assert (directions.dropped[:, 0] / WIDTH).abs().argmax() == 2


def test_one_output_that_reacts_is_enough(gradients):
    gradients[:, :, 0, 2] = 0.0
    assert FaintDirections().examine(gradients, WIDTH).imposed.all()


@pytest.mark.parametrize("tolerance, kept", [(0.0, 3), (float("inf"), 0)])
def test_impose_all_or_none(gradients, tolerance, kept):
    gradients[..., 2] = 0.0
    assert FaintDirections(tolerance).examine(gradients, WIDTH).kept.shape == (3, kept)


def test_no_effect_at_all_is_reported(gradients):
    with pytest.raises(ValueError, match="no parameter moves any output"):
        FaintDirections().examine(0 * gradients, WIDTH)
