"""OrthogonalBias and BiasGP, checked against the numpy code of the examples and against the
properties that define them."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from multi_input_core import KernelPerInput, equal_weights
from multi_output_core import StackedBiasPrior, SummedConstraint, stack
from torch.distributions import MultivariateNormal

from orthocal import FixedHyperparameters, OrthogonalBias

N, D, Q, P = 9, 3, 2, 2
BIAS_SD, LENGTHSCALES, NOISE_SD = [3.0, 0.2], [[0.4, 1.0, 2.0], [0.3, 3.0, 0.8]], [0.5, 0.05]
SCALES = torch.tensor([10.0, 0.5], dtype=torch.double)


@pytest.fixture
def case():
    """Random numbers of realistic size: two outputs in very different units."""
    rng = torch.Generator().manual_seed(0)

    def normal(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.double)

    x = torch.rand(N, D, generator=rng, dtype=torch.double)
    hyperparameters = FixedHyperparameters(BIAS_SD, LENGTHSCALES, NOISE_SD)
    y = normal(N, Q) * SCALES
    return SimpleNamespace(
        x=x, y=y, x_new=torch.rand(4, D, generator=rng, dtype=torch.double),
        hyperparameters=hyperparameters, bias=OrthogonalBias(x, y, hyperparameters, SCALES),
        curves=y + 0.3 * normal(5, N, Q) * SCALES,                  # at 5 different t
        gradient=normal(5, N, Q, P) * SCALES[:, None])


def reference_covariance(case, points: torch.Tensor, gradient: torch.Tensor) -> torch.Tensor:
    """Of the scaled bias at the measured points and at `points`, from the numpy code."""
    kernels = [KernelPerInput(sd / float(s), l) for sd, s, l in zip(BIAS_SD, SCALES, LENGTHSCALES)]
    prior = StackedBiasPrior(kernels, SummedConstraint(), equal_weights(case.x.numpy()))
    scaled = (gradient / SCALES[:, None]).numpy()
    return torch.as_tensor(prior.covariance(torch.cat([case.x, points]).numpy(), scaled))


def scaled_residual(case, curve: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(stack(((case.y - curve) / SCALES).numpy()))


def scaled_noise() -> torch.Tensor:
    return ((torch.tensor(NOISE_SD, dtype=torch.double) / SCALES) ** 2).repeat_interleave(N)


# ---- against the numpy code -------------------------------------------------------
def test_log_marginal_agrees_with_numpy(case):
    for curve, gradient in zip(case.curves, case.gradient):
        K = reference_covariance(case, case.x[:0], gradient) + torch.diag(scaled_noise())
        expected = (MultivariateNormal(torch.zeros(N * Q, dtype=torch.double), K)
                    .log_prob(scaled_residual(case, curve)) - N * SCALES.log().sum())
        found = case.bias.given(gradient).log_marginal(curve.flatten())
        assert found.item() == pytest.approx(expected.item(), rel=1e-9)


def test_posterior_agrees_with_numpy(case):
    curve, gradient, m = case.curves[0], case.gradient[0], len(case.x_new)
    C = reference_covariance(case, case.x_new, gradient)
    known = torch.arange((N + m) * Q) % (N + m) < N
    K = C[known][:, known] + torch.diag(scaled_noise())
    weights = torch.linalg.solve(K, C[known][:, ~known])
    unit = SCALES.repeat_interleave(m)
    mean = (scaled_residual(case, curve) @ weights) * unit
    covariance = (C[~known][:, ~known] - C[~known][:, known] @ weights) * unit * unit[:, None]

    found = case.bias.given(gradient).posterior(case.x_new, curve.flatten())
    assert found.mean.shape == found.stddev.shape == (m, Q)
    torch.testing.assert_close(found.mean.mT.flatten(), mean)
    torch.testing.assert_close(found.variance.mT.flatten(), covariance.diagonal())
    torch.testing.assert_close(found.lazy_covariance_matrix.to_dense(), covariance)


def test_agrees_with_numpy_on_the_heat_exchanger():
    """4 inputs, 4 parameters, 40 points: the toy of examples/studies/multi_input_model."""
    toy_module = pytest.importorskip("heat_exchanger_toy")
    from multi_output_core import MultiOutputLikelihood

    toy, one = toy_module.HeatExchangerToy(), range(1)
    Y = toy.measure_noisily(toy.truths(one), toy.noise, one)
    s = np.asarray(toy.scales.s)
    sds, lengthscales = zip(*toy.BIAS)
    bias = OrthogonalBias(toy.X, Y[0], FixedHyperparameters(
        np.asarray(sds) * s, np.asarray(lengthscales), np.asarray(toy.noise) * s), s)
    kernels = [KernelPerInput(sd, l) for sd, l in toy.BIAS]
    reference = MultiOutputLikelihood(
        toy.model, toy.X, toy.scales, StackedBiasPrior(kernels, SummedConstraint(), toy.measure),
        np.asarray(toy.noise) * s)
    T = np.random.default_rng(0).uniform(-1, 1, (6, 4))
    curves = np.stack([toy.model.f(toy.X, t).reshape(-1) for t in T])
    gradient = np.stack([toy.model.gradient(toy.X, t) for t in T])
    expected = np.array([reference(Y, t)[0] for t in T]) - len(toy.X) * np.log(s).sum()
    np.testing.assert_allclose(bias.given(gradient).log_marginal(curves), expected, rtol=1e-8)


# ---- what defines the bias GP -----------------------------------------------------
def test_the_bias_does_not_pull_on_the_parameters(case):
    """At the measured points, every draw of the bias satisfies the condition."""
    gradient = case.gradient[0]
    posterior = case.bias.given(gradient).posterior(case.x, case.curves[0].flatten())
    A = (gradient / SCALES[:, None] ** 2).movedim(1, 0).flatten(0, 1)       # all x, output 1, ...
    covariance = posterior.lazy_covariance_matrix.to_dense()
    b = posterior.mean.mT.flatten()
    assert (A.mT @ b).abs().max() < 1e-9 * (A.abs().mT @ b.abs()).max()
    assert (A.mT @ covariance @ A).abs().max() < 1e-9 * (A.abs().mT @ covariance.abs()
                                                         @ A.abs()).max()


def test_draws_of_the_bias(case):
    """At the measured points, where the covariance is singular."""
    posterior = case.bias.given(case.gradient[0]).posterior(case.x, case.curves[0].flatten())
    torch.manual_seed(0)
    draws = posterior.rsample(torch.Size([20000]))
    assert draws.shape == (20000, N, Q)
    assert ((draws.mean(0) - posterior.mean).abs() < 0.05 * posterior.stddev).all()
    torch.testing.assert_close(draws.std(0), posterior.stddev, rtol=0.05, atol=0)


def test_no_condition_gives_independent_gps(case):
    """Kennedy & O'Hagan: a gradient without parameters."""
    expected = 0.0
    for j in range(Q):
        r = KernelPerInput(BIAS_SD[j], LENGTHSCALES[j])(case.x.numpy(), case.x.numpy())
        K = torch.as_tensor(r) + NOISE_SD[j] ** 2 * torch.eye(N, dtype=torch.double)
        expected += MultivariateNormal(case.curves[0, :, j], K).log_prob(case.y[:, j]).item()
    found = case.bias.given(torch.empty(N, Q, 0)).log_marginal(case.curves[0].flatten())
    assert found.item() == pytest.approx(expected, rel=1e-9)


def test_units_of_the_parameters_do_not_matter(case):
    mixed = case.gradient @ torch.tensor([[1e4, 2.0], [0.0, 1e-3]], dtype=torch.double)
    curves = case.curves.flatten(1)
    torch.testing.assert_close(case.bias.given(mixed).log_marginal(curves),
                               case.bias.given(case.gradient).log_marginal(curves))


def test_units_of_an_output_only_shift_the_score(case):
    """Output 1 in thousandths: with the default scales, J moves by the same amount at all t."""
    unit = torch.tensor([1000.0, 1.0], dtype=torch.double)
    J = OrthogonalBias(case.x, case.y, case.hyperparameters).given(
        case.gradient).log_marginal(case.curves.flatten(1))
    h = FixedHyperparameters(torch.tensor(BIAS_SD) * unit, LENGTHSCALES,
                             torch.tensor(NOISE_SD) * unit)
    J_unit = OrthogonalBias(case.x, case.y * unit, h).given(
        case.gradient * unit[:, None]).log_marginal((case.curves * unit).flatten(1))
    torch.testing.assert_close(J_unit, J - N * np.log(1000.0), atol=1e-4, rtol=0)


@pytest.mark.parametrize("factor", [2.0, 0.0])
def test_a_redundant_parameter_changes_nothing(case, factor):
    """With the exact gradient: a second parameter that repeats the first, or does nothing."""
    g, curves = case.gradient[..., :1], case.curves.flatten(1)
    both = torch.cat([g, factor * g], dim=-1)
    torch.testing.assert_close(case.bias.given(both).log_marginal(curves),
                               case.bias.given(g).log_marginal(curves), atol=1e-6, rtol=0)


def test_derivative_where_a_parameter_does_nothing(case):
    g = torch.cat([case.gradient[0, ..., :1], torch.zeros(N, Q, 1)], dim=-1).requires_grad_()
    case.bias.given(g).log_marginal(case.curves[0].flatten()).backward()
    assert g.grad.isfinite().all()


# ---- what BoTorch needs -----------------------------------------------------------
def test_many_curves_at_many_t(case):
    """(samples, t, n q) with (t, n, q, p), as in a Monte Carlo acquisition."""
    samples = torch.stack([case.curves, case.curves + 0.1, case.curves - 0.2])
    J = case.bias.given(case.gradient).log_marginal(samples.flatten(-2))
    assert J.shape == (3, 5)
    one = case.bias.given(case.gradient[4]).log_marginal(samples[2, 4].flatten())
    assert J[2, 4].item() == pytest.approx(one.item(), rel=1e-10)


def test_posterior_at_many_t(case):
    found = case.bias.given(case.gradient).posterior(case.x_new, case.curves.flatten(1))
    one = case.bias.given(case.gradient[3]).posterior(case.x_new, case.curves[3].flatten())
    assert found.mean.shape == (5, len(case.x_new), Q)
    torch.testing.assert_close(found.mean[3], one.mean)
    torch.testing.assert_close(found.variance[3], one.variance)


def test_derivatives(case):
    curve = case.curves[0].flatten().requires_grad_()
    gradient = case.gradient[0].clone().requires_grad_()
    assert torch.autograd.gradcheck(
        lambda c, g: case.bias.given(g).log_marginal(c), (curve, gradient))


# ---- mistakes ---------------------------------------------------------------------
def test_wrong_shapes_are_reported(case):
    gp = case.bias.given(case.gradient[0])
    with pytest.raises(ValueError, match="flatten"):
        gp.log_marginal(case.curves[0])
    with pytest.raises(ValueError, match="gradient has shape"):
        case.bias.given(case.gradient[0].movedim(0, 1))
    with pytest.raises(ValueError, match="same n"):
        OrthogonalBias(case.x[1:], case.y, case.hyperparameters)


def test_an_output_that_does_not_change_needs_scales(case):
    y = case.y.clone()
    y[:, 1] = 3.0
    with pytest.raises(ValueError, match="pass your own scales"):
        OrthogonalBias(case.x, y, case.hyperparameters)
