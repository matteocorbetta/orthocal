import pytest
import torch

from orthocal import FittedHyperparameters, FixedHyperparameters, OrthogonalBias
from orthocal.bias.hyperparameters import Residuals


def test_plain_numbers_mean_one_output_and_one_input():
    FixedHyperparameters(bias_sd=1.0, lengthscales=0.3, noise_sd=0.1).check(q=1, d=1)


@pytest.mark.parametrize("bad", [
    {"bias_sd": [1.0, 0.0]},
    {"noise_sd": [0.1, -0.1]},
    {"lengthscales": [[1.0, float("nan")]] * 2},
])
def test_values_must_be_positive(bad):
    good = {"bias_sd": [1.0, 2.0], "lengthscales": [[1.0, 1.0]] * 2, "noise_sd": [0.1, 0.1]}
    with pytest.raises(ValueError, match=f"{next(iter(bad))} must be positive"):
        FixedHyperparameters(**good | bad)


def test_wrong_number_of_inputs_is_reported():
    h = FixedHyperparameters([1.0, 2.0], [[1.0, 1.0]] * 2, [0.1, 0.1])
    with pytest.raises(ValueError, match="lengthscales has shape"):
        h.check(q=2, d=3)


# ---- fitted -----------------------------------------------------------------------
N, SCALES = 60, torch.tensor([10.0, 0.1], dtype=torch.double)
TRUE = FixedHyperparameters(bias_sd=[5.0, 0.03], lengthscales=[[0.15, 2.0], [0.6, 0.4]],
                            noise_sd=[0.5, 0.01])


@pytest.fixture(scope="module")
def drawn():
    """Measurements minus the right curve, drawn from the bias GP with the TRUE values, and the
    gradients. Candidate 0 is the right t; candidate 1 is off by a big change of t."""
    rng = torch.Generator().manual_seed(4)

    def normal(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.double)

    x = torch.rand(N, 2, generator=rng, dtype=torch.double)
    g = torch.stack([torch.stack([x[:, 0], 1 - x[:, 1]], -1),
                     torch.stack([x[:, 1] ** 2, x[:, 0]], -1)], dim=1) * SCALES[:, None]
    prior = OrthogonalBias(x, normal(N, 2), TRUE, SCALES)
    R = torch.block_diag(*prior.prior_covariance(x, x))
    A = (g / SCALES[:, None]).movedim(1, 0).flatten(0, 1)
    h = R @ A
    C = R - h @ torch.linalg.solve(A.mT @ h, h.mT)
    values, vectors = torch.linalg.eigh(C)
    bias = (vectors @ (values.clamp_min(0).sqrt() * normal(2 * N))).unflatten(0, (2, N)).mT
    y = bias * SCALES + TRUE.noise_sd * normal(N, 2)
    curves = torch.stack([torch.zeros(N, 2).to(y), g @ torch.tensor([3.0, -2.0]).to(y)])
    return x, y, curves.flatten(1), g.expand(2, -1, -1, -1)


def test_the_fit_finds_the_true_values(drawn):
    x, y, curves, g = drawn
    found = OrthogonalBias(x, y, scales=SCALES).fitted_to(curves, g).hyperparameters
    torch.testing.assert_close(found.noise_sd, TRUE.noise_sd, rtol=0.25, atol=0)
    torch.testing.assert_close(found.bias_sd, TRUE.bias_sd, rtol=0.6, atol=0)
    # the lengthscales that matter; a long one is only known to be long
    assert found.lengthscales[0, 0].item() == pytest.approx(0.15, rel=0.3)
    assert found.lengthscales[0, 1] > 0.8


def test_the_fit_is_at_least_as_plausible_as_the_truth(drawn):
    """And the formula used in the fit is the score of BiasGP, to 0.01."""
    x, y, curves, g = drawn
    fitted = OrthogonalBias(x, y, scales=SCALES).fitted_to(curves, g)
    truth = OrthogonalBias(x, y, TRUE, SCALES)
    score, true_score = (b.given(g).log_marginal(curves) for b in (fitted, truth))
    assert score.argmax() == 0 and score[0] >= true_score[0]

    data = Residuals(x, ((y - curves.unflatten(-1, (N, 2))) / SCALES).mT,
                     (g / SCALES[:, None]).movedim(-2, -3), SCALES)
    used = [FittedHyperparameters._log_marginal(
        data, h.bias_sd / SCALES, h.lengthscales, h.noise_sd / SCALES)
        for h in (fitted.hyperparameters, TRUE)]
    torch.testing.assert_close(used[0] - used[1], score - true_score, atol=1e-2, rtol=0)


def test_known_noise_is_kept(drawn):
    x, y, curves, g = drawn
    bias = OrthogonalBias(x, y, FittedHyperparameters(noise_sd=TRUE.noise_sd), SCALES)
    torch.testing.assert_close(bias.fitted_to(curves, g).hyperparameters.noise_sd, TRUE.noise_sd)


def test_without_a_condition(drawn):
    x, y, curves, g = drawn
    fitted = OrthogonalBias(x, y, scales=SCALES).fitted_to(curves[:1], g[:1, ..., :0])
    assert fitted.given(g[0, ..., :0]).log_marginal(curves[0]).isfinite()


def test_units_do_not_matter(drawn):
    x, y, curves, g = drawn
    unit = torch.tensor([1000.0, 1.0], dtype=torch.double)
    one = OrthogonalBias(x, y).fitted_to(curves, g).hyperparameters
    many = (curves.unflatten(-1, (N, 2)) * unit).flatten(1)
    two = OrthogonalBias(x * 50, y * unit).fitted_to(many, g * unit[:, None]).hyperparameters
    torch.testing.assert_close(two.bias_sd, one.bias_sd * unit, rtol=1e-2, atol=0)
    torch.testing.assert_close(two.lengthscales, one.lengthscales * 50, rtol=1e-2, atol=0)


def test_values_are_needed_before_use(drawn):
    x, y, _, g = drawn
    with pytest.raises(ValueError, match="no values yet"):
        OrthogonalBias(x, y).given(g)


def test_wrong_number_of_noises_is_reported(drawn):
    with pytest.raises(ValueError, match="noise_sd has shape"):
        OrthogonalBias(*drawn[:2], FittedHyperparameters(noise_sd=[0.1]))
