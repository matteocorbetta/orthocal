import pytest

from orthocal import FixedHyperparameters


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
