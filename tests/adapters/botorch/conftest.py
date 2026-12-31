"""BoTorch emulators for the small problem of tests/conftest.py."""

import pytest
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize
from gpytorch.mlls import ExactMarginalLogLikelihood


@pytest.fixture(scope="session")
def emulate(problem):
    """Function from the runs (T, curves) to a fitted emulator."""
    def fit(T, curves):
        gp = SingleTaskGP(T, curves, 1e-6 * curves.var(dim=0).expand_as(curves),
                          input_transform=Normalize(problem.P, bounds=problem.BOUNDS))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
        return gp
    return fit


@pytest.fixture(scope="session")
def emulator(emulate, runs):
    return emulate(*runs)
