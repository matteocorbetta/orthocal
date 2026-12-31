"""The objective function J, in the form that BoTorch can maximise.

Only the translation is here. The work is done by ObjectiveFunction and CurveGradient, which know
no BO package. An adapter for another package needs the same two pieces:

    1. from the package's emulator to a function that gives its mean curve
    2. from ObjectiveFunction to whatever the package wants to maximise
"""

from __future__ import annotations

from collections.abc import Callable

from botorch.acquisition.objective import MCAcquisitionObjective
from botorch.models.model import Model
from torch import Tensor

from orthocal.bias import AveragedBiasGP, BiasGP, OrthogonalBias
from orthocal.gradients import CurveGradient, Directions
from orthocal.objective import ObjectiveFunction


class OrthogonalObjective(MCAcquisitionObjective):
    """J as a BoTorch objective. Give it to the `objective` argument of a Monte Carlo acquisition.

    gradient    the emulator of the curves, any BoTorch model from t to the n q numbers of a
                curve. Or your own function from t to df/dt.

    The other arguments, and what you can read from it, are those of ObjectiveFunction.
    """

    def __init__(self, bias: OrthogonalBias, gradient: Model | Callable[[Tensor], Tensor],
                 T: Tensor, curves: Tensor, log_prior: Callable[[Tensor], Tensor] | None = None,
                 tolerance: float = 0.01):
        super().__init__()
        if isinstance(gradient, Model):
            gradient = CurveGradient(self._mean_of(gradient), bias.n, bias.q)
        self.J = ObjectiveFunction(bias, gradient, T, curves, log_prior, tolerance)

    @staticmethod
    def _mean_of(emulator: Model) -> Callable[[Tensor], Tensor]:
        """t (N, p) -> mean curves (N, n q). Each t is a batch of its own, because the
        covariance between different t is not needed."""
        return lambda t: emulator.posterior(t[:, None, :]).mean[:, 0, :]

    def forward(self, samples: Tensor, X: Tensor | None = None) -> Tensor:
        """J of the curves `samples` (..., n q) at the parameters X (..., p). BoTorch's names."""
        if X is None:
            raise ValueError("J depends on t: call objective(curves, t)")
        return self.J(samples, X)

    def bias_at(self, t: Tensor) -> BiasGP | AveragedBiasGP:
        """The bias GP at t (..., p)."""
        return self.J.bias_at(t)

    @property
    def scores(self) -> Tensor:
        """J at the runs, (N,)."""
        return self.J.scores

    @property
    def directions(self) -> Directions:
        """Which directions of t are imposed. Print it to read them."""
        return self.J.directions

    @property
    def bias(self) -> OrthogonalBias:
        """The experiment with the hyperparameters in use."""
        return self.J.bias

    @property
    def gradient(self) -> Callable[[Tensor], Tensor]:
        """The function from t (..., p) to df/dt (..., n, q, p)."""
        return self.J.gradient
