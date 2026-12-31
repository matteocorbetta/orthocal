"""The objective function J(t). Knows no BO package: the adapters translate it for each one."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from orthocal.bias import AveragedBiasGP, BiasGP, OrthogonalBias
from orthocal.gradients import FaintDirections


class ObjectiveFunction:
    """J(t) = log p(y | curve at t) + log prior(t), up to a constant.

    Create a new one after each model run, because the emulator has improved, and J at the old
    runs changes with it.

    bias        the experiment
    gradient    function from t (..., p) to df/dt (..., n, q, p), written in torch. If you have an
                emulator of the curves, CurveGradient makes this function from it.
    T, curves   the runs so far, (N, p) and (N, n q). Used here to compute `scores`, to choose
                the directions and to fit the hyperparameters, not stored.
    log_prior   function from t (..., p) to a tensor (...). None: all t count the same.
    tolerance   directions of t with a smaller effect are not imposed (see FaintDirections).
                0: impose all. Infinity: none (Kennedy & O'Hagan).

    scores      J at the runs, (N,)
    directions  which directions of t are imposed. Print it to read them.
    bias        the experiment with the hyperparameters in use: print bias.hyperparameters.
    """

    #: number of runs, those closest to the measurements, used for the directions and the fit
    NEAR_BEST = 8

    def __init__(self, bias: OrthogonalBias, gradient: Callable[[Tensor], Tensor], T: Tensor,
                 curves: Tensor, log_prior: Callable[[Tensor], Tensor] | None = None,
                 tolerance: float = 0.01):
        if T.ndim != 2 or curves.ndim != 2 or len(T) != len(curves):
            raise ValueError("expected T (runs, p) and curves (runs, n q), "
                             f"got {tuple(T.shape)} and {tuple(curves.shape)}")
        self.gradient, self.log_prior = gradient, log_prior
        with torch.no_grad():
            # Chosen once, near the best runs, and then the same at every t: otherwise J would jump.
            best = self._closest_runs(bias, curves)
            slopes = self._slopes(T[best])
            self.directions = FaintDirections(tolerance).examine(
                slopes / bias.scales[:, None], self._width(T).double())
            self.bias = bias.fitted_to(curves[best], slopes @ self.directions.kept)
            self.scores = self(curves, T)

    def _closest_runs(self, bias: OrthogonalBias, curves: Tensor) -> Tensor:
        """The runs with the smallest scaled distance to the measurements."""
        gap = (bias.y - curves.unflatten(-1, (bias.n, bias.q))) / bias.scales
        distance = gap.square().mean(dim=(-2, -1))
        return distance.topk(min(self.NEAR_BEST, len(curves)), largest=False).indices

    @staticmethod
    def _width(T: Tensor) -> Tensor:
        width = T.max(dim=0).values - T.min(dim=0).values
        if not (width > 0).all():
            raise ValueError("a parameter has the same value in all the runs: vary it, or leave "
                             "it out of T")
        return width

    def _slopes(self, t: Tensor) -> Tensor:
        """df/dt at t (..., p). The emulator may be in single precision, orthocal never is."""
        return self.gradient(t).double()

    def bias_at(self, t: Tensor) -> BiasGP | AveragedBiasGP:
        """The bias GP at t (..., p), orthogonal to the model along the directions that matter."""
        return self.bias.given(self._slopes(t) @ self.directions.kept)

    def __call__(self, curves: Tensor, t: Tensor) -> Tensor:
        """J of the curves (..., n q) at the parameters t (..., p).

        There may be more leading axes in `curves`: many curves at each t.
        """
        J = self.bias_at(t).log_marginal(curves)
        return J if self.log_prior is None else J + self.log_prior(t)
