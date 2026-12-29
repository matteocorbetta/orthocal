"""The numbers that describe the bias GP, for each output, and where they come from."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.types import Number

if TYPE_CHECKING:
    from orthocal.bias.residuals import Residuals

type ArrayLike = Tensor | list | tuple | Number


class Hyperparameters(ABC):
    """Where the numbers come from."""

    @abstractmethod
    def check(self, q: int, d: int) -> None:
        """Do they fit an experiment with q outputs and d inputs?"""

    @abstractmethod
    def fit(self, residuals: Residuals) -> Hyperparameters:
        """The values to use, given what the runs leave unexplained."""


def positive(name: str, values: ArrayLike) -> Tensor:
    tensor = torch.atleast_1d(torch.as_tensor(values, dtype=torch.double))
    if not (tensor > 0).all():
        raise ValueError(f"{name} must be positive")
    return tensor


def check_shape(name: str, values: Tensor, expected: tuple[int, ...]) -> None:
    if tuple(values.shape) != expected:
        raise ValueError(f"{name} has shape {tuple(values.shape)}, expected {expected}")


class FixedHyperparameters(Hyperparameters):
    """Values that you give. They are taken as certain.

    bias_sd        typical size of the bias, one per output, in the units of that output
    lengthscales   how far x must move before the bias changes, in the units of x:
                   one row per output, one column per input
    noise_sd       measurement error, one per output, in the units of that output
    """

    def __init__(self, bias_sd: ArrayLike, lengthscales: ArrayLike, noise_sd: ArrayLike):
        self.bias_sd = positive("bias_sd", bias_sd)
        self.lengthscales = torch.atleast_2d(positive("lengthscales", lengthscales))
        self.noise_sd = positive("noise_sd", noise_sd)

    def check(self, q: int, d: int) -> None:
        check_shape("bias_sd", self.bias_sd, (q,))
        check_shape("lengthscales", self.lengthscales, (q, d))
        check_shape("noise_sd", self.noise_sd, (q,))

    def fit(self, residuals: Residuals) -> FixedHyperparameters:
        return self

    def __str__(self) -> str:
        rows = zip(self.bias_sd.tolist(), self.noise_sd.tolist(), self.lengthscales.tolist())
        return "\n".join(
            f"output {j + 1}: bias sd {sd:.3g}, noise sd {noise:.3g}, lengthscales "
            + ", ".join(f"{v:.3g}" for v in lengths) for j, (sd, noise, lengths) in enumerate(rows))


class WeightedHyperparameters(Hyperparameters):
    """Many sets of values, to average over. Made by AveragedHyperparameters.

    log_weights   what to add to log p(y | t, set) before summing over the sets
    shares        how likely each set is at the best runs; they sum to 1. Only for reading: at
                  each t the shares are computed again.
    """

    def __init__(self, sets: Sequence[FixedHyperparameters], log_weights: Tensor, shares: Tensor):
        self.sets, self.log_weights, self.shares = tuple(sets), log_weights, shares

    def check(self, q: int, d: int) -> None:
        for values in self.sets:
            values.check(q, d)

    def fit(self, residuals: Residuals) -> WeightedHyperparameters:
        return self

    def range(self, name: str, level: float = 0.9) -> Tensor:
        """Low, middle and high value of "bias_sd", "noise_sd" or "lengthscales"."""
        values = torch.stack([getattr(s, name) for s in self.sets])
        at = torch.tensor([(1 - level) / 2, 0.5, (1 + level) / 2], dtype=torch.double)
        columns, order = values.flatten(1).sort(dim=0)
        below = self.shares[order].cumsum(dim=0).mT.contiguous()
        chosen = torch.searchsorted(below, at.expand(len(below), -1).contiguous())
        chosen = chosen.clamp_max(len(values) - 1)
        return columns.gather(0, chosen.mT).unflatten(-1, values.shape[1:])

    def __str__(self) -> str:
        sd, noise, lengths = (self.range(name).movedim(0, -1).tolist()
                              for name in ("bias_sd", "noise_sd", "lengthscales"))

        def show(v: list[float]) -> str:
            return f"{v[1]:.3g} ({v[0]:.3g} to {v[2]:.3g})"

        return "\n".join(
            f"output {j + 1}: bias sd {show(sd[j])}, noise sd {show(noise[j])}, lengthscales "
            + ", ".join(show(v) for v in lengths[j]) for j in range(len(sd)))
