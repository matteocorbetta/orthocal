"""The numbers that describe the bias GP, for each output."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.types import Number

type ArrayLike = Tensor | list | tuple | Number


class FixedHyperparameters:
    """Values that you give. They are taken as certain.

    bias_sd        typical size of the bias, one per output, in the units of that output
    lengthscales   how far x must move before the bias changes, in the units of x:
                   one row per output, one column per input
    noise_sd       measurement error, one per output, in the units of that output
    """

    def __init__(self, bias_sd: ArrayLike, lengthscales: ArrayLike, noise_sd: ArrayLike):
        self.bias_sd = torch.atleast_1d(torch.as_tensor(bias_sd, dtype=torch.double))
        self.lengthscales = torch.atleast_2d(torch.as_tensor(lengthscales, dtype=torch.double))
        self.noise_sd = torch.atleast_1d(torch.as_tensor(noise_sd, dtype=torch.double))
        for name in ("bias_sd", "lengthscales", "noise_sd"):
            if not (getattr(self, name) > 0).all():
                raise ValueError(f"{name} must be positive")

    def check(self, q: int, d: int) -> None:
        """Do they fit an experiment with q outputs and d inputs?"""
        expected = {"bias_sd": (q,), "lengthscales": (q, d), "noise_sd": (q,)}
        for name, shape in expected.items():
            found = tuple(getattr(self, name).shape)
            if found != shape:
                raise ValueError(f"{name} has shape {found}, expected {shape} "
                                 f"for {q} outputs and {d} inputs")
