"""The toy of the quickstart: a solver, and the real plant that it imitates.

In your own work this file is your solver and your measurements.
"""

from __future__ import annotations

import torch
from torch import Tensor

torch.set_default_dtype(torch.double)


class HeatExchanger:
    """The solver. Input x: the flow rate, scaled to [0, 1]. Parameters, from -1 to 1:

    t1  heat transfer
    t2  dirt in the pipes: less heat transfer, more pressure drop
    t3  how the pressure drop grows with the flow
    """

    outputs = ("temperature [K]", "pressure drop [bar]")
    bounds = torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])

    def run(self, x: Tensor, t: Tensor) -> Tensor:
        """The two outputs at all the points x, shape (n, 2)."""
        flow = 0.5 + 1.5 * x
        transfer = 1.2 * torch.exp(0.5 * t[0] - 0.3 * t[1]) * flow**-0.6
        temperature = 300 + 60 * (1 - torch.exp(-transfer))
        pressure = torch.exp(0.3 * t[1]) * flow ** (1.6 + 0.4 * t[2])
        return torch.stack([temperature, pressure], dim=-1)


class Plant:
    """Reality. It contains physics that the solver does not have, so no t is perfect."""

    noise_sd = torch.tensor([0.5, 0.03])

    def __init__(self, solver: HeatExchanger):
        self.solver = solver

    def truth(self, x: Tensor) -> Tensor:
        missing = torch.stack([7 * torch.exp(-((x - 0.65) / 0.16) ** 2),
                               0.15 * torch.sin(9 * x)], dim=-1)
        return self.solver.run(x, torch.tensor([-0.1, 0.3, 0.2])) + missing

    def measure(self, x: Tensor) -> Tensor:
        noise = torch.randn(len(x), 2, generator=torch.Generator().manual_seed(1))
        return self.truth(x) + self.noise_sd * noise
