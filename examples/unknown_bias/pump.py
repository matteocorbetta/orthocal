"""The toy of this example: the solver of a pump, and the real pump."""

from __future__ import annotations

import torch
from torch import Tensor

torch.set_default_dtype(torch.double)


class Pump:
    """The solver. Inputs x, both scaled to [0, 1]: flow and speed. Output: the head, in metres.
    Parameters, from -1 to 1:

    t1  head at zero flow
    t2  losses, which grow with the flow
    """

    inputs, output = ("flow", "speed"), "head [m]"
    bounds = torch.tensor([[-1.0, -1.0], [1.0, 1.0]])

    def run(self, x: Tensor, t: Tensor) -> Tensor:
        """The head at the points x (n, 2), shape (n, 1)."""
        flow, speed = 0.1 + 0.9 * x[:, 0], 0.7 + 0.3 * x[:, 1]
        head = 60 * torch.exp(0.2 * t[0]) * speed**2 - 25 * torch.exp(0.5 * t[1]) * flow**2
        return head[:, None]


class RealPump:
    """Reality. The solver knows nothing of the recirculation, which comes and goes with the flow,
    and hardly depends on the speed."""

    noise_sd = 0.4

    def __init__(self, solver: Pump):
        self.solver = solver

    def truth(self, x: Tensor) -> Tensor:
        flow, speed = x[:, :1], x[:, 1:]
        recirculation = 2.5 * torch.sin(9 * flow + 0.5) * (1 + 0.2 * speed)
        return self.solver.run(x, torch.tensor([0.2, -0.3])) + recirculation

    def measure(self, x: Tensor) -> Tensor:
        noise = torch.randn(len(x), 1, generator=torch.Generator().manual_seed(2))
        return self.truth(x) + self.noise_sd * noise
