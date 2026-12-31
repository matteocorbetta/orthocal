"""df/dt from any emulator of the curves."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor


class CurveGradient:
    """The derivative of the emulator's mean. No model run is needed.

    mean   function from t (N, p) to the mean curves (N, n q), written in torch
    n, q   number of operating points and of outputs
    """

    def __init__(self, mean: Callable[[Tensor], Tensor], n: int, q: int):
        self.mean, self.n, self.q = mean, n, q

    def __call__(self, t: Tensor) -> Tensor:
        """t (..., p) -> df/dt (..., n, q, p). Can itself be differentiated, if t asks for it.

        There are far more outputs than parameters, and backward differentiation costs one pass
        per output. So we use a trick that costs one per parameter: the product v . df/dt is
        linear in v, and its derivative with respect to v is df/dt.
        """
        keep = t.requires_grad and torch.is_grad_enabled()
        p = t.shape[-1]
        with torch.enable_grad():
            flat = t.reshape(-1, p) if keep else t.detach().reshape(-1, p).requires_grad_()
            mean = self.mean(flat)
            if mean.shape != (len(flat), self.n * self.q):
                raise ValueError(f"the emulator gives curves of shape {tuple(mean.shape)}, expected "
                                 f"(N, n q) = ({len(flat)}, {self.n} x {self.q}): one number for "
                                 "each output at each point")
            v = torch.ones_like(mean, requires_grad=True)
            product, = torch.autograd.grad(mean, flat, v, create_graph=True)
            each = torch.eye(p, dtype=t.dtype)[:, None, :].expand(p, *product.shape)
            slopes, = torch.autograd.grad(product, v, each, is_grads_batched=True,
                                          create_graph=keep)
        return slopes.permute(1, 2, 0).reshape(*t.shape[:-1], self.n, self.q, p)
