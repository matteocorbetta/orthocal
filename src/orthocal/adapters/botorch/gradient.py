"""df/dt from a BoTorch emulator of the curves."""

from __future__ import annotations

import torch
from botorch.models.model import Model
from torch import Tensor


class EmulatorGradient:
    """The derivative of the emulator's mean. No model run is needed.

    emulator   any BoTorch model from t to the n q numbers of a curve
    """

    def __init__(self, emulator: Model, n: int, q: int):
        if emulator.num_outputs != n * q:
            raise ValueError(f"the emulator has {emulator.num_outputs} outputs, expected n q = "
                             f"{n} x {q}: one for each number of a flattened curve")
        self.emulator, self.n, self.q = emulator, n, q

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
            mean = self.emulator.posterior(flat[:, None, :]).mean[:, 0, :]
            v = torch.ones_like(mean, requires_grad=True)
            product, = torch.autograd.grad(mean, flat, v, create_graph=True)
            each = torch.eye(p, dtype=t.dtype)[:, None, :].expand(p, *product.shape)
            slopes, = torch.autograd.grad(product, v, each, is_grads_batched=True,
                                          create_graph=keep)
        return slopes.permute(1, 2, 0).reshape(*t.shape[:-1], self.n, self.q, p)
