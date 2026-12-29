"""How similar the bias is at two operating points, before the condition."""

from __future__ import annotations

import torch
from torch import Tensor


def squared_exponential(x1: Tensor, x2: Tensor, sd: Tensor, lengthscales: Tensor) -> Tensor:
    """One covariance matrix per output, (q, len(x1), len(x2)).

    sd             (q,)
    lengthscales   (q, d), one per output and input
    """
    difference = (x1[:, None] - x2[None]) / lengthscales[:, None, None]         # (q, n1, n2, d)
    return sd[:, None, None] ** 2 * torch.exp(-0.5 * difference.square().sum(dim=-1))
