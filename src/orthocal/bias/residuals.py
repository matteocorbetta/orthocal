"""How plausible are some hyperparameters, given what the solver leaves unexplained?"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from orthocal.bias.kernel import squared_exponential


@dataclass(frozen=True)
class Evidence:
    """What each output says by itself, at each candidate t. The outputs meet only in the sum.

    base   log p(y) without the condition, (..., q, candidates)
    H      covariance of the pull on t (see orthogonal_bias.py) before the data,
           (..., q, candidates, p, p)
    V, mu  its covariance and its mean, (..., p), after the data
    """

    base: Tensor
    H: Tensor
    V: Tensor
    mu: Tensor

    def total(self) -> Tensor:
        """log p(y | the pulls cancel), up to a constant, (..., candidates)."""
        base, H, V, mu = (self.base.sum(dim=-2), self.H.sum(dim=-4), self.V.sum(dim=-4),
                          self.mu.sum(dim=-3))
        size = H.diagonal(dim1=-2, dim2=-1).detach()
        size = torch.where(size > 0, size, 1.0).sqrt()
        tiny = 1e-10 * torch.eye(H.shape[-1], dtype=H.dtype)
        before, after = (torch.linalg.cholesky(C / size[..., None] / size[..., None, :] + tiny)
                         for C in (H, V))
        pull = torch.linalg.solve_triangular(after, (mu / size)[..., None], upper=False)
        log_det = [L.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1) for L in (before, after)]
        return base + log_det[0] - log_det[1] - 0.5 * pull.square().sum(dim=(-2, -1))


@dataclass(frozen=True)
class Residuals:
    """What the solver leaves unexplained at a few candidate t, divided by the scales.

    x           operating points, (n, d)
    r           measurements minus curve, (candidates, q, n)
    g           df/dt along the directions that are imposed, (candidates, q, n, p)
    scales      size of each output, (q,)
    """

    x: Tensor
    r: Tensor
    g: Tensor
    scales: Tensor

    def evidence(self, sd: Tensor, lengthscales: Tensor, noise: Tensor,
                 outputs: slice = slice(None)) -> Evidence:
        """For any number of sets of hyperparameters at once, in scaled units.

        sd, noise      (..., q), or only the outputs asked for
        lengthscales   (..., q, d)
        The same formula as in BiasGP, with Cholesky factors instead of eigenvectors: their
        derivative with respect to the hyperparameters is reliable.
        """
        r = self.r[:, outputs].movedim(0, -1)                               # (q, n, candidates)
        g = self.g[:, outputs].movedim(0, -2)                               # (q, n, candidates, p)
        candidates, p = g.shape[-2:]
        R = squared_exponential(self.x, self.x, sd, lengthscales)
        L = torch.linalg.cholesky(R + noise[..., None, None] ** 2 * torch.eye(len(self.x)).to(R))
        h = R @ g.flatten(-2)
        solved = torch.linalg.solve_triangular(
            L, torch.cat([r.expand(*h.shape[:-1], candidates), h], dim=-1), upper=False)
        u, w = solved[..., :candidates], solved[..., candidates:].unflatten(-1, (candidates, p))
        base = -0.5 * u.square().sum(dim=-2) - L.diagonal(dim1=-2, dim2=-1).log().sum(
            dim=-1)[..., None]
        H = torch.einsum("...nca,...ncb->...cab", g, h.unflatten(-1, (candidates, p)))
        return Evidence(base, H, H - torch.einsum("...nca,...ncb->...cab", w, w),
                        torch.einsum("...nca,...nc->...ca", w, u))
