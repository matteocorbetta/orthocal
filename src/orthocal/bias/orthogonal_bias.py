"""
The GP of the model bias, orthogonal to the model's gradient
============================================================

    measurement = model curve + bias + noise

Before seeing data, the bias of each output is an independent GP over the operating points x.
On top of that we impose, for each parameter k, that the bias does not pull on it:

    sum over outputs j and points i of   b_j(x_i) df_j(x_i, t)/dt_k / s_j^2   =   0,

with s_j the scale of output j. If this failed, a small change of t would explain part of the
bias, and t would not be the best parameter.

How it is computed
------------------
Call the left-hand side the pull a, a vector with one number per parameter. By Bayes' rule

    p(y | a = 0)  =  p(y)  x  p(a = 0 | y) / p(a = 0).

The first factor does not know about the condition, so everything heavy (one eigendecomposition
per output) is done once, in OrthogonalBias. A new t only adds the two small Gaussians for a,
with as many dimensions as there are parameters. That is BiasGP.

Written per output, with everything divided by s_j and in the coordinates of the eigenvectors of
the prior covariance R (eigenvalues d), with noise variance v:

    given nothing    a  has covariance   H  = sum  g^2 d
    given y          a  has covariance   V  = sum  g^2 d v / (d + v)
                        and mean         mu = sum  g r d / (d + v),      r = y - model curve.
"""

from __future__ import annotations

import math

import torch
from gpytorch.distributions import MultitaskMultivariateNormal
from linear_operator import to_linear_operator
from torch import Tensor

from orthocal.bias.fitted import FittedHyperparameters
from orthocal.bias.hyperparameters import (
    FixedHyperparameters,
    Hyperparameters,
    WeightedHyperparameters,
)
from orthocal.bias.kernel import squared_exponential
from orthocal.bias.residuals import Residuals


class OrthogonalBias:
    """The experiment, and what we believe about the bias. Does not depend on t.

    x                 operating points, (n, d)
    y                 measurements, (n, q): every output at every point
    hyperparameters   size, lengthscales and noise of the bias of each output. Default: fitted.
    scales            size of each output, (q,): how the outputs are weighted against each other
                      in the condition. Default: the sd of the measurements over x.
    """

    def __init__(self, x: Tensor, y: Tensor, hyperparameters: Hyperparameters | None = None,
                 scales: Tensor | None = None):
        hyperparameters = hyperparameters or FittedHyperparameters()
        x, y = (torch.as_tensor(v, dtype=torch.double) for v in (x, y))
        self.x = x[:, None] if x.ndim == 1 else x
        self.y = y[:, None] if y.ndim == 1 else y
        if self.x.ndim != 2 or self.y.ndim != 2 or len(self.x) != len(self.y):
            raise ValueError("expected x (n, d) and y (n, q) with the same n, "
                             f"got {tuple(x.shape)} and {tuple(y.shape)}")
        self.n, self.q = self.y.shape
        self.scales = self._check_scales(scales)
        hyperparameters.check(self.q, self.x.shape[1]) # whether shapes checks out 
        self.hyperparameters = hyperparameters
        self.Q: Tensor | None = None            # no values, no decomposition
        self.members: list[OrthogonalBias] = []
        if isinstance(hyperparameters, FixedHyperparameters):
            self._decompose()
        elif isinstance(hyperparameters, WeightedHyperparameters):
            self.members = [OrthogonalBias(self.x, self.y, one, self.scales)
                            for one in hyperparameters.sets]

    def _decompose(self) -> None:
        """The heavy part, once."""
        #: prior covariance of the scaled bias, R = Q diag(d) Q^T, and noise: one per output
        d, self.Q = torch.linalg.eigh(self.prior_covariance(self.x, self.x))
        self.d = d.clamp_min(0)
        self.v = (self.hyperparameters.noise_sd / self.scales)[:, None] ** 2
        #: the part of log p(y) that depends neither on t nor on the curve, in the units of y
        self.log_constant = (-0.5 * (self.d + self.v).log().sum() - self.n * self.scales.log().sum()
                             - 0.5 * self.n * self.q * math.log(2 * math.pi))

    def _check_scales(self, scales: Tensor | None) -> Tensor:
        if scales is None:
            if self.n < 2:
                raise ValueError("one operating point has no sd over x: pass scales")
            scales = self.y.std(dim=0)
        scales = torch.atleast_1d(torch.as_tensor(scales, dtype=torch.double))
        if scales.shape != (self.q,):
            raise ValueError(f"scales has shape {tuple(scales.shape)}, expected ({self.q},)")
        if not (scales > 0).all():
            raise ValueError("scales must be positive. If an output does not change over x, "
                             "the default is 0: pass your own scales")
        return scales

    def prior_covariance(self, x1: Tensor, x2: Tensor) -> Tensor:
        """Of the scaled bias, before the condition: (q, len(x1), len(x2))."""
        psi = self.hyperparameters
        return squared_exponential(x1, x2, psi.bias_sd / self.scales, psi.lengthscales)

    def fitted_to(self, curves: Tensor, gradients: Tensor) -> OrthogonalBias:
        """The same experiment, with hyperparameters that suit these runs.

        curves      a few good runs, (runs, n q)
        gradients   df/dt there, (runs, n, q, p)
        With FixedHyperparameters nothing changes.
        """
        r = (self.y - curves.unflatten(-1, (self.n, self.q))) / self.scales
        g = (gradients / self.scales[:, None]).movedim(-2, -3)
        fitted = self.hyperparameters.fit(Residuals(self.x, r.mT, g, self.scales))
        if fitted is self.hyperparameters:
            return self
        return OrthogonalBias(self.x, self.y, fitted, self.scales)

    def given(self, gradient: Tensor) -> BiasGP | AveragedBiasGP:
        """The bias GP at the t where the gradient df/dt was taken.

        gradient   (..., n, q, p). The leading axes are different t. A last axis of length 0
                   means no condition at all (Kennedy & O'Hagan).
        """
        if self.members:
            return AveragedBiasGP([m.given(gradient) for m in self.members],
                                  self.hyperparameters.log_weights)
        if self.Q is None:
            raise ValueError("the hyperparameters have no values yet: use fitted_to(), or let "
                             "OrthogonalObjective do it")
        return BiasGP(self, gradient)


class BiasGP:
    """The bias at one t, or at several t at once. Created by OrthogonalBias.given()."""

    #: The pull is not required to be exactly 0, but 0 up to an error with this sd, when its own
    #: is 1. Nobody can see the difference, except along a direction of t that moves no output:
    #: there "0 = 0" says nothing, and with this error it also does nothing.
    TINY = 1e-8

    def __init__(self, bias: OrthogonalBias, gradient: Tensor):
        gradient = torch.as_tensor(gradient, dtype=torch.double)
        if gradient.ndim < 3 or gradient.shape[-3:-1] != (bias.n, bias.q):
            raise ValueError(f"gradient has shape {tuple(gradient.shape)}, "
                             f"expected (..., {bias.n}, {bias.q}, p)")
        self.bias = bias
        # g, one matrix (n, p) per output, in the coordinates of the eigenvectors
        g = bias.Q.mT @ (gradient / bias.scales[:, None]).movedim(-2, -3)
        # The condition a = 0 does not depend on the units of t, so give every pull size 1.
        size2 = (bias.d[..., None] * g**2).sum(dim=(-3, -2), keepdim=True)
        self._g = g / torch.where(size2 > 0, size2, 1.0).sqrt()
        self._shrink = bias.d / (bias.d + bias.v)
        self._L_prior = self._factor(bias.d)
        self._L_data = self._factor(self._shrink * bias.v)

    def _factor(self, variance: Tensor) -> Tensor:
        """L, with L L^T = the covariance of the pull, sum g^2 variance.

        The sum is B^T B with B = g sd, and the QR decomposition of B gives L directly. Forming
        the sum first would lose half of the digits, which matters if parameters are alike.
        """
        B = (variance.sqrt()[..., None] * self._g).flatten(-3, -2)
        p = B.shape[-1]
        tiny = (self.TINY * torch.eye(p, dtype=B.dtype)).expand(*B.shape[:-2], p, p)
        return torch.linalg.qr(torch.cat([B, tiny], dim=-2)).R.mT

    def _residual(self, curves: Tensor) -> Tensor:
        """Scaled y - curves, in the coordinates of the eigenvectors, (..., q, n)."""
        b, curves = self.bias, torch.as_tensor(curves, dtype=torch.double)
        if curves.ndim == 0 or curves.shape[-1] != b.n * b.q:
            raise ValueError(f"curves has shape {tuple(curves.shape)}, expected (..., n q) = "
                             f"(..., {b.n * b.q}). From (..., n, q), use curves.flatten(-2)")
        r = ((b.y - curves.unflatten(-1, (b.n, b.q))) / b.scales).mT
        return (r[..., None, :] @ b.Q)[..., 0, :]

    def _pull(self, r: Tensor) -> Tensor:
        """Mean of the pull given the data, in units of its sd: L^-1 mu, (..., p, 1)."""
        mu = (self._g.mT @ (self._shrink * r)[..., None]).sum(dim=-3)
        return torch.linalg.solve_triangular(self._L_data, mu, upper=False)

    def log_marginal(self, curves: Tensor) -> Tensor:
        """log p(y | curve): how plausible the measurements are if this curve is the model.

        curves   (..., n q), flattened from (..., n, q). The leading axes must broadcast with
                 those of the gradient, for example (samples, t, n q) with (t, n, q, p).
        """
        b, r = self.bias, self._residual(curves)
        without_condition = b.log_constant - 0.5 * (r**2 / (b.d + b.v)).sum(dim=(-2, -1))
        gain = (self._half_log_det(self._L_prior) - self._half_log_det(self._L_data)
                - 0.5 * (self._pull(r) ** 2).sum(dim=(-2, -1)))
        return without_condition + gain

    @staticmethod
    def _half_log_det(L: Tensor) -> Tensor:
        return L.diagonal(dim1=-2, dim2=-1).abs().log().sum(dim=-1)

    def posterior(self, x_new: Tensor, curve: Tensor) -> MultitaskMultivariateNormal:
        """The bias at new points, in the units of the outputs, if this curve is the model.

        x_new    (m, d)
        curve    (..., n q), at the measured points
        Returns a GPyTorch distribution: mean, variance and stddev have shape (..., m, q).
        """
        b, r = self.bias, self._residual(curve)
        x_new = torch.as_tensor(x_new, dtype=torch.double)
        x_new = x_new[:, None] if x_new.ndim == 1 else x_new
        cross = b.prior_covariance(x_new, b.x) @ b.Q                            # (q, m, n)
        weights = cross / (b.d + b.v)[:, None]
        # Ordinary GP regression, one output at a time ...
        mean = (weights @ r[..., None])[..., 0]                                 # (..., q, m)
        covariance = b.prior_covariance(x_new, x_new) - weights @ cross.mT      # (q, m, m)
        # ... and then the condition, which ties the outputs together.
        with_pull = (b.v[..., None] * weights @ self._g).flatten(-3, -2)        # (..., q m, p)
        half = torch.linalg.solve_triangular(self._L_data, with_pull.mT, upper=False)
        mean = mean.flatten(-2) - (half.mT @ self._pull(r))[..., 0]
        covariance = torch.block_diag(*covariance) - half.mT @ half
        # Back to the units of the outputs.
        unit = b.scales.repeat_interleave(len(x_new))
        mean = (mean * unit).unflatten(-1, (b.q, len(x_new))).mT
        covariance = (covariance * unit * unit[:, None]).expand(*mean.shape[:-2], -1, -1)
        # The condition makes this matrix singular at the measured points. A linear operator is only
        # factorised when samples are drawn, and then with a little jitter.
        return MultitaskMultivariateNormal(mean, to_linear_operator(covariance), interleaved=False)


class AveragedBiasGP:
    """Many BiasGP, one for each set of hyperparameters. The same two calls."""

    #: sets with a smaller share than this do not take part in the prediction of the bias
    SMALLEST_SHARE = 1e-4

    def __init__(self, members: list[BiasGP], log_weights: Tensor):
        self.members, self.log_weights = members, log_weights

    def _each(self, curves: Tensor) -> Tensor:
        """The weighted log-probabilities, (..., number of sets)."""
        return torch.stack([m.log_marginal(curves) for m in self.members], -1) + self.log_weights

    def log_marginal(self, curves: Tensor) -> Tensor:
        """log p(y | curve), averaged over the hyperparameters. See BiasGP."""
        return self._each(curves).logsumexp(dim=-1)

    def posterior(self, x_new: Tensor, curve: Tensor) -> MultitaskMultivariateNormal:
        """The bias at new points. See BiasGP.

        Mean and covariance are those of the average of all the GPs. That average is not exactly
        Gaussian; the distribution we return is.
        """
        share = self._each(curve).softmax(dim=-1)
        used = [i for i in range(len(self.members))
                if share[..., i].max() > self.SMALLEST_SHARE]
        share = share[..., used] / share[..., used].sum(dim=-1, keepdim=True)
        mean, square = 0.0, 0.0
        for w, i in zip(share.unbind(-1), used):
            one = self.members[i].posterior(x_new, curve)
            m = one.mean.mT.flatten(-2)                                     # output by output
            mean = mean + w[..., None] * m
            square = square + w[..., None, None] * (
                one.lazy_covariance_matrix.to_dense() + m[..., None] * m[..., None, :])
        covariance = square - mean[..., None] * mean[..., None, :]
        return MultitaskMultivariateNormal(
            mean.unflatten(-1, (one.mean.shape[-1], -1)).mT, to_linear_operator(covariance),
            interleaved=False)
