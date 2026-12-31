"""
Can we trust an estimated gradient when the lengthscale is unknown?
===================================================================

gradient_study/ introduced a warning light for estimated gradients:

    eta = (possible error of an orthogonality constraint) / (size of the constraint),

for the worst mix of the constraints. eta << 1: fine. eta ~ 1 or more: at least one
constraint is mostly error.

What eta depends on
-------------------
Both the error and the constraint are sizes of an integral of the bias, so both are
proportional to its sd, which CANCELS. The noise does not enter. Only the lengthscale
does, and strongly: a smooth bias hardly contains fast wiggles, so constraints on
fast-wiggling gradients are faint, and a small gradient error is enough to spoil them.

So with an unknown lengthscale eta is not a number but a curve, eta(lengthscale). What
matters is its value at the lengthscales that the data find plausible. TrustReport puts
the two together:

    probability(l)     how plausible each lengthscale is, at one t (the best so far)
    eta(l)             the warning light at that lengthscale
    untrusted_share    total probability of the lengthscales with eta > 1

In words, the last one is "how much of the answer rests on constraints that we do not
really know". And what to do about it:

    trusted            the lengthscales with eta <= 1. Average over these only:
                       AverageOver(prior, keep=report.trusted)

This is a deliberate choice, not a result of probability theory: we prefer to pretend
that the bias is not that smooth, rather than use constraints that are mostly error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bias_likelihood import HyperparameterRange, LikelihoodAtT


@dataclass(frozen=True)
class TrustReport:
    """eta and the plausibility of each lengthscale, at one t."""

    lengthscales: np.ndarray
    probability: np.ndarray
    eta: np.ndarray

    LIMIT = 1.0

    @classmethod
    def of(cls, likelihood: LikelihoodAtT, prior: HyperparameterRange) -> TrustReport:
        """`likelihood`: one data set, with an estimated gradient that knows its error."""
        lengthscales = prior.axes[1]
        eta = np.array([likelihood.regularizer.imposed(likelihood.constraints(float(v))).eta
                        for v in lengthscales])
        return cls(lengthscales, lengthscale_probability(likelihood, prior), eta)

    @property
    def trusted(self) -> np.ndarray:
        """Which lengthscales to keep. At least one: the one with the smallest eta."""
        return (self.eta <= self.LIMIT) | (self.eta == self.eta.min())

    @property
    def untrusted_share(self) -> float:
        return float(self.probability[self.eta > self.LIMIT].sum())


def lengthscale_probability(likelihood: LikelihoodAtT, prior: HyperparameterRange) -> np.ndarray:
    """p(lengthscale | Y, t) on the grid, with the two sds averaged out. One data set."""
    surface = likelihood.on_grid(prior)
    p = np.exp(surface - surface.max()).sum(axis=(0, 2))
    return p / p.sum()
