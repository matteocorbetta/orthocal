"""
Averaging over the hyperparameters
==================================

    p(y | t)  =  average of  p(y | t, psi)  over all psi,

with every psi inside the limits equally likely before the data (on a log scale). There are too
many unknowns for a grid, so we average over draws. Draws from everywhere would be a waste:
almost all explain the data badly. So we draw where it matters, and correct with weights.

Where it matters: psi that suit at least one of the best runs t_1, t_2, ...:

    G(psi)  =  p(y | t_1, psi) + p(y | t_2, psi) + ...

How to draw from G: start with draws from everywhere, and let the data speak louder and louder,
from G^0 to G^1. At each step the draws that explain the data better are copied, the others are
dropped, and then all of them move around a little (sequential Monte Carlo). Starting everywhere,
it does not miss a second, different explanation of the data.

The draws of the later steps are all kept, not only those of the last one. The last ones suit the
best runs. A t further away may need others, for example with more noise, and the steps before
have them. If q(psi) is the mixture of the steps we kept,

    p(y | t)  =  average over the draws of  p(y | t, psi) / q(psi).

The same draws serve every t, so J(t) is smooth.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from orthocal.bias.fitted import FromData
from orthocal.bias.hyperparameters import ArrayLike, WeightedHyperparameters
from orthocal.bias.residuals import Evidence, Residuals


class AveragedHyperparameters(FromData):
    """Many sets of values, each with a say in proportion to how well it explains the data.

    Slower than FittedHyperparameters, but honest about what the data cannot tell. Use it at the
    end, for the posterior of t and of the bias.

    With very many unknowns (tried: 168) the draws are too few for a precise J. If two seeds give
    different results, do not trust the details: give the noise, if you know it.

    draws   number of sets, or a few more. More is smoother and slower.
    seed    of the draws: the same data give the same result.
    """

    #: Draws that move together, and rounds of moves after each step.
    CROWD, MOVES = 512, 6
    #: Each step keeps about this share of them useful.
    USEFUL = 0.5
    #: The steps we keep: those where the data speak at least this loud.
    LOUD = 0.1

    def __init__(self, noise_sd: ArrayLike | None = None, draws: int = 256, seed: int = 0):
        super().__init__(noise_sd)
        self.draws, self.seed = draws, seed

    def fit(self, residuals: Residuals) -> WeightedHyperparameters:
        with torch.no_grad():
            z, log_G, log_q = _Sampler(self, residuals).run()
        sets = [self.fixed(one, residuals) for one in z]
        return WeightedHyperparameters(sets, -log_q - math.log(len(sets)),
                                       (log_G - log_q).softmax(dim=0))


class _Sampler:
    """A crowd of draws z (crowd, q, unknowns), and everything we know about them."""

    def __init__(self, method: AveragedHyperparameters, data: Residuals):
        self.method, self.data = method, data
        self.rng = torch.Generator().manual_seed(method.seed)
        self.low, self.high = method.limits(data.x.shape[1])
        shape = (method.CROWD, data.r.shape[1], len(self.low))
        self.z = self.low + (self.high - self.low) * self._uniform(*shape)
        self.evidence = data.evidence(*method.unpack(self.z, data))
        self.log_G = self._log_G(self.evidence)

    def _uniform(self, *shape: int) -> Tensor:
        return torch.rand(*shape, generator=self.rng, dtype=torch.double)

    @staticmethod
    def _log_G(evidence: Evidence) -> Tensor:
        return evidence.total().logsumexp(dim=-1)

    def run(self) -> tuple[Tensor, Tensor, Tensor]:
        """The draws we keep, log G there, and the log-density of the mixture they come from."""
        power, log_Z, kept = 0.0, 0.0, []
        while power < 1:
            step = self._step(1 - power)
            log_w = step * self.log_G
            log_Z += (log_w.logsumexp(dim=0) - math.log(len(log_w))).item()
            power += step
            self._select((log_w - log_w.logsumexp(dim=0)).exp())
            for _ in range(self.method.MOVES):
                self._move(power)
            if power >= self.method.LOUD:
                kept.append((power, log_Z, self.z, self.log_G))
        # the same number of draws from every step
        each = math.ceil(self.method.draws / len(kept))
        chosen = [torch.randperm(len(z), generator=self.rng)[:each] for _, _, z, _ in kept]
        z = torch.cat([z[c] for c, (_, _, z, _) in zip(chosen, kept)])
        log_G = torch.cat([g[c] for c, (_, _, _, g) in zip(chosen, kept)])
        density = torch.stack([power * log_G - log_Z for power, log_Z, _, _ in kept])
        return z, log_G, density.logsumexp(dim=0) - math.log(len(kept))

    def _step(self, largest: float) -> float:
        """How much louder can the data speak, if enough draws are to remain useful?"""

        def useful(step: float) -> float:
            log_w = step * self.log_G
            return (2 * log_w.logsumexp(0) - (2 * log_w).logsumexp(0)).exp().item() / len(self.z)

        if useful(largest) >= self.method.USEFUL:
            return largest
        low, high = 0.0, largest
        for _ in range(40):
            middle = (low + high) / 2
            low, high = (middle, high) if useful(middle) >= self.method.USEFUL else (low, middle)
        return max(low, 1e-8)

    def _select(self, w: Tensor) -> None:
        """Copy the good draws, drop the bad ones."""
        draws = len(w)
        at = (torch.arange(draws) + self._uniform(1)) / draws
        self._keep(torch.searchsorted(w.cumsum(0), at).clamp_max(draws - 1))

    def _keep(self, chosen: Tensor) -> None:
        self.z, self.log_G = self.z[chosen], self.log_G[chosen]
        e = self.evidence
        self.evidence = Evidence(e.base[chosen], e.H[chosen], e.V[chosen], e.mu[chosen])

    def _move(self, power: float) -> None:
        """Propose a change for one output at a time, and accept it or not (Metropolis). The
        other outputs need no new matrices: the outputs meet only in a sum."""
        draws, q, unknowns = self.z.shape
        for j in range(q):
            only = slice(j, j + 1)
            now = self.z[:, j]
            spread = torch.linalg.cholesky(
                torch.atleast_2d(now.T.cov()) + 1e-6 * torch.eye(unknowns, dtype=now.dtype))
            size = 2.4 / math.sqrt(unknowns) * 4 ** (self._uniform(draws, 1) - 0.75)
            step = torch.randn(draws, unknowns, generator=self.rng, dtype=now.dtype) @ spread.T
            new = now + size * step
            inside = ((new >= self.low) & (new <= self.high)).all(dim=-1)
            new = torch.where(inside[:, None], new, now)
            part = self.data.evidence(*self.method.unpack(new[:, None], self.data, only), only)
            e = self.evidence
            tried = Evidence(*(torch.cat([old[:, :j], fresh, old[:, j + 1:]], dim=1)
                               for old, fresh in ((e.base, part.base), (e.H, part.H),
                                                  (e.V, part.V), (e.mu, part.mu))))
            log_G = self._log_G(tried)
            yes = inside & (self._uniform(draws).log() < power * (log_G - self.log_G))

            def pick(fresh: Tensor, old: Tensor, yes: Tensor = yes) -> Tensor:
                return torch.where(yes.reshape(-1, *[1] * (old.ndim - 1)), fresh, old)

            self.z = torch.cat([self.z[:, :j], pick(new, now)[:, None], self.z[:, j + 1:]], dim=1)
            self.evidence = Evidence(pick(tried.base, e.base), pick(tried.H, e.H),
                                     pick(tried.V, e.V), pick(tried.mu, e.mu))
            self.log_G = pick(log_G, self.log_G)
