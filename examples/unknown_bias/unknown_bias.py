"""
When we know nothing about the bias
===================================

In the quickstart we told orthocal how large the bias is, how fast it changes with x, and how
large the measurement noise is. Usually we do not know these numbers, the HYPERPARAMETERS. Here
orthocal fits them to the measurements. All it takes is to leave them out:

    bias = OrthogonalBias(x, y)

How can they be fitted? The bias is what the solver leaves unexplained at a good t. Each set of
hyperparameters makes some shapes of the bias likely and others unlikely. The best set is the one
under which the measurements we really have are most plausible.

A good t is not known at first. So the fit is repeated after every run of the solver, by
OrthogonalObjective, and it settles as BoTorch finds better values of t.

The solver is a pump, with two inputs x, flow and speed. We measured 40 operating points.

Run with:   uv run --group examples python examples/unknown_bias/unknown_bias.py
It takes a few seconds, and saves three figures in examples/unknown_bias/figures/:

    1_why_it_matters.png    three guesses of the hyperparameters, and the fitted ones
    2_fit.png               the fitted values after each run of the solver
    3_result.png            errors at new operating points, with and without the bias

If you know the measurement noise, say so. It is the most useful of these numbers, above all with
few measurements:

    OrthogonalBias(x, y, FittedHyperparameters(noise_sd=0.4))

CAVEAT. A fit gives ONE set of values and treats it as certain. That is fine to find the best t.
But with few measurements we may then look too sure of t and of the bias.
"""

from __future__ import annotations

import torch
from botorch.acquisition import qLogExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize
from botorch.optim import optimize_acqf
from figures import Figures
from gpytorch.mlls import ExactMarginalLogLikelihood
from pump import Pump, RealPump
from torch import Tensor

from orthocal import FixedHyperparameters, OrthogonalBias
from orthocal.adapters.botorch import OrthogonalObjective


class UnknownBias:
    FIRST_RUNS, BO_RUNS = 6, 6

    def __init__(self):
        self.solver, points = Pump(), torch.linspace(0, 1, 10)
        self.plant = RealPump(self.solver)
        self.x = torch.cartesian_prod(points, torch.linspace(0, 1, 4))      # (40 points, 2 inputs)
        self.y = self.plant.measure(self.x)                                 # (40 points, 1 output)

        # orthocal, once. No hyperparameters: they will be fitted.
        self.bias = OrthogonalBias(self.x, self.y)

        low, high = self.solver.bounds
        u = torch.quasirandom.SobolEngine(2, scramble=True, seed=0).draw(self.FIRST_RUNS)
        self.T = low + u * (high - low)
        self.curves = torch.stack([self.run_solver(t) for t in self.T])
        self.fits: list[FixedHyperparameters] = []
        self.update()

    def run_solver(self, t: Tensor) -> Tensor:
        return self.solver.run(self.x, t).flatten()

    def update(self) -> None:
        """After each run: refit the emulator. orthocal fits the hyperparameters by itself."""
        tiny = 1e-5 * self.curves.var(dim=0).expand_as(self.curves)
        self.emulator = SingleTaskGP(self.T, self.curves, tiny, input_transform=Normalize(2))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(self.emulator.likelihood, self.emulator))
        self.objective = OrthogonalObjective(self.bias, self.emulator, self.T, self.curves)
        self.fits.append(self.objective.bias.hyperparameters)

    def step(self) -> None:
        """The same turn as in the quickstart."""
        acquisition = qLogExpectedImprovement(
            self.emulator, best_f=self.objective.scores.max(), objective=self.objective)
        t, _ = optimize_acqf(acquisition, self.solver.bounds, q=1, num_restarts=4, raw_samples=64)
        self.T = torch.cat([self.T, t])
        self.curves = torch.cat([self.curves, self.run_solver(t[0])[None]])
        self.update()

    @property
    def best(self) -> int:
        return int(self.objective.scores.argmax())

    def main(self) -> None:
        torch.manual_seed(0)
        for _ in range(self.BO_RUNS):
            self.step()
        print("best t:", [f"{v:+.2f}" for v in self.T[self.best]])
        print("fitted:", self.fits[-1])
        print("true noise sd:", self.plant.noise_sd)
        Figures(self).save_all()


if __name__ == "__main__":
    UnknownBias().main()
