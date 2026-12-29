"""
Quickstart: calibrate a solver with orthocal and BoTorch
========================================================

We measured a heat exchanger at 16 flow rates, and we have a solver with 3 unknown parameters t.
The solver is not perfect:

    measurement  =  solver(x, t)  +  bias(x)  +  noise.

We want the best t, and also the bias. The difficulty is that a flexible bias can repair almost
any t, so the data alone cannot choose. orthocal adds one rule:

    the bias may not contain anything that a small change of t could have explained.

BoTorch chooses where to run the solver. orthocal tells it how good a run is.

Run with:   uv run --group examples python examples/quickstart/quickstart.py
It takes a few seconds, and saves three figures in examples/quickstart/figures/:

    1_idea.png      why the rule is needed, and what it does
    2_search.png    the score of every run
    3_result.png    the solver at the best t, and the solver corrected with the bias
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
from heat_exchanger import HeatExchanger, Plant
from torch import Tensor

from orthocal import FixedHyperparameters, OrthogonalBias
from orthocal.adapters.botorch import OrthogonalObjective


class Quickstart:
    FIRST_RUNS, BO_RUNS = 10, 12

    def __init__(self):
        self.solver = HeatExchanger()
        self.plant = Plant(self.solver)
        self.x = torch.linspace(0, 1, 16)
        self.y = self.plant.measure(self.x)                         # (16 points, 2 outputs)

        # orthocal, once: the experiment, and what we expect of the bias.
        self.bias = OrthogonalBias(self.x, self.y, FixedHyperparameters(
            bias_sd=[4.0, 0.15],                    # typical size, one per output: K, bar
            lengthscales=[[0.2], [0.3]],            # how fast it changes with x
            noise_sd=self.plant.noise_sd))          # measurement error: K, bar

        # The first runs of the solver, spread over the box.
        low, high = self.solver.bounds
        u = torch.quasirandom.SobolEngine(3, scramble=True, seed=0).draw(self.FIRST_RUNS)
        self.T = low + u * (high - low)                             # (runs, 3)
        self.curves = torch.stack([self.run_solver(t) for t in self.T])     # (runs, 16 x 2)
        self.update()

    def run_solver(self, t: Tensor) -> Tensor:
        """One run, flattened: BoTorch wants one row of numbers per run."""
        return self.solver.run(self.x, t).flatten()

    def update(self) -> None:
        """After each run: refit the emulator, and score all the runs again."""
        # BoTorch: a GP that predicts the solver's curves at any t.
        tiny = 1e-5 * self.curves.var(dim=0).expand_as(self.curves)
        self.emulator = SingleTaskGP(self.T, self.curves, tiny, input_transform=Normalize(3))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(self.emulator.likelihood, self.emulator))
        # orthocal: how good is a curve, if the bias must follow the rule?
        self.objective = OrthogonalObjective(self.bias, self.emulator, self.T, self.curves)

    def step(self) -> None:
        """One turn of Bayesian optimisation. Any Monte Carlo acquisition will do."""
        acquisition = qLogExpectedImprovement(
            self.emulator, best_f=self.objective.scores.max(), objective=self.objective)
        t, _ = optimize_acqf(acquisition, self.solver.bounds, q=1, num_restarts=4, raw_samples=64)
        self.T = torch.cat([self.T, t])
        self.curves = torch.cat([self.curves, self.run_solver(t[0])[None]])
        self.update()

    @property
    def best(self) -> int:
        """The run with the highest score."""
        return int(self.objective.scores.argmax())

    def corrected(self, x_new: Tensor) -> tuple[Tensor, Tensor]:
        """The solver at the best t plus the predicted bias, at any x: mean and sd."""
        t = self.T[self.best]
        bias = self.objective.bias_at(t).posterior(x_new, self.curves[self.best])
        return self.solver.run(x_new, t) + bias.mean, bias.stddev

    def main(self) -> None:
        import matplotlib.pyplot as plt
        torch.manual_seed(0)
        for _ in range(self.BO_RUNS):
            self.step()
        print("best t:", [f"{v:+.2f}" for v in self.T[self.best]])
        print(f"\ndirections of t, and whether the rule is imposed there:\n{self.objective.directions}")
        plt.show()
        Figures(self).save_all()


if __name__ == "__main__":
    
    Quickstart().main()
    
    
