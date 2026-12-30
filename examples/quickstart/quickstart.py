"""
Quickstart: calibrate a solver with orthocal and BoTorch
========================================================

We measured a heat exchanger at 16 flow rates x: its temperature and its pressure drop. We also
have a MODEL of it, which computes the same two outputs from x and from 3 parameters t. We do not
know t. To fit the model is to find the t that brings it closest to the measurements.

But the model is not perfect. Even at the best t, something is left over, the bias:

    y  =  f(x, t)  + zeta(x)  +  epsilon.

    (measurement = model + bias + noise)

We want the best t, and also the bias. The difficulty is that a flexible bias can repair almost
any t, so the data alone cannot choose t. orthocal therefore makes the bias ORTHOGONAL to the
gradient of the model with respect to t. For each parameter t_k:

    sum over the points x of   zeta(x) * d f(x, t) / d t_k   =   0.

(With several outputs, the sum also runs over the outputs, each divided by its scale squared.)
In words: the bias may not contain anything that a small change of t could have explained.

BoTorch chooses which t to try next. orthocal tells it how good each t is.

This file has three parts:

    1. HeatExchanger    the model to fit. In your work: your own simulation code, the "solver"
    2. Plant            the real heat exchanger, which we measure. In your work: your data
    3. Quickstart       the fit, with orthocal and BoTorch

Run with:   uv run --group examples python examples/quickstart/quickstart.py
It takes a few seconds, shows six figures, and saves them in examples/quickstart/figures/:

    1_problem.png       the measurements, the model before the fit, and what the best fit misses
    2_parameters.png    what t1, t2 and t3 do to the model
    3_fit.png           the predictions with no bias, and with a bias without / with orthogonality
    4_idea.png          why orthogonality is needed, and what it does
    5_best_t.png        the t of the same three fits, and how uncertain it is
    6_search.png        the objective function J at every run

THREE WAYS TO FIT. Figures 3 and 5 compare them:

    no bias
        The usual fit, least squares. t is well determined, but the prediction is poor: the model
        cannot follow the measurements.
    bias without orthogonality
        The prediction is good. But the bias competes with t, so many different t are almost
        equally good, and t is uncertain.
    bias with orthogonality
        This is orthocal. The prediction is just as good, and t is as well determined as with no
        bias, with almost the same value.

The best t is not the t inside Plant. A part of the missing physics looks just like a change of
t. The measurements cannot tell the two apart, and orthogonality gives this part to the model.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import torch
from botorch.acquisition import qLogExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize
from botorch.optim import optimize_acqf
from figures import Figures
from gpytorch.mlls import ExactMarginalLogLikelihood
from torch import Tensor

from orthocal import FixedHyperparameters, OrthogonalBias
from orthocal.adapters.botorch import OrthogonalObjective

torch.set_default_dtype(torch.double)


# ---- 1. the model to fit --------------------------------------------------------------
class HeatExchanger:
    """The model, or solver. Hot pipes warm up a flow that enters at 300 K:

        transfer     =  1.2 exp(0.5 t1 - 0.3 t2) / flow^0.6
        temperature  =  300 + 60 (1 - exp(-transfer))
        pressure     =  exp(0.3 t2) flow^(1.6 + 0.4 t3)

    Here flow is the mass flow rate in kg/s, from 0.5 to 2. The input x is the same flow rate, scaled
    to [0, 1], so it has no units: flow = 0.5 + 1.5 x. We choose x in the experiment, so we know it.
    The parameters t are unknown. Each one is scaled to go from -1 to 1:

        t1  heat transfer
        t2  dirt in the pipes: less heat transfer, more pressure drop
        t3  how the pressure drop grows with the flow

    Here one run takes no time. A real solver can take hours, so we want to use few runs.
    """

    outputs = ("temperature [K]", "pressure drop [bar]")
    bounds = torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])    # lowest t, highest t

    def run(self, x: Tensor, t: Tensor) -> Tensor:
        """The two outputs at all the points x, shape (n, 2)."""
        flow     = 0.5 + 1.5 * x  # flow rate from normalized [0, 1] to kg/s
        transfer = 1.2 * torch.exp(0.5 * t[0] - 0.3 * t[1]) * flow**-0.6
        # compute temperatuer and pressure
        temperature = 300 + 60 * (1 - torch.exp(-transfer))
        pressure = torch.exp(0.3 * t[1]) * flow ** (1.6 + 0.4 * t[2])
        return torch.stack([temperature, pressure], dim=-1)


# ---- 2. the measurements --------------------------------------------------------------
class Plant:
    """The real heat exchanger. We invent it here, to have something to measure: it is the model
    at some t, plus physics that the model does not have. So no t is perfect."""

    t = torch.tensor([-0.1, 0.3, 0.2])
    noise_sd = torch.tensor([0.5, 0.03])                            # K, bar

    def __init__(self, solver: HeatExchanger):
        self.solver = solver

    def truth(self, x: Tensor) -> Tensor:
        missing_physics = torch.stack([7 * torch.exp(-((x - 0.65) / 0.16) ** 2),
                               0.15 * torch.sin(9 * x)], dim=-1)
        return self.solver.run(x, self.t) + missing_physics

    def measure(self, x: Tensor) -> Tensor:
        noise = torch.randn(len(x), 2, generator=torch.Generator().manual_seed(1))
        return self.truth(x) + self.noise_sd * noise


# ---- 3. the fit -----------------------------------------------------------------------
class Quickstart:
    FIRST_RUNS, BO_RUNS = 10, 12

    def __init__(self):
        self.solver = HeatExchanger()                               # the model to fit
        self.plant = Plant(self.solver)
        self.x = torch.linspace(0, 1, 16)                           # where we measured
        self.y = self.plant.measure(self.x)                         # (16 points, 2 outputs)

        # orthocal, once: the experiment, and what we expect of the bias.
        self.bias = OrthogonalBias(self.x, self.y, FixedHyperparameters(
            bias_sd=[4.0, 0.15],                    # typical size, one per output: K, bar
            lengthscales=[[0.2], [0.3]],            # how fast it changes with x
            noise_sd=self.plant.noise_sd))          # measurement error: K, bar

        # The first runs of the solver, at values of t spread over the box.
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
        # BoTorch: the emulator, a GP that learns from the runs so far and predicts the solver's
        # curves at any other t. It is fast, so we can ask it about thousands of t.
        tiny = 1e-5 * self.curves.var(dim=0).expand_as(self.curves)
        self.emulator = SingleTaskGP(self.T, self.curves, tiny, input_transform=Normalize(3))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(self.emulator.likelihood, self.emulator))
        # orthocal: how good is a curve, if the bias must be orthogonal to the gradient?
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

    def best_without_bias(self) -> Tensor:
        """The usual fit, for comparison: least squares, no bias, no orthocal. It calls the solver
        many times, which we can afford only because this solver is a formula."""
        t = torch.zeros(3, requires_grad=True)
        search = torch.optim.LBFGS([t], max_iter=100, line_search_fn="strong_wolfe")

        def squared_gaps() -> Tensor:
            search.zero_grad()
            # Kelvin and bar cannot be added, so each gap is divided by the noise of its output.
            gaps = (self.y - self.solver.run(self.x, t)) / self.plant.noise_sd
            loss = gaps.square().sum()
            loss.backward()
            return loss

        search.step(squared_gaps)
        return t.detach()

    def main(self) -> None:
        torch.manual_seed(0)
        for _ in range(self.BO_RUNS):
            self.step()
        print("best t, no bias:                ", [f"{v:+.3f}" for v in self.best_without_bias()])
        print("best t, bias with orthogonality:", [f"{v:+.3f}" for v in self.T[self.best]])
        print("\ndirections of t, and whether orthogonality is imposed there:")
        print(self.objective.directions)
        with torch.no_grad():
            mean, sd = self.corrected(torch.tensor([0.5]))
        print("\nprediction at x = 0.5, model + bias with orthogonality (± 2 sd):")
        for name, m, d in zip(self.solver.outputs, mean[0], sd[0]):
            print(f"    {name}: {m:.2f} ± {2 * d:.2f}")
        Figures(self).save_all()
        plt.show()


if __name__ == "__main__":
    Quickstart().main()
