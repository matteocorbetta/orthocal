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

The model to fit is the solver of a pump. It computes the head, that is, how high the pump can
lift the water, from two inputs x, flow and speed, and from two unknown parameters t. We measured
the head at 40 operating points x, and we look for the best t.

This file has three parts:

    1. Pump             the model to fit. In your work: your own simulation code
    2. RealPump         the real pump, which gives the measurements. In your work: your data
    3. UnknownBias      the fit, with orthocal and BoTorch

Run with:   uv run --group examples python examples/unknown_bias/unknown_bias.py
It takes a few seconds, shows six figures, and saves them in examples/unknown_bias/figures/:

    1_model.png             the model over flow and speed, before any fit, and what t1 and t2 do
    2_fit.png               the fits with no bias, and with a bias with orthogonality
    3_best_t.png            the best t of the two fits, and how uncertain t is
    4_why_it_matters.png    three guesses of the hyperparameters, and the fitted ones
    5_hyperparameters.png   the fitted values after each run of the solver
    6_new_points.png        errors at new operating points, with and without the bias

ORTHOGONALITY. As in the quickstart, orthocal makes the bias orthogonal to the gradient of the
model with respect to t. For each parameter t_k:

    sum over the points x of   bias(x) * d model(x, t) / d t_k   =   0.

In words: the bias may not contain anything that a small change of t could have explained.

NO BIAS, AND BIAS WITH ORTHOGONALITY. The usual fit has no bias: it takes the t with the smallest
squared gaps between model and measurements. Figures 2 and 3 compare it with orthocal. The best t
is almost the same: thanks to orthogonality the model explains all it can, and the bias adds only
what no change of t can explain. A bias without orthogonality competes with t, and t becomes
uncertain (figure 3).

The best t is not the t inside RealPump. A part of the recirculation looks just like a change of
t. The measurements cannot tell the two apart, and orthogonality gives this part to the model.

If you know the measurement noise, say so. It is the most useful of these numbers, above all with
few measurements:

    OrthogonalBias(x, y, FittedHyperparameters(noise_sd=0.4))

CAVEAT. A fit gives ONE set of values and treats it as certain. That is fine to find the best t.
But with few measurements we may then look too sure of t and of the bias.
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
class Pump:
    """The model, or solver:

        head  =  60 exp(0.2 t1) speed^2  -  25 exp(0.5 t2) flow^2

    The inputs x are flow and speed, both scaled to [0, 1]. We choose them in the experiment, so
    we know them. The parameters t are unknown. Each one is scaled to go from -1 to 1:

        t1  head at zero flow
        t2  losses, which grow with the flow
    """

    inputs, output = ("flow", "speed"), "head [m]"
    bounds = torch.tensor([[-1.0, -1.0], [1.0, 1.0]])               # lowest t, highest t

    def run(self, x: Tensor, t: Tensor) -> Tensor:
        """The head at the points x (n, 2), shape (n, 1)."""
        flow, speed = 0.1 + 0.9 * x[:, 0], 0.7 + 0.3 * x[:, 1]
        head = 60 * torch.exp(0.2 * t[0]) * speed**2 - 25 * torch.exp(0.5 * t[1]) * flow**2
        return head[:, None]


# ---- 2. the measurements --------------------------------------------------------------
class RealPump:
    """The real pump. We invent it here, to have something to measure: it is the model at some t,
    plus a recirculation of the water that the model does not have. The recirculation comes and
    goes with the flow, and hardly depends on the speed."""

    noise_sd = 0.4                                                  # m

    def __init__(self, solver: Pump):
        self.solver = solver

    def truth(self, x: Tensor) -> Tensor:
        flow, speed = x[:, :1], x[:, 1:]
        recirculation = 2.5 * torch.sin(9 * flow + 0.5) * (1 + 0.2 * speed)
        return self.solver.run(x, torch.tensor([0.2, -0.3])) + recirculation

    def measure(self, x: Tensor) -> Tensor:
        noise = torch.randn(len(x), 1, generator=torch.Generator().manual_seed(2))
        return self.truth(x) + self.noise_sd * noise


# ---- 3. the fit -----------------------------------------------------------------------
class UnknownBias:
    FIRST_RUNS, BO_RUNS = 6, 6

    def __init__(self):
        self.solver = Pump()                                                # the model to fit
        self.plant = RealPump(self.solver)
        flows, speeds = torch.linspace(0, 1, 10), torch.linspace(0, 1, 4)
        self.x = torch.cartesian_prod(flows, speeds)                        # (40 points, 2 inputs)
        self.y = self.plant.measure(self.x)                                 # (40 points, 1 output)

        # orthocal, once. No hyperparameters: they will be fitted.
        self.bias = OrthogonalBias(self.x, self.y)

        # The first runs of the solver, at values of t spread over the box.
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

    def best_without_bias(self) -> Tensor:
        """The usual fit, for comparison: least squares, no bias, no orthocal. It calls the solver
        many times, which we can afford only because this solver is a formula."""
        t = torch.zeros(2, requires_grad=True)
        search = torch.optim.LBFGS([t], max_iter=100, line_search_fn="strong_wolfe")

        def squared_gaps() -> Tensor:
            search.zero_grad()
            loss = (self.y - self.solver.run(self.x, t)).square().sum()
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
        print("fitted:", self.fits[-1])
        print("true noise sd:", self.plant.noise_sd)
        Figures(self).save_all()
        plt.show()


if __name__ == "__main__":
    UnknownBias().main()
