"""
How sure are we of the parameters?
==================================

The other examples end with the best t. Here we go one step further, and compute how uncertain t
is. The model is simple on purpose: one input, one output, two parameters.

THE PROBLEM. Hot water cools down in a tank. We measured its temperature 9 times, and we have a
model of it:

    f(x, t)  =  20  +  t1 exp(-t2 x)

    x    time, in hours. We know it.
    20   temperature of the room, in °C. We know it.
    t1   how much hotter than the room the water is at the start, in °C. Unknown.
    t2   how fast the water cools down, in 1/hour. Unknown.

The model is not perfect. It takes the temperature of the room as constant, but in reality it goes
up and down. So, as in the other examples,

    y  =  f(x, t)  +  zeta(x)  +  epsilon.

    (measurement = model + bias + noise)

WHY t IS UNCERTAIN. With another noise, the same experiment would give another best t. The larger
the noise, the less sure we are of t. But we do not know how large the noise is. It is one of the
HYPERPARAMETERS, with the size of the bias and its lengthscale (how fast it changes with x). With
only 9 measurements, we cannot tell whether the gaps between model and measurements are almost all
bias, or a good part of them is noise. If the noise is small, t is well known. If not, it is not.

TWO WAYS TO DEAL WITH IT

    fitted hyperparameters
        Take the most plausible values, and treat them as certain. Fast, and good for the search.
        But if the noise it finds is too small, we are too sure of t.
    averaged hyperparameters
        Take many sets of values. Each one gives its own answer for t, and the final answer is
        their average. The sets that explain the measurements better count more.

So we search with fitted hyperparameters, and average once, after the last run.

If you know the noise, give it to orthocal: FittedHyperparameters(noise_sd=0.8). If you can measure
more, do it. Averaging is for when you can do neither. README.md compares the three.

FROM J TO THE UNCERTAINTY OF t. The objective function J(t) of orthocal is the logarithm of the
probability of t given the measurements, up to a constant. So

    probability of t  =  exp(J(t)) / sum of exp(J) over all t.

With two parameters we can compute this on a grid of t around the best run. The model is not run
there: the emulator predicts its curves.

THE PREDICTION. For one t, the prediction is the model at that t, plus the bias that orthocal
predicts there. But many t are possible. So we draw 300 values of t from their probability, make
the prediction with each one, and average. The spread between them is the part of the uncertainty
that comes from t.

This file has five parts:

    1. Tank                  the model. In your work: your own simulation code
    2. RealTank              the real tank, which we measure. In your work: your data
    3. Posterior             the probability of every t on a grid: mean, sd and range
    4. Prediction            model + bias, with the uncertainty of the bias and of t
    5. UncertaintyOnParams   the search, and then the uncertainty of t and of the prediction

Run with:   uv run --group examples python examples/uncertainty_on_params/uncertainty_on_params.py
It takes about 15 seconds, shows five figures, and saves them in
examples/uncertainty_on_params/figures/:

    1_problem.png       the measurements, the best model with no bias, and what it misses
    2_parameters.png    what t1 and t2 do to the model
    3_average.png       two explanations of the same measurements, and what they say about t1 and t2
    4_uncertainty.png   the uncertainty of t, with fitted and with averaged hyperparameters
    5_prediction.png    model + bias, with the uncertainty of the bias and of t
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

from orthocal import AveragedHyperparameters, OrthogonalBias
from orthocal.adapters.botorch import OrthogonalObjective

torch.set_default_dtype(torch.double)


# ---- 1. the model ---------------------------------------------------------------------
class Tank:
    """The model, or solver:   temperature = 20 + t1 exp(-t2 x),   with x the time in hours."""

    bounds = torch.tensor([[40.0, 0.3], [80.0, 1.1]])               # lowest t, highest t

    def run(self, x: Tensor, t: Tensor) -> Tensor:
        """The temperature at the times x (n,), shape (n, 1): one column, because one output."""
        return (20 + t[0] * torch.exp(-t[1] * x))[:, None]


# ---- 2. the measurements --------------------------------------------------------------
class RealTank:
    """The real tank. We invent it here, to have something to measure: it is the model at some t,
    plus the ups and downs of the room, which the model does not have."""

    noise_sd = 0.8                                                  # °C. We do not tell orthocal

    def __init__(self, solver: Tank):
        self.solver = solver

    def truth(self, x: Tensor) -> Tensor:
        room = 2.0 * torch.sin(2.5 * x)
        return self.solver.run(x, torch.tensor([60.0, 0.6])) + room[:, None]

    def measure(self, x: Tensor, seed: int) -> Tensor:
        noise = torch.randn(len(x), 1, generator=torch.Generator().manual_seed(seed))
        return self.truth(x) + self.noise_sd * noise


# ---- 3. the probability of t ----------------------------------------------------------
class Posterior:
    """The probability of every t on a grid around the best run, given the measurements."""

    POINTS = 201                                                    # per parameter
    #: How far the grid goes from the best run. It must hold all the t with a high J: if the
    #: probability is not close to 0 at the edge of the grid, make it wider.
    HALF_WIDTH = 8.0, 0.16                                          # °C, 1/hour

    def __init__(self, objective: OrthogonalObjective, emulator: SingleTaskGP, best: Tensor):
        self.t1, self.t2 = (torch.linspace(middle - half, middle + half, self.POINTS)
                            for middle, half in zip(best.tolist(), self.HALF_WIDTH))
        self.t = torch.cartesian_prod(self.t1, self.t2)             # (201 x 201 points, 2)
        with torch.no_grad():
            J = torch.cat([objective(emulator.posterior(t).mean, t) for t in self.t.split(2000)])
        self.probability = J.softmax(dim=0)                         # exp(J) / sum of exp(J)

    @property
    def mean(self) -> Tensor:
        return self.probability @ self.t

    @property
    def sd(self) -> Tensor:
        return (self.probability @ (self.t - self.mean) ** 2).sqrt()

    def of_each(self) -> tuple[Tensor, Tensor]:
        """The probability of t1 alone and of t2 alone: the sum over the other one."""
        table = self.probability.view(self.POINTS, self.POINTS)
        return table.sum(dim=1), table.sum(dim=0)

    def draw(self, draws: int) -> Tensor:
        """Values of t, taken at random with their probability. (draws, 2)"""
        return self.t[self.probability.multinomial(draws, replacement=True)]

    def range(self, level: float = 0.9) -> Tensor:
        """One row per parameter: its lowest and highest value, with probability `level` between."""
        ends = torch.tensor([(1 - level) / 2, (1 + level) / 2])
        return torch.stack([values[torch.searchsorted(share.cumsum(dim=0), ends)]
                            for values, share in zip((self.t1, self.t2), self.of_each())])


# ---- 4. the prediction ----------------------------------------------------------------
class Prediction:
    """Model + bias at new times, averaged over many t. Everything has shape (m, 1).

    objective    J with averaged hyperparameters
    t            values of t to average over, (draws, 2)
    curves       the model at these t, at the measured times, (draws, 9)
    new_curves   the same, at the new times, (draws, m)
    """

    def __init__(self, objective: OrthogonalObjective, t: Tensor, curves: Tensor, x_new: Tensor,
                 new_curves: Tensor):
        with torch.no_grad():
            bias = objective.bias_at(t).posterior(x_new, curves)
            each = new_curves[..., None] + bias.mean                # one prediction for each t
            self.mean = each.mean(dim=0)
            self.sd_from_t = each.std(dim=0, correction=0)          # how much they differ
            self.sd_from_bias = bias.variance.mean(dim=0).sqrt()    # for one t, how sure we are
            self.sd = (self.sd_from_t**2 + self.sd_from_bias**2).sqrt()


# ---- 5. the search, and then the uncertainty ------------------------------------------
class UncertaintyOnParams:
    FIRST_RUNS, BO_RUNS = 6, 6

    def __init__(self, seed: int = 0):
        self.solver = Tank()
        self.plant = RealTank(self.solver)
        self.x = torch.linspace(0, 4, 9)                            # every half hour, for 4 hours
        self.y = self.plant.measure(self.x, seed)                   # (9 times, 1 output)

        # The first runs of the solver, at values of t spread over the box.
        low, high = self.solver.bounds
        u = torch.quasirandom.SobolEngine(2, scramble=True, seed=0).draw(self.FIRST_RUNS)
        self.T = low + u * (high - low)                             # (runs, 2)
        self.curves = torch.stack([self.run_solver(t) for t in self.T])         # (runs, 9)

    @property
    def best(self) -> Tensor:
        """The t of the run with the highest J."""
        return self.T[self.fitted.scores.argmax()]

    def run_solver(self, t: Tensor) -> Tensor:
        return self.solver.run(self.x, t).flatten()

    def objective(self, bias: OrthogonalBias) -> OrthogonalObjective:
        """The objective function J, with all the runs made so far."""
        return OrthogonalObjective(bias, self.emulator, self.T, self.curves)

    def posterior(self, objective: OrthogonalObjective) -> Posterior:
        return Posterior(objective, self.emulator, self.best)

    def emulate(self, curves: Tensor) -> SingleTaskGP:
        """The emulator: a GP that learns from the runs, and predicts the curve at any other t."""
        tiny = 1e-5 * curves.var(dim=0).expand_as(curves)
        emulator = SingleTaskGP(self.T, curves, tiny, input_transform=Normalize(2))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(emulator.likelihood, emulator))
        return emulator

    def search(self) -> None:
        """The same search as in the other examples, with fitted hyperparameters."""
        bias = OrthogonalBias(self.x, self.y)
        self.emulator = self.emulate(self.curves)
        self.fitted = self.objective(bias)
        for _ in range(self.BO_RUNS):
            acquisition = qLogExpectedImprovement(
                self.emulator, best_f=self.fitted.scores.max(), objective=self.fitted)
            t, _ = optimize_acqf(acquisition, self.solver.bounds, q=1, num_restarts=4,
                                 raw_samples=64)
            self.T = torch.cat([self.T, t])
            self.curves = torch.cat([self.curves, self.run_solver(t[0])[None]])
            self.emulator = self.emulate(self.curves)
            self.fitted = self.objective(bias)

    def uncertainty(self) -> None:
        """After the last run. No new runs of the solver."""
        bias = OrthogonalBias(self.x, self.y, AveragedHyperparameters())
        self.averaged = self.objective(bias)
        self.posterior_fitted = self.posterior(self.fitted)
        self.posterior_averaged = self.posterior(self.averaged)

    def predict(self) -> None:
        """Model + bias at new times, first at the best t only, then with the uncertainty of t."""
        self.x_new = torch.linspace(0, 4, 81)
        # A run of the model gives the temperature at all times, so we need no new runs. In your
        # work: when you run your model, save its outputs at the new points too.
        runs = torch.stack([self.solver.run(self.x_new, t).flatten() for t in self.T])
        new_emulator = self.emulate(runs)
        self.at_best, self.at_all = (
            Prediction(self.averaged, t, self.emulator.posterior(t).mean, self.x_new,
                       new_emulator.posterior(t).mean)
            for t in (self.best[None], self.posterior_averaged.draw(300)))

    def best_without_bias(self, y: Tensor) -> Tensor:
        """The usual fit, for comparison: least squares, no bias, no orthocal. It calls the solver
        many times, which we can afford only because this solver is a formula."""
        t = self.solver.bounds.mean(dim=0).requires_grad_()
        search = torch.optim.LBFGS([t], max_iter=200, line_search_fn="strong_wolfe")

        def squared_gaps() -> Tensor:
            search.zero_grad()
            loss = (y - self.solver.run(self.x, t)).square().sum()
            loss.backward()
            return loss

        search.step(squared_gaps)
        return t.detach()

    def main(self) -> None:
        torch.manual_seed(0)
        self.search()
        self.uncertainty()
        self.predict()
        print(f"best t: t1 = {self.best[0]:.1f} °C, t2 = {self.best[1]:.3f} 1/hour\n")
        for name, posterior in (("fitted", self.posterior_fitted),
                                ("averaged", self.posterior_averaged)):
            (low1, high1), (low2, high2) = posterior.range().tolist()
            print(f"90% range, {name + ' hyperparameters:':26}"
                  f"t1 from {low1:.1f} to {high1:.1f}, t2 from {low2:.3f} to {high2:.3f}")
        print("\nfitted hyperparameters:  ", self.fitted.bias.hyperparameters)
        print("averaged (90% ranges):   ", self.averaged.bias.hyperparameters)
        print("true noise sd:           ", self.plant.noise_sd)
        print("\nsd of the prediction, model + bias (average over the new times)")
        print(f"    at the best t only:           {self.at_best.sd.mean():.2f} °C")
        print(f"    with the uncertainty of t:    {self.at_all.sd.mean():.2f} °C")
        Figures(self).save_all()
        plt.show()


if __name__ == "__main__":
    UncertaintyOnParams().main()
