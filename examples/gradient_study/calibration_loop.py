"""
The full calibration loop: Bayesian optimisation with an estimated gradient
===========================================================================

One turn of the loop:

    1. fit the emulator of f to all runs so far          -> gradient of the model
    2. from time to time, look for redundant directions  -> remedy, coordinates
    3. compute J at ALL runs with the current gradient   -> no model run needed
    4. ask the BO package where to run next
    5. run the model there

Step 3 is where this differs from an ordinary BO. J depends on the gradient, and
the gradient improves with every run, so the value of J at an OLD run changes too.
Since we saved its output curve, the new value is free. The BO package must be told
all the values again, every time. Keeping the old ones would mix objectives.

Four parts, all of which can be swapped:

    RunArchive   the runs: parameters and whole output curves
    Treatment    which gradient, which constraints, which coordinates to use now
    Advisor      the BO package (see botorch_advisor.py)
    objective    anything with score(output, provider, t, regularizer) -> J, and
                 expected_eta(provider, t, regularizer) -> how far to trust it
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from scipy.stats import qmc

from collinearity import CollinearityDiagnostic, DirectionProbe, Verdict
from constraint_regularizer import ConstraintRegularizer, DropRedundant, HardConstraint
from gradient_core import GPEmulator, GPEmulatorGradient, GradientProvider, ParameterBox, Simulator
from parameter_transform import (
    IdentityTransform,
    ParameterTransform,
    RemoveRedundant,
    TransformedGradient,
)


class Objective(Protocol):
    """What the loop needs from a calibration problem."""

    def score(self, output: np.ndarray, provider: GradientProvider | None, t: np.ndarray,
              regularizer: ConstraintRegularizer) -> float:
        """J at t, given the output curve of the run at t."""

    def expected_eta(self, provider: GradientProvider | None, t: np.ndarray,
                     regularizer: ConstraintRegularizer) -> float:
        """How far to trust the constraints imposed at t (constraint_regularizer.py)."""


class RunArchive:
    """Every model run, with its whole output curve. The cost is len(archive)."""

    def __init__(self, simulator: Simulator, x: np.ndarray, w: np.ndarray):
        self.simulator, self.x, self.w = simulator, x, w
        self.box: ParameterBox = simulator.box
        self.T = np.empty((0, self.box.p))
        self.F = np.empty((0, len(x)))

    def __len__(self) -> int:
        return len(self.T)

    def run(self, T: np.ndarray) -> np.ndarray:
        """Run the model at each row of T and save the results."""
        T = np.atleast_2d(T)
        F = np.array([self.simulator.f(self.x, t) for t in T])
        self.T, self.F = np.vstack([self.T, T]), np.vstack([self.F, F])
        return F


class ArchivedSimulator(Simulator):
    """The model, seen through the archive: whatever runs it, the run is saved."""

    def __init__(self, archive: RunArchive):
        self.archive, self.box = archive, archive.box

    def f(self, x, t):
        return self.archive.run(t)[0]


@dataclass(frozen=True)
class Plan:
    """How to compute J now, and in which coordinates to model it."""

    provider: GradientProvider | None
    regularizer: ConstraintRegularizer
    transform: ParameterTransform
    n_redundant: int = 0


# =============================================================================
# Treatments: what we do about the gradient
# =============================================================================
class Treatment(ABC):
    """Turns the runs so far into a Plan."""

    name: str

    @abstractmethod
    def plan(self, archive: RunArchive, best: np.ndarray, runs_left: int) -> Plan:
        """best: the best t so far. runs_left: a treatment may spend runs, up to this."""


class KnownGradient(Treatment):
    """No emulator of f: the exact gradient (a toy's privilege), or, with None, no
    orthogonality at all (Kennedy & O'Hagan)."""

    def __init__(self, provider: GradientProvider | None,
                 regularizer: ConstraintRegularizer = HardConstraint(), name: str = ""):
        self.provider, self.regularizer = provider, regularizer
        self.name = name or ("no gradient (K&O'H)" if provider is None else "exact gradient")

    def plan(self, archive, best, runs_left):
        return Plan(self.provider, self.regularizer, IdentityTransform(archive.box))


class EmulatedGradient(Treatment):
    """The gradient of a GP fitted to the runs. Every constraint imposed, original
    parameters: orthogonal calibration without the lessons of steps 6 to 8."""

    name = "GP gradient, impose all"

    def plan(self, archive, best, runs_left):
        gp = GPEmulatorGradient(GPEmulator(archive.box, archive.x).add_runs(archive.T, archive.F))
        return Plan(gp, HardConstraint(), IdentityTransform(archive.box))


class DiagnosedGradient(Treatment):
    """The same, plus the diagnosis of step 6 and the remedy of step 7.

    new_coordinates=True also removes the redundant directions from the coordinates of
    the emulators (step 8). Not the default: the direction is only estimated, and in
    step 9 this made the posterior computed from the runs worse.

    The diagnosis is made when there are `first_check` runs per parameter, and again
    each time the number of runs has grown by half. In between, the last one is kept.
    The probe runs are saved like all others, and teach the emulator too.
    """

    name = "GP gradient, redundancies removed"

    def __init__(self, first_check: float = 5.0, tolerance: float = 0.01, centres: int = 3,
                 new_coordinates: bool = False, seed: int = 0):
        self.new_coordinates = new_coordinates
        if not new_coordinates:
            self.name = "GP gradient, redundancies not imposed"
        self.first_check, self.tolerance, self.centres = first_check, tolerance, centres
        self.rng = np.random.default_rng(seed)
        self._next_check: float | None = None
        self._diagnosis = None

    def plan(self, archive, best, runs_left):
        if self._next_check is None:
            self._next_check = self.first_check * archive.box.p
        if len(archive) >= self._next_check:
            self._diagnosis = self._examine(archive, best, runs_left)
            self._next_check = 1.5 * len(archive)
        if self._diagnosis is None or self._diagnosis[1] == 0:
            return EmulatedGradient().plan(archive, best, runs_left)
        report, n = self._diagnosis
        transform = (RemoveRedundant(report, n, archive.box) if self.new_coordinates
                     else IdentityTransform(archive.box))
        gradient = TransformedGradient.from_runs(archive.T, archive.F, archive.x, transform)
        return Plan(gradient, DropRedundant(report, n, archive.box), transform, n)

    def _near(self, best: np.ndarray, n: int, box: ParameterBox) -> np.ndarray:
        z = self.rng.standard_normal((n, box.p))
        return np.clip(best + 0.1 * box.width * z, box.low, box.high)

    def _examine(self, archive: RunArchive, best: np.ndarray, runs_left: int):
        """The report, and how many directions are redundant."""
        box = archive.box
        gp = GPEmulatorGradient(GPEmulator(box, archive.x).add_runs(archive.T, archive.F))
        report = CollinearityDiagnostic(gp, archive.x, archive.w, box, self.tolerance).examine(
            self._near(best, 40, box))
        probe = DirectionProbe(ArchivedSimulator(archive), archive.x, archive.w)
        n = 0
        for direction in report.directions[:-1]:
            undecided = direction.verdict is Verdict.UNDECIDED
            if undecided:
                if runs_left < 2 * self.centres:
                    break
                runs_left -= 2 * self.centres
            if probe.verdict(direction, self._near(best, self.centres, box),
                             self.tolerance) is not Verdict.REDUNDANT:
                break
            n += 1
        return report, n


# =============================================================================
# The BO package, and the loop
# =============================================================================
class Advisor(ABC):
    """A BO package: given values of J, where should the model be run next?"""

    @abstractmethod
    def suggest(self, T: np.ndarray, J: np.ndarray, transform: ParameterTransform) -> np.ndarray:
        """The next t, inside the box. `transform` gives the coordinates in which J is
        best modelled; an advisor may ignore it."""


@dataclass
class LoopHistory:
    """What happened, one entry per turn."""

    runs: list[int] = field(default_factory=list)
    best: list[np.ndarray] = field(default_factory=list)            # best t so far
    n_redundant: list[int] = field(default_factory=list)
    J: list[np.ndarray] = field(default_factory=list)                # at all runs so far
    eta: list[float] = field(default_factory=list)                   # expected, at `best`
    plan: Plan | None = None                                        # the last one
    archive: RunArchive | None = None


    def emulated_output(self) -> Callable[[np.ndarray], np.ndarray]:
        """The model's curve at any t, predicted from the runs, in the coordinates of the
        last plan. With it J, and so the posterior of t, costs no more model runs."""
        a, transform = self.archive, self.plan.transform
        gp = GPEmulator(transform.box, a.x).add_runs(transform.to_search(a.T), a.F)
        return lambda t: gp.mean(transform.to_search(t))


class CalibrationLoop:
    """Bayesian optimisation of J with a fixed budget of model runs."""

    def __init__(self, objective: Objective, archive: RunArchive, treatment: Treatment,
                 advisor: Advisor, seed: int = 0):
        self.objective, self.archive = objective, archive
        self.treatment, self.advisor, self.seed = treatment, advisor, seed

    def _all_J(self, plan: Plan) -> np.ndarray:
        """J at every run, with the current plan."""
        a = self.archive
        return np.array([self.objective.score(f, plan.provider, t, plan.regularizer)
                         for t, f in zip(a.T, a.F)])

    def run(self, initial: int, budget: int) -> LoopHistory:
        """`initial` runs spread over the box, then one at a time up to `budget`."""
        a, box = self.archive, self.archive.box
        a.run(box.low + qmc.LatinHypercube(box.p, rng=self.seed).random(initial) * box.width)
        history = LoopHistory(archive=a)
        best = a.T[0]
        while True:
            plan = self.treatment.plan(a, best, budget - len(a))
            J = self._all_J(plan)
            best = a.T[np.argmax(J)]
            history.runs.append(len(a))
            history.best.append(best)
            history.J.append(J)
            history.n_redundant.append(plan.n_redundant)
            history.eta.append(self.objective.expected_eta(plan.provider, best,
                                                           plan.regularizer))
            history.plan = plan
            if len(a) >= budget:
                return history
            a.run(self.advisor.suggest(a.T, J, plan.transform))
