"""
Calibration with several outputs
================================

A real model often predicts q quantities at once, in different units, with one set of
parameters. This study asks what the objective of the calibration, J(t), becomes. It runs
every step, in order; each step is also a script of its own.

    step1_two_outputs.py     one parameter, two outputs that disagree about it:
                             which orthogonality condition is the right one?
    step2_own_hyperparameters.py
                             each output has its own unknown bias and noise
    step3_estimated_gradient.py
                             two parameters and emulated gradients: which directions
                             of t can the outputs see together?
    step4_partly_blind.py    four parameters, a direction that is hard to see, and
                             unknown bias and noise: what to do with a faint condition?

Shared by all steps:
    multi_output_core.py     scales, loss, conditions, prior and likelihood for q outputs
    output_hyperparameters.py    averaging over 3 q hyperparameters
    stacked_gradient.py      the tools of gradient_study/ for several outputs
    multi_output_trust.py    the error of the conditions, and the soft constraint
    two_output_toy.py        a heated pipe: temperature and pressure drop
    phase_toy.py             two or four parameters, and a dial for what each output sees
    test_*.py                checks of these modules

Run with (one line):
    uv run --group examples python
        examples/studies/multioutput_objective/multioutput_objective.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from step1_two_outputs import FIGURE_DIR, Step1
from step2_own_hyperparameters import Step2
from step3_estimated_gradient import Step3
from step4_partly_blind import Step4


class MultiOutputStudy:
    """All steps of the study."""

    def __init__(self):
        self.steps = [Step1(), Step2(), Step3(), Step4()]

    def run(self) -> None:
        FIGURE_DIR.mkdir(exist_ok=True)
        for step in self.steps:
            step.run()
        print(f"\nFigures saved to {FIGURE_DIR}")


def main() -> None:
    MultiOutputStudy().run()
    plt.show()


if __name__ == "__main__":
    main()
