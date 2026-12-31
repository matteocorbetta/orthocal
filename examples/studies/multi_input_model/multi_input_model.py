"""
Calibration with several inputs
===============================

An operating point is often a list of numbers: flow rate, wall temperature, pressure, ...
What changes in the calibration? This study runs every step, in order; each step is also a
script of its own.

    step1_which_average.py   two inputs: over which conditions do we average the error?
                             Answer: over our own set of x.
    step2_unknown_hyperparameters.py
                             bias size, noise and one lengthscale per input are unknown:
                             what is theta, and what is the bias at an unseen x?
    step3_everything_together.py
                             4 inputs, 4 parameters, 2 outputs, estimated gradient,
                             unknown hyperparameters: does it all hold together?

Shared by all steps:
    multi_input_core.py      a kernel with one lengthscale per input; averages over points
    input_hyperparameters.py averaging over the unknown hyperparameters
    bias_prediction.py       from data to theta, and then to the bias elsewhere
    full_calibration.py      the same for several outputs and parameters, any gradient
    operating_toy.py         a heated pipe with two operating conditions
    heat_exchanger_toy.py    four inputs, four parameters, two outputs
    test_*.py                checks of these modules

Run with (one line):
    uv run --group examples python
        examples/studies/multi_input_model/multi_input_model.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from step1_which_average import FIGURE_DIR, Step1
from step2_unknown_hyperparameters import Step2
from step3_everything_together import Step3


class MultiInputStudy:
    """All steps of the study."""

    def __init__(self):
        self.steps = [Step1(), Step2(), Step3()]

    def run(self) -> None:
        FIGURE_DIR.mkdir(exist_ok=True)
        for step in self.steps:
            step.run()
        print(f"\nFigures saved to {FIGURE_DIR}")


def main() -> None:
    MultiInputStudy().run()
    plt.show()


if __name__ == "__main__":
    main()
