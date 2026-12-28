"""
Orthogonal calibration without an analytic gradient
===================================================

Plumlee's orthogonal prior is built from the model's gradient df/dt. In
Bayesian optimisation of an expensive model there is no such gradient. This
study asks how well we can do with an ESTIMATED one. It runs every step, in
order; each step is also a script of its own.

    step1_gradients.py   accuracy of the numerical gradients (Section 3.2 toy)
    step2_posteriors.py  what a gradient error does to the posterior of t
    step3_multi_parameter_toy.py
                         a toy with p parameters and a collinearity dial
    step4_dimension.py   how the numerical gradients degrade with p
    step5_calibration.py what that does to the calibration of p parameters

Shared by all steps:
    gradient_core.py     the plug-and-play gradients: analytic, finite
                         differences, GP emulator
    section32_toy.py     the Section 3.2 toy as a black-box simulator
    multi_parameter_toy.py
                         the toy with p parameters
    multi_parameter_calibration.py
                         data, objective J(t) and posterior for that toy

The formulation itself (losses, orthogonal kernel, posterior) is explained in
../unified_formulation/.

Run with:   uv run --group examples python examples/gradient_study/gradient_study.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from section32_toy import FIGURE_DIR, Section32GradientToy
from step1_gradients import Step1
from step2_posteriors import Step2
from step3_multi_parameter_toy import Step3
from step4_dimension import Step4
from step5_calibration import Step5


class GradientStudy:
    """All steps of the study. Steps 1 and 2 share the one-parameter toy."""

    def __init__(self):
        self.toy = Section32GradientToy()
        self.steps = [
            Step1(self.toy),
            Step2(self.toy),
            Step3(),                    # steps 3 to 5 bring their own toys
            Step4(),
            Step5(),
        ]

    def run(self) -> None:
        FIGURE_DIR.mkdir(exist_ok=True)
        for step in self.steps:
            step.run()
        print(f"\nFigures saved to {FIGURE_DIR}")


def main() -> None:
    GradientStudy().run()
    plt.show()


if __name__ == "__main__":
    main()
