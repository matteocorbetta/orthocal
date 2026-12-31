"""
Estimating the bias hyperparameters
===================================

gradient_study/ fixed the size and the lengthscale of the bias, and the measurement
noise, at values chosen by hand. In a real problem they are unknown, and have to be
estimated from the same data as t. This study asks how, and what it changes. It runs
every step, in order; each step is also a script of its own.

    step1_what_data_say.py   can the data tell us the hyperparameters?
    step2_many_t.py          which ones to use when we try many t?
    step3_estimated_gradient.py
                             the same with an estimated gradient: can we trust it?

Shared by all steps:
    bias_likelihood.py       log p(Y | t, psi), and the best psi
    hyperparameter_treatment.py
                             refit at each t, one shared estimate, or average
    gradient_trust.py        eta when the lengthscale is unknown
    bias_toy.py              data sets with a known bias, drawn from the prior
    test_*.py                checks of these modules

Run with (one line):
    uv run --group examples python
        examples/studies/bias_hyperparameter_estimation/bias_hyperparameter_estimation.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from step1_what_data_say import FIGURE_DIR, Step1
from step2_many_t import Step2
from step3_estimated_gradient import Step3


class BiasHyperparameterStudy:
    """All steps of the study."""

    def __init__(self):
        self.steps = [Step1(), Step2(), Step3()]

    def run(self) -> None:
        FIGURE_DIR.mkdir(exist_ok=True)
        for step in self.steps:
            step.run()
        print(f"\nFigures saved to {FIGURE_DIR}")


def main() -> None:
    BiasHyperparameterStudy().run()
    plt.show()


if __name__ == "__main__":
    main()
