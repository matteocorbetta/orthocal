"""
Orthogonality condition in Bayesian calibration -- Plumlee (2017), Section 3.2
==============================================================================

Runs every step of the example, in order. Each step is also a script of its
own, and all of them share the math objects in section32_core.py:

    step1_losses.py             losses, best parameters, orthogonality
    step2_orthogonal_prior.py   the prior on the bias: K&O'H vs eq. (6)
    step3_figure2.py            Figure 2: (Y1, Y2) given theta
    step4_fit_sigma2.py         fitting sigma^2 by maximum likelihood
    step5_posterior_theta.py    posterior of t, with three ways to handle sigma^2
                                (run it alone with --sigma2 loguniform|invgamma|profile)

Companion notes (same folder):
    orthogonality_condition.md   -- plain-language version of step 1
    orthogonal_gp_regression.md  -- the math in GP-regression language

Run with:   uv run --group examples python examples/studies/unified_formulation/orthogonality_condition.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from section32_core import (
    FIGURE_DIR,
    InverseGammaSigma2,
    LogUniformSigma2,
    ProfileSigma2,
    Section32Example,
)
from step1_losses import Step1
from step2_orthogonal_prior import Step2
from step3_figure2 import Step3
from step4_fit_sigma2 import Step4
from step5_posterior_theta import Step5


class FullExample:
    """All steps of the Section 3.2 example, run on one shared set of objects."""

    def __init__(self):
        self.example = Section32Example()
        self.steps = [
            Step1(self.example),
            Step2(self.example),
            Step3(self.example),
            Step4(self.example),
            # step 5 compares all three ways of handling sigma^2
            Step5(self.example, [LogUniformSigma2(), InverseGammaSigma2(), ProfileSigma2()]),
        ]

    def run(self) -> None:
        FIGURE_DIR.mkdir(exist_ok=True)
        for step in self.steps:
            step.run()
        print(f"\nFigures saved to {FIGURE_DIR}")


def main() -> None:
    FullExample().run()
    plt.show()


if __name__ == "__main__":
    main()
