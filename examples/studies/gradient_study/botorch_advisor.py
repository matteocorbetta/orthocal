"""
BoTorch as the BO package of the calibration loop
=================================================

The only file of the study that knows about BoTorch.

Search in t, model in s
-----------------------
Step 8 warned that in better coordinates s the allowed region is no longer a box.
BoTorch offers a way around it: a GP can have an INPUT TRANSFORM. The acquisition is
maximised over t, in the original box, and the GP turns every t into s before it
looks at it. The emulator gets the good coordinates, the search keeps its box, and
no point has to be rejected. Along a redundant direction the acquisition is simply
flat, and any point will do.

A gentler scale for J
---------------------
J is a log posterior: far from the optimum it is lower by hundreds or thousands. A
GP that must follow those numbers cannot see the few units that matter near the top.
So the GP is given

    u = -log( 1 + (J_max - J) / scale ),    scale = median of (J_max - J), at least 10,

which has the same order and the same maximiser, is nearly linear in J well within
`scale` of the top, and compresses the rest. As the search closes in on the optimum,
the median gap shrinks, and the scale follows it.

J has no noise
--------------
J is computed, not measured: the same t gives the same J. By default BoTorch
estimates a noise level, and here it takes the narrow peak of J for noise: the best
run is explained away and the search stops improving. So the noise is fixed at a
negligible value.
"""

from __future__ import annotations

import warnings

import numpy as np
import torch
from botorch.acquisition import LogExpectedImprovement
from botorch.exceptions.warnings import BotorchWarning
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.input import InputTransform
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood
from torch import Tensor

from calibration_loop import Advisor
from parameter_transform import ParameterTransform


class SearchCoordinates(InputTransform):
    """A ParameterTransform as a BoTorch input transform: t -> s, scaled to [0, 1]."""

    def __init__(self, transform: ParameterTransform):
        super().__init__()
        self.transform_on_train = True
        self.transform_on_eval = True
        self.transform_on_fantasize = True
        box = transform.box
        self.register_buffer("centre", torch.as_tensor(transform.centre))
        self.register_buffer("matrix", torch.as_tensor((transform.S / box.width[:, None]).T))

    def transform(self, X: Tensor) -> Tensor:
        return (X - self.centre) @ self.matrix + 0.5


class BoTorchAdvisor(Advisor):
    """SingleTaskGP + log expected improvement, BoTorch's standard choices."""

    NOISE_VARIANCE = 1e-5       # after BoTorch has standardised u

    def __init__(self, seed: int = 0, restarts: int = 4, raw_samples: int = 128,
                 min_scale: float = 10.0):
        self.seed, self.min_scale = seed, min_scale
        self.restarts, self.raw_samples = restarts, raw_samples

    def _compress(self, J: np.ndarray) -> np.ndarray:
        gap = J.max() - J
        return -np.log1p(gap / max(self.min_scale, float(np.median(gap))))

    def fit(self, T: np.ndarray, J: np.ndarray, transform: ParameterTransform) -> SingleTaskGP:
        """The GP for J, in the coordinates of the transform."""
        u = torch.as_tensor(self._compress(J))[:, None]
        gp = SingleTaskGP(torch.as_tensor(T), u,
                          train_Yvar=torch.full_like(u, self.NOISE_VARIANCE * float(u.var())),
                          input_transform=SearchCoordinates(transform))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
        return gp

    def suggest(self, T, J, transform):
        torch.manual_seed(self.seed + len(T))
        box = transform.model_box
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BotorchWarning)
            # BoTorch tries again by itself, and says so
            warnings.filterwarnings("ignore", "Optimization failed", RuntimeWarning)
            gp = self.fit(T, J, transform)
            t, _ = optimize_acqf(
                LogExpectedImprovement(gp, best_f=float(self._compress(J).max())),
                bounds=torch.as_tensor(np.array([box.low, box.high])), q=1,
                num_restarts=self.restarts, raw_samples=self.raw_samples)
        return np.clip(t[0].numpy(), box.low, box.high)
