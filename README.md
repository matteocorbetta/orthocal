# orthocal

[![tests](https://github.com/matteocorbetta/orthocal/actions/workflows/tests.yml/badge.svg)](https://github.com/matteocorbetta/orthocal/actions/workflows/tests.yml)

**Fit a model that is not perfect: find its parameters and correct its errors, without mixing up the two.**

You have measurements $y$, and a model $f(x, t)$ with unknown parameters $t$. The model misses some physics, so even with the best
parameters it does not match the measurements. orthocal adds a correction, the **bias** $\zeta(x)$:

$$
y(x) = f(x, t) + \zeta(x) + \text{noise}
$$

A flexible bias can repair almost any $t$, so the measurements alone can no longer tell which $t$ is right. orthocal solves this by keeping
the bias **orthogonal** to the gradient of the model: the bias may not contain anything that a small change of $t$ could have explained.

This is what it changes in the [quickstart](examples/quickstart/README.md), a heat exchanger with two outputs and three parameters:

| Fit | Error of the predicted temperature | Range of the first parameter (95%) |
|---|---|---|
| No bias | 2.41 K | 0.07 ± 0.04 |
| Bias without orthogonality | 0.27 K | −0.43 to 0.73 |
| **Bias with orthogonality** (orthocal) | **0.27 K** | **0.08 ± 0.04** |

## What it does

- **Works with [BoTorch](https://botorch.org).** If your model is slow, BoTorch chooses which parameters to try next, and orthocal tells it how good
  each one is.
- **Handles several inputs, outputs and parameters**, with outputs in different units.
- **Learns the size of the bias and of the noise** from the measurements, if you do not know them.
- **Gives the uncertainty** of the parameters and of the corrected prediction.
- **Finds parameters that cannot be told apart**, and does not pretend to know them.

It does not run your model, and it does not replace BoTorch.

## Install

orthocal needs Python 3.14 or newer. It is not on PyPI yet, so install it from GitHub:

```
pip install git+https://github.com/matteocorbetta/orthocal.git
```

## Example

Hot water cools down in a tank. The model is $f(x, t) = 20 + t_1 e^{-t_2 x}$, with $x$ the time in hours. The real tank also feels the
temperature of the room going up and down, which the model does not know.

```python
import torch
from botorch.acquisition import qLogExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood

from orthocal import OrthogonalBias
from orthocal.adapters.botorch import OrthogonalObjective

torch.set_default_dtype(torch.double)
torch.manual_seed(0)


def model(x, t):                                            # your model
    return 20 + t[0] * torch.exp(-t[1] * x)


def real_tank(x):                                           # the reality, which we invent here
    return model(x, [60, 0.6]) + 2 * torch.sin(2.5 * x)


# Your measurements: 33 times, 1 output, with noise.
x = torch.linspace(0, 4, 33)
y = real_tank(x) + 0.8 * torch.randn(33)

# A few first runs of the model, at parameters spread over their bounds.
bounds = torch.tensor([[40.0, 0.3], [80.0, 1.1]])           # lowest t, highest t
T = bounds[0] + torch.rand(6, 2) * (bounds[1] - bounds[0])
curves = torch.stack([model(x, t) for t in T])


def fit():
    """After each run: BoTorch's emulator of the model, and orthocal's objective."""
    tiny_noise = 1e-5 * curves.var(dim=0).expand_as(curves)
    emulator = SingleTaskGP(T, curves, tiny_noise, input_transform=Normalize(2))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(emulator.likelihood, emulator))
    return emulator, OrthogonalObjective(bias, emulator, T, curves)


bias = OrthogonalBias(x, y)
emulator, objective = fit()
for _ in range(8):
    acquisition = qLogExpectedImprovement(
        emulator, best_f=objective.scores.max(), objective=objective)
    t, _ = optimize_acqf(acquisition, bounds, q=1, num_restarts=4, raw_samples=64)
    T, curves = torch.cat([T, t]), torch.cat([curves, model(x, t[0])[None]])
    emulator, objective = fit()

best = objective.scores.argmax()
print("best t:", T[best])
print("bias and noise:", objective.bias.hyperparameters)

# The corrected prediction at new times, and its typical error.
x_new = torch.linspace(0, 4, 200)
with torch.no_grad():
    correction = objective.bias_at(T[best]).posterior(x_new, curves[best]).mean[:, 0]
for name, prediction in (("model alone", model(x_new, T[best])),
                         ("model + bias", model(x_new, T[best]) + correction)):
    print(f"error, {name}: {(prediction - real_tank(x_new)).square().mean().sqrt():.2f} °C")
```

orthocal is only in the two objects `OrthogonalBias`, created once, and `OrthogonalObjective`, created after each run. The rest is ordinary BoTorch.

## Learn more

| | |
|---|---|
| [quickstart](examples/quickstart/README.md) | **Start here.** The idea, step by step, with figures |
| [unknown_bias](examples/unknown_bias/README.md) | When you know nothing about the bias |
| [uncertainty_on_params](examples/uncertainty_on_params/README.md) | How sure are we of the parameters, and of the prediction? |
| [orthogonality_conditioning](examples/orthogonality_conditioning/README.md) | The math behind it, on a problem so small that you can follow every number |
| [Usage](docs/usage.md) | How to use it with your own model, and its limits |
| [Orthogonality](docs/orthogonality.md) | The math |

## Status

orthocal is young, and its interface can still change. It has been tested on artificial problems, with up to 8 parameters in the
search. Read the [limits](docs/usage.md#5-limits) before you rely on it.

## Development

With [uv](https://docs.astral.sh/uv/):

```
git clone https://github.com/matteocorbetta/orthocal.git
cd orthocal
uv sync --group examples
uv run pytest
```

## Reference

The orthogonality condition comes from M. Plumlee (2017), *Bayesian calibration of inexact computer models*, Journal of the American Statistical
Association, 112(519), 1274–1285.

## License

[MIT](LICENSE)
