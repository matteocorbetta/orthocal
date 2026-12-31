# Usage

## 1. orthocal in a BoTorch loop

`orthocal` adds two objects to an ordinary BoTorch loop:

| Object | What it holds | When to create it |
|---|---|---|
| `OrthogonalBias` | the measurements, and the GP of the bias | once |
| `OrthogonalObjective` | the objective function $J(\boldsymbol{t})$, with the bias orthogonal to the model gradient | after each run of the model |

The rest is BoTorch: the emulator of the model, the acquisition function and the choice of the next $\boldsymbol{t}$.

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

bias = OrthogonalBias(x, y)                                                 # orthocal, once

for _ in range(new_runs):
    # BoTorch: the emulator of the model, fitted to the runs made so far
    tiny_noise = 1e-5 * curves.var(dim=0).expand_as(curves)
    emulator = SingleTaskGP(T, curves, tiny_noise, input_transform=Normalize(T.shape[1]))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(emulator.likelihood, emulator))

    # orthocal: the objective function J
    objective = OrthogonalObjective(bias, emulator, T, curves)

    # BoTorch: the next t
    acquisition = qLogExpectedImprovement(
        emulator, best_f=objective.scores.max(), objective=objective)
    t, _ = optimize_acqf(acquisition, bounds, q=1, num_restarts=4, raw_samples=64)

    # your model: one more run
    T = torch.cat([T, t])
    curves = torch.cat([curves, run_model(t[0]).reshape(1, -1)])
```

After the loop, fit the emulator and create the `OrthogonalObjective` once more, so that they include the last run.

`OrthogonalObjective` is a BoTorch `MCAcquisitionObjective`. It works with the Monte Carlo acquisition functions, which are the ones
that accept the argument `objective`.

## 2. Problem Setup

The sizes are $n$ measured points, $d$ inputs, $q$ outputs, $p$ parameters and $N$ runs of the model.

| Variable | Shape | Meaning |
|---|---|---|
| `x` | $(n, d)$ | the points where you measured, one row per point |
| `y` | $(n, q)$ | the measurements, one column per output |
| `T` | $(N, p)$ | the parameters of the runs made so far, one row per run |
| `curves` | $(N, n q)$ | the model outputs of these runs at all the points `x`, one row per run |
| `bounds` | $(2, p)$ | the lowest and the highest value of each parameter |
| `run_model(t)` | returns $(n, q)$ | your model: all the outputs at all the points `x` |

**Before the loop**, run the model at a few values of $\boldsymbol{t}$ spread over the bounds, to fill `T` and `curves`:

```python
u = torch.quasirandom.SobolEngine(p, scramble=True).draw(first_runs)
T = bounds[0] + u * (bounds[1] - bounds[0])
curves = torch.stack([run_model(t) for t in T]).flatten(1)
```

**The order inside a row of `curves`** is all the outputs at the first point, then all the outputs at the second point, and so on. This is
what `flatten` gives if your model returns the shape $(n, q)$.

**Three requirements**

- Every output is measured at every point. If one output is missing at a point, remove that point from `x`, `y` and `curves`.
- The model is run at the measured points `x`, always the same ones and in the same order.
- Every parameter takes at least two different values in `T`.

**The model gradient** comes from the emulator, so you do not have to provide it. If your model gives its own gradient, pass a function
in place of the emulator:

```python
objective = OrthogonalObjective(bias, my_gradient, T, curves)
```

`my_gradient(t)` takes parameters with shape $(\dots, p)$ and returns $\partial \boldsymbol{f} / \partial \boldsymbol{t}$ with shape
$(\dots, n, q, p)$. BoTorch calls it many times and differentiates it, so it must be fast and written in torch. The acquisition function
still needs the emulator.

## 3. Hyperparameters of the bias

The GP of the bias and the noise have these hyperparameters, called $\boldsymbol{\psi}$ below. Each output $j$ has its own:

| Symbol | Argument | Shape | Meaning |
|---|---|---|---|
| $b_j$ | `bias_sd` | $(q)$ | typical size of the bias, in the units of the output |
| $\ell_{ji}$ | `lengthscales` | $(q, d)$ | how far the input $x_i$ must move before the bias changes, in the units of $x_i$ |
| $\sigma_j$ | `noise_sd` | $(q)$ | standard deviation of the measurement noise, in the units of the output |

Three classes say where their values come from. Pass one of them to `OrthogonalBias`:

```python
from orthocal import AveragedHyperparameters, FittedHyperparameters, FixedHyperparameters

bias = OrthogonalBias(x, y)                                                 # fitted (default)
bias = OrthogonalBias(x, y, FittedHyperparameters(noise_sd=noise_sd))       # fitted, known noise
bias = OrthogonalBias(x, y, FixedHyperparameters(bias_sd, lengthscales, noise_sd))
bias = OrthogonalBias(x, y, AveragedHyperparameters())                      # or with noise_sd=...
```

| Class | Values | When to use it |
|---|---|---|
| `FittedHyperparameters` | the most plausible ones | during the search |
| `AveragedHyperparameters` | many, weighted by how plausible they are | after the last run, for the uncertainty of $\boldsymbol{t}$ and of the bias |
| `FixedHyperparameters` | yours, taken as certain | if you know them |

**If you know the measurement noise, give it.** With few measurements, the fit can take the noise for bias. The best $\boldsymbol{t}$ is
usually still good, but its uncertainty is then much too small.

### Fitted

In each `OrthogonalObjective`, the fit looks at the runs $\boldsymbol{t}_1, \dots, \boldsymbol{t}_m$ closest to the measurements (at most
8), and maximises the marginal likelihood over the hyperparameters and these runs:

$$
\hat{\boldsymbol{\psi}} = \arg\max_{\boldsymbol{\psi}}\, \max_{l = 1, \dots, m}\,
\log p(\boldsymbol{y} \mid \boldsymbol{t}_l, \boldsymbol{a} = \boldsymbol{0}, \boldsymbol{\psi})
$$

### Averaged

Instead of one set of values, the likelihood is averaged over all of them:

$$
p(\boldsymbol{y} \mid \boldsymbol{t}, \boldsymbol{a} = \boldsymbol{0}) =
\int p(\boldsymbol{y} \mid \boldsymbol{t}, \boldsymbol{a} = \boldsymbol{0}, \boldsymbol{\psi})\, p(\boldsymbol{\psi})\, d\boldsymbol{\psi}
$$

The prior $p(\boldsymbol{\psi})$ is uniform on a log scale, within the limits below. The integral is computed with about 256 weighted draws
(argument `draws`). It is slower, so use it once, after the last run:

```python
bias = OrthogonalBias(x, y, AveragedHyperparameters())
objective = OrthogonalObjective(bias, emulator, T, curves)
```

This table shows why it matters. It says how often the 90% range of a parameter contains its true value, in 200 simulated data sets per
row (1 output, 2 parameters, exact model outputs and gradient). It should be 90%.

| Measurements | Noise | Fitted | Averaged |
|---|---|---|---|
| 9 | unknown | 14% | 93% |
| 17, bias that changes quickly with $x$ | unknown | 37% | 94% |
| 9 | known | 91% | 91% |
| 17, bias that changes quickly with $x$ | known | 90% | 90% |

### Limits and checks

Fitted and averaged values stay within these limits, where $s_j$ is the scale of the output:

| Hyperparameter | Lowest | Highest |
|---|---|---|
| $b_j$ | $0.03\, s_j$ | $3\, s_j$ |
| $\ell_{ji}$ | $0.05 \times$ range of $x_i$ | $3 \times$ range of $x_i$ |
| $\sigma_j$ | $0.01\, s_j$ | $s_j$ |

`print(objective.bias.hyperparameters)` shows the values in use. With averaging, each one comes with its 90% range. **Check the values
that are at a limit:**

- **The noise at its lowest value:** the fit has probably taken the noise for bias. Give the noise, or use the average.
- **A lengthscale at its highest value:** the bias hardly depends on that input. This is not a problem.

## 4. Reading the results

`emulator` and `objective` must include the last run (section 1).

### The best $\boldsymbol{t}$

`objective.scores` holds the objective function $J$ at each run, in the order of the rows of `T`:

```python
best = objective.scores.argmax()
t_best = T[best]
```

### The uncertainty of $\boldsymbol{t}$

$J$ is the log posterior of $\boldsymbol{t}$ up to a constant, so

$$
p(\boldsymbol{t} \mid \boldsymbol{y}, \boldsymbol{a} = \boldsymbol{0}) \propto e^{J(\boldsymbol{t})}
$$

To compute $J$ at any $\boldsymbol{t}$ without running the model, use the emulator. With many candidates `t`, shape (candidates, $p$), spread
evenly over the region around `t_best`:

```python
with torch.no_grad():
    J = objective(emulator.posterior(t).mean, t)

weights = J.softmax(dim=0)                                      # posterior probability of each t
t_mean = weights @ t
t_sd = (weights @ (t - t_mean) ** 2).sqrt()
```

The region must be wide enough to contain all the $\boldsymbol{t}$ with a high $J$. With many parameters, use the same call to `objective`
inside a Markov chain Monte Carlo (MCMC) sampler. For the final result, use averaged hyperparameters or a known noise (section 3).

### The corrected prediction

The bias at new points `x_new`, shape $(m, d)$, is added to the model at the same points:

```python
with torch.no_grad():
    bias_new = objective.bias_at(t_best).posterior(x_new, curves[best])

prediction = model_new + bias_new.mean                          # shape (m, q)
sd = bias_new.stddev                                            # shape (m, q)
```

`model_new`, shape $(m, q)$, holds the outputs of your model at `x_new` and `t_best`. The standard deviation `sd` is the uncertainty of the
bias at this $\boldsymbol{t}$. It includes neither the noise of a new measurement nor the uncertainty of $\boldsymbol{t}$.

### The directions of $\boldsymbol{t}$

`print(objective.directions)` shows where orthogonality is imposed. For example, if only $t_1 + t_2$ matters:

```
dropped  effect  1.2e-07   -1.00 t1  +1.00 t2
imposed  effect        1   +1.00 t3
imposed  effect        2   +1.00 t1  +1.00 t2
```

Each line is one direction: how much it changes the outputs, and how much each parameter moves along it. Along a `dropped` direction the
measurements cannot determine $\boldsymbol{t}$. See [Orthogonality, section 6](orthogonality.md#6-parameters-that-cannot-be-told-apart).

## 5. Limits

**What the results mean**

- **The best $\boldsymbol{t}$ is not the "true" $\boldsymbol{t}$ of the real system.** It is the one that brings the model closest to it. If a part of
  the missing physics looks like a change of $\boldsymbol{t}$, orthogonality gives this part to the model.
- **The bias corrects the prediction only near the measured points.** Far from them it goes back to zero, and the prediction is the model
  alone.
- **The error of the emulator is not in the uncertainty of $\boldsymbol{t}$.** Do not trust $J$ far from the runs already made.

**What is not supported**

- Points where only some of the outputs were measured. For example, if you have the temperature at a point but not the pressure drop,
  `orthocal` cannot use the temperature alone: you have to remove the whole point.
- Biases of different outputs that are correlated by themselves. The only correlation comes from orthogonality.
- Optimisation packages other than BoTorch. If yours accepts one number per run, you can give it `objective.scores`, but read them all
  again after each run.

**Large problems**

- With very many hyperparameters, averaging is not precise. With 12 inputs and 12 outputs there are 168 of them, and two values of the
  argument `seed` gave different $J$. Compare two seeds, and give the noise if you know it.
- The quality of the search has been tested with up to 8 parameters.
