# orthocal: proposed interface (steps 1 to 3 are written)

**What it does.** orthocal turns model curves into calibration scores that BoTorch can optimise. The score accounts for the
model bias, with the bias kept orthogonal to the model's gradient. orthocal also predicts the bias at new operating points.

**What it does not do.** It keeps no runs between turns, fits no emulator, has no acquisition, chooses no t and never runs
the model.

## In use

You write two orthocal lines. Everything else is ordinary BoTorch.

```python
bias = OrthogonalBias(x, y)                                         # orthocal, once

while budget_left:
    emulator = SingleTaskGP(T, curves, tiny_noise, input_transform=Normalize(p))    # BoTorch, then fit
    objective = OrthogonalObjective(bias, emulator, T, curves)      # orthocal, once per turn
    acquisition = qLogExpectedImprovement(
        emulator, best_f=objective.scores.max(), objective=objective)
    t_next, _ = optimize_acqf(acquisition, bounds, q=1, num_restarts=4, raw_samples=64)
    # run the model at t_next, add the result to T and curves
```

Shapes: `x` (n, d), `y` (n, q), `T` (runs, p), `curves` (runs, n q). If your runs are stored as (runs, n, q), then
`curves = runs.flatten(1)`.

Afterwards:

```python
objective(emulator.posterior(t).mean, t)                 # J at any t, for example inside MCMC
objective.bias_at(t).posterior(x_new, curve)             # the bias at new x, for one t
```

## The three classes

**`OrthogonalBias(x, y, hyperparameters=..., scales=...)`**: the experiment and what you believe about the bias. It does not
depend on t, so you create it once.

**`OrthogonalObjective(bias, gradient, T, curves, log_prior=None, tolerance=0.01)`**: a BoTorch objective (`MCAcquisitionObjective`). It
plugs into the `objective=` argument that BoTorch's Monte Carlo acquisitions already have.

| member | what it is |
|---|---|
| `objective(curves, t)` | J, the log posterior of t; BoTorch calls it by itself |
| `scores` | J at all your runs, with the current gradient |
| `directions` | which directions of t are imposed, and which were left out as faint |
| `bias_at(t)` | the `BiasGP` at that t |

- `gradient` is the emulator, or your own function from t (..., p) to df/dt (..., n, q, p), for example an adjoint. When
  BoTorch's GP models the curves, the search calls it at every t it visits and differentiates it, so it must be fast and
  written in torch. When the GP models the score, only a few calls are needed, at your runs.
- `log_prior` is your prior on t. Without it, all t inside the bounds count the same.
- Create a new one each turn, because the gradient has improved. It carries nothing over from the last turn.

**`BiasGP`**: the GP of the bias at one t. You get it from `bias_at(t)` or, with your own gradient, from
`bias.given(gradient)`. There is one for each t, because the orthogonality condition contains df/dt.

| call | returns |
|---|---|
| `log_marginal(curves)` | how plausible the measurements are if this curve is the model |
| `posterior(x_new, curve)` | the bias at new x, as a GPyTorch distribution; never influences J |

## Why the line is drawn here

| job | who | why |
|---|---|---|
| emulator, acquisition, search, batches, pending runs | BoTorch | it does them better |
| storing and making the runs | you | only you know the solver |
| conditioned bias GP | orthocal | the core |
| df/dt from the emulator | orthocal, inside | the obvious way to code it was about 15 times slower at realistic size |
| which directions to impose | orthocal, inside | imposing all of them can put most of the posterior in the wrong place |
| the objective J | orthocal | see below |

**Less than this is cumbersome.** With only the bias GP, every user would write the same objective by hand: shapes,
gradient, directions, prior. Each of these can go wrong without an error message.

**More than this is BO work.** The objective is the last piece that only orthocal knows. BoTorch has a slot for it, but
cannot fill it: it does not know the covariance of the bias.

## What you can change

| part | default | alternatives |
|---|---|---|
| `hyperparameters` (bias size, noise, lengthscales) | `FittedHyperparameters` | `FixedHyperparameters`; later `AveragedHyperparameters` |
| `scales`: size of each output | sd of the measurements over x | your own numbers |
| `tolerance`: directions of t with a smaller effect are dropped | 0.01 | 0: impose all; infinity: none (Kennedy & O'Hagan) |

**Faint directions.** A direction is dropped if moving along it hardly changes any output, judged by the estimated gradient
near the best runs. This needs no extra model runs. The choice is fixed while BoTorch searches, otherwise J would jump.

**Hyperparameters.** Each output has its own bias size, its own noise, and one lengthscale per input of x. `OrthogonalBias`
accepts any of these:

| class | values | use it |
|---|---|---|
| `FixedHyperparameters` | you give them | if you really know them, or for quick trials |
| `FittedHyperparameters` | one best set, fitted to the data | during the search, or if the noise is known |
| `AveragedHyperparameters` | many sets, weighted by how well they explain the data | for the posterior of t |

**How the fit works.** The bias is what the solver leaves unexplained at a good t. So `OrthogonalObjective` takes the 8 runs
closest to the measurements, and looks for the hyperparameters and the run that make the measurements most plausible. It does
this again each turn. If you know the measurement noise, pass it: `FittedHyperparameters(noise_sd=...)`.

One fitted set finds practically the same best t as averaging, and it is fast. But with few measurements and unknown noise it
can be far too sure of t (`examples/studies/bias_hyperparameter_estimation`, section 5). So the plan is to fit during the
search and to average at the end.

With `AveragedHyperparameters`, a `BiasGP` is a weighted set of GPs. The calls stay the same.

## Option: GP on the score

By default BoTorch's GP models the curves. It can model J instead. `bias` and `objective` stay the same, only the search
changes:

```python
    u = compress(objective.scores)
    gp_on_J = SingleTaskGP(T, u, tiny_noise)
    acquisition = LogExpectedImprovement(gp_on_J, best_f=u.max())
```

- **Use `objective.scores` of the current turn**, never saved ones: old values change when the gradient improves.
- **Compress J.** Far from the best t, J is lower by thousands, and the GP would miss the few units that matter near the
  top. `examples/studies/gradient_study/botorch_advisor.py` has a compression. It is not part of orthocal.
- **The emulator of the curves is still needed** for df/dt, unless you have your own gradient.

## Curves or score?

| | GP on the curves (default) | GP on the score (option) |
|---|---|---|
| what the GP must learn | the solver only | the solver and the formula from curve to J |
| what it sees of a run | every output at every x | one number |
| J at runs already made | real curve, estimated gradient | the same |
| what a poor emulator can spoil | the search and the gradient | the gradient |
| acquisition | Monte Carlo | exact formula |
| cost of one suggestion | higher: the bias GP is evaluated at every t the search visits | lower: the bias GP is evaluated once per run |
| extra emulator for df/dt | no, it is the same one | yes, unless you have your own gradient |
| BO package | must accept an objective computed from the outputs | any |

**Why the curves are the default.** The step from a curve to J is known exactly and is fast compared with a model run, so
there is no reason to make a GP learn it. What is saved is model runs, not computing time.

**Use the score instead if**

- your BO package accepts only one number per run;
- you have the exact gradient, and the curves are hard to emulate;
- a suggestion takes too long compared with a model run.

**With many parameters** both GPs are poor at first, because both must cover the same box of t. The number of inputs and
outputs matters less: x is fixed, and one run gives all outputs at all x.

**Evidence, and its limits.** Heat exchanger, 4 parameters, known hyperparameters, 12 starting runs, then EI. How far the
best run is below the best possible J, in 6 plants (3 of them with a redundant parameter):

| runs | GP on the curves | GP on the score |
|---|---|---|
| 16 | 0.0 to 0.2 | 80 to 540 |
| 24 | 0.0 to 0.1 | 27 to 130 |

An earlier test on another toy agreed: about 20 runs against more than 60. But finding the best t is not the same as
knowing the posterior of t. In that test, with a redundant parameter and 60 runs, 29% of the posterior was in the wrong
place with the curves, against 6% with the score. An acquisition that targets the posterior did better than EI.

## Checked so far

All with throwaway prototypes, and with known hyperparameters unless noted.

**It plugs in.** `objective=` worked unchanged with qLogEI, qLogNEI and qUCB, with batches of 3, with an emulator that
normalises its inputs, and with a separate GP per output. J agrees with the numpy code in `examples/studies/`.

**Fitted hyperparameters.** The search on the 6 plants of the table above, now with all 12 hyperparameters unknown, ended
within 0.1 of the best possible J too. The fitted noise was 0.7 to 1.1 times the true one, except once: 0.1 times, which is
the danger described above. A fit takes 0.4 s with 40 points, 12 inputs, 12 outputs and 12 parameters.

**Faint directions** (20 plants per row, 4 parameters, half of the runs near the best t, unknown hyperparameters).
Median share of the posterior in the wrong place:

| | impose all | drop the faint ones |
|---|---|---|
| all parameters matter, 8 or 20 runs | 10% or 1% | the same |
| redundant parameter, 8 runs | 85% | 16% |
| redundant parameter, 20 runs | 78% | 4% |

Extra model runs to check the suspects did not improve on this.

**Size** (12 inputs, 12 outputs, 12 parameters, artificial model, rough times on a laptop):

| x points | runs | fit of the emulator | one suggestion |
|---|---|---|---|
| 20 | 60 | 6 s | 7 s |
| 20 | 150 | 27 s | more than half a minute |
| 100 | 60 | 21 s | about a minute, estimated |

Most of the time goes into BoTorch's emulator and its gradient, not into the bias GP.

**Not checked yet**

- `AveragedHyperparameters` inside a search: with the present numpy code about 0.2 s per t for 64 curves, so possibly minutes per
  suggestion. The derivative of J is not checked either.
- The quality of the result with 12 parameters. Only the time was measured.
- The error of the emulator in the posterior of t. Each sampled curve is scored with the gradient of the emulator's mean.
- Finding the faint directions during a real search with unknown hyperparameters.

## Layout

```
src/orthocal/
    bias/
        orthogonal_bias.py    OrthogonalBias, BiasGP
        kernel.py             internal: similarity of the bias at two points
        hyperparameters.py    FixedHyperparameters, FittedHyperparameters, AveragedHyperparameters
    gradients/
        directions.py         internal: faint directions
    adapters/
        botorch/
            objective.py      OrthogonalObjective
            gradient.py       internal: df/dt from a BoTorch emulator
tests/                        same folders, one test file per module, run with pytest
```

- `bias/` and `gradients/` know no BO package. Everything that imports BoTorch is in `adapters/botorch/`.
- Adapters import from `bias/` and `gradients/`, never the other way round.
- Another BO package is another folder in `adapters/`, with its own `objective.py`.

```python
from orthocal import OrthogonalBias
from orthocal.adapters.botorch import OrthogonalObjective
```

It requires torch, GPyTorch and BoTorch. Adapters for other packages can come later: `scores` already gives what a package
needs if it accepts one number per run.

## Order of work

Each step is checked with pytest against the numpy code in `examples/studies/`.

1. Done: `OrthogonalBias` and `BiasGP` with `FixedHyperparameters`.
2. Done: `OrthogonalObjective` with the gradient and the directions. Example: `examples/quickstart/`.
3. Done: `FittedHyperparameters`. Example: `examples/unknown_bias/`.
4. `AveragedHyperparameters`: its cost and its derivative, and the plan "fit during the search, average at the end".
5. The two routes compared on a toy with 12 parameters.

## Not in the first version

Correlated biases between outputs; missing measurements (every output is needed at every x); different x per output;
extra model runs to check a direction.
