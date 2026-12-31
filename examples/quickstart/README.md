# Quickstart: fit a model that is not perfect

You have measurements, and a model with unknown parameters. You want the parameters that bring the model closest to the
measurements. But the model misses some physics, so it never fits perfectly.

This example shows how to find good parameters **and** correct the model, with orthocal and BoTorch.

```
uv run --group examples python examples/quickstart/quickstart.py
```

It takes a few seconds. It shows the six figures of this page and saves them in `figures/`. If you do not see the figures
below, run the script once.

## 1. The problem

![The measurements, the model before the fit, and the gaps left by the best fit](figures/1_problem.png)

**The measurements** (column a). We measured a heat exchanger at 16 mass flow rates $\dot{m}$, from 0.5 to 2 kg/s. Each time we
measured two outputs, the temperature $T$ in K and the pressure drop $\Delta P$ in bar.
Every measurement has a random error, or noise, $\boldsymbol{\epsilon}$. It is Gaussian, with zero mean and variance $\sigma^2_T = 0.25\,\,\text{K}^2$ and $\sigma^2_{\Delta P} = 9 \cdot 10^{-4}\, \text{bar}^2$. The grey band in column c is $\pm 2$ standard deviations: ± 1 K and ± 0.06 bar. If the gaps were only noise, about 95% of them would be inside the band.

**The model** (column b). It computes the same two outputs from the flow rate $\dot{m}$ and three parameters $\boldsymbol{t}$:

$$
T = 300 + 60\,\left(1 - e^{-h}\right), \qquad h = 1.2\; e^{\,0.5 t_1 - 0.3 t_2}\; \dot{m}^{\,-0.6}
$$

$$
\Delta P = e^{\,0.3 t_2}\; \dot{m}^{\,1.6 + 0.4 t_3}
$$

**Scaled flow rate $x$.** The code and figures use $x$, the same flow rate $\dot{m}$ rescaled to go from 0 to 1:

$$
\dot{m}\,[\text{kg/s}] = 0.5 + 1.5\,x
$$

So $x$ has no units: $x = 0$ is the lowest flow rate, 0.5 kg/s, and $x = 1$ is the highest, 2 kg/s.

The three _unknown_ parameters $\boldsymbol{t} = [t_1, t_2, t_3]$ have no units either: each one is scaled to go from −1 to 1. With a first guess, $\boldsymbol{t} = (0, 0, 0)$, there are gaps between the model and the measurements.

**What is left after the fit** (column c). Even at the best $\boldsymbol{t}$ there are gaps. Many are larger than the measurement noise (the
grey band), and they follow a regular pattern. So they are not only noise: the model misses something. This missing part is
the **bias** $\boldsymbol{\zeta}(x)$:

$$
\boldsymbol{y}(x) = \boldsymbol{f}(x, \boldsymbol{t}) + \boldsymbol{\zeta}(x) + \boldsymbol{\epsilon}
$$

Each term has two components, one for $T$ and one for $\Delta P$; $\boldsymbol{y}$ is the measurement, $\boldsymbol{f}$ is the model, $\boldsymbol{\zeta}$ is the bias learned from the data, and $\boldsymbol{\epsilon}$ is the noise term.

## 2. What the parameters do

![The model at low, middle and high values of each parameter](figures/2_parameters.png)

| Parameter | Meaning | Changes |
|---|---|---|
| $t_1$ | heat transfer | the temperature |
| $t_2$ | dirt in the pipes | both outputs |
| $t_3$ | how the pressure drop grows with the flow | the pressure drop |

No value of $\boldsymbol{t}$ can make the bump in the temperature.

## 3. Three ways to fit

![The predictions with no bias, and with a bias without and with orthogonality](figures/3_fit.png)

Green is the model. The green band shows the model at all the plausible values of $\boldsymbol{t}$. Blue is the prediction, model + bias.

| | Temperature error | Pressure drop error | Is $\boldsymbol{t}$ well determined? |
|---|---|---|---|
| **a. No bias** | 2.41 K | 0.102 bar | yes |
| **b. Bias without orthogonality** | 0.27 K | 0.028 bar | **no** |
| **c. Bias with orthogonality** (orthocal) | 0.27 K | 0.030 bar | yes |

- **No bias** is the usual least-squares fit. The prediction is poor, because the model cannot follow the measurements.
- **A bias without orthogonality** is flexible, so it can repair almost any $\boldsymbol{t}$. The prediction is good, but many different $\boldsymbol{t}$ give it. This is why the green band is wide.
- **A bias with orthogonality** gives an equally good prediction, and $\boldsymbol{t}$ is well determined again.

## 4. What orthogonality means

In words: **the bias may not contain anything that a small change of $\boldsymbol{t}$ could have explained.** What the model can explain is left to the model. For each parameter $t_k$:

$$
\sum_{x}\; \sum_{j}\; \frac{\zeta_j(x)}{s_j}\; \frac{1}{s_j} \; \frac{\partial\, f_j(x, \boldsymbol{t})}{\partial t_k} = 0
$$

The derivative says how the output at $x$ changes when $t_k$ changes a little. If the sum is not zero, a small change of $t_k$
would remove a part of the bias, so $\boldsymbol{t}$ was not the best one.
The index $j$ runs over the two outputs. Each output is divided by its scale $s_j$, the standard deviation of its measurements over $x$, so that kelvin and bar can be added.

![Why orthogonality is needed, and what it does](figures/4_idea.png)

- **a.** Two values of $\boldsymbol{t}$, each with its own bias (the vertical lines), explain the same measurements.
- **b.** The products of the sum above, point by point, for $t_1$. Only the temperature appears, because $t_1$ does not change the pressure drop. The products are not divided by $s_j^2$, so they are in K². At the best $\boldsymbol{t}$ (green) the positive and negative parts cancel. At the larger $t_1$ (orange) they do not.
- **c.** We change $t_1$ and keep $t_2$ and $t_3$ at their best values. Without orthogonality, a wide range of $t_1$ is plausible (grey). With orthogonality, only a narrow range is (blue).

## 5. The best $\boldsymbol{t}$

![The best t and its 95% range for the three fits](figures/5_best_t.png)

| 95% range | $t_1$ | $t_2$ | $t_3$ |
|---|---|---|---|
| No bias | 0.07 ± 0.04 | 0.29 ± 0.06 | 0.30 ± 0.08 |
| Bias without orthogonality | −0.43 to 0.73 | −0.24 to 0.95 | −0.61 to 0.70 |
| Bias with orthogonality | 0.08 ± 0.04 | 0.30 ± 0.06 | 0.29 ± 0.09 |

With orthogonality, adding a bias hardly changes $\boldsymbol{t}$. What improves is the prediction.

**The best $\boldsymbol{t}$ is not the $\boldsymbol{t}$ inside the plant** (the white diamonds). We invented the plant for this example, with
$\boldsymbol{t} = (-0.1, 0.3, 0.2)$ plus some missing physics. A part of the missing physics looks just like a change of $\boldsymbol{t}$. The
measurements cannot tell the two apart, and orthogonality gives this part to the model. So the best $\boldsymbol{t}$ is the one that
brings the model closest to reality.

## 6. How the search works

A real model can take hours to run, so we want to run it at few values of $\boldsymbol{t}$. Here we use 22 runs: 10 spread over all the values, and 12 chosen one by one. After each run:

1. **BoTorch fits an emulator:** a fast Gaussian process that predicts the model's outputs at values of $\boldsymbol{t}$ not tried yet.
2. **orthocal computes the objective function $J(\boldsymbol{t})$:** how plausible the measurements are at $\boldsymbol{t}$, if the bias is orthogonal. Higher is better.
3. **BoTorch chooses the next $\boldsymbol{t}$**, where it expects $J$ to improve most.

![The objective function J at every run](figures/6_search.png)

The first runs, in grey, have a low $J$. The runs chosen by BoTorch, in blue, get close to the highest $J$ at once.

In the code, orthocal is only two lines. The rest is ordinary BoTorch:

```python
bias = OrthogonalBias(x, y, FixedHyperparameters(...))              # once
objective = OrthogonalObjective(bias, emulator, T, curves)          # after each run
```

`T` holds the values of $\boldsymbol{t}$ tried so far, and `curves` the outputs of the model there, one row per run. _Do not confuse_ `T` in the code with $T$ (temperature) in the equations.

## Limits of this example

- **We told orthocal what to expect of the bias:** its typical size, how fast it changes with $x$, and the measurement noise. Usually you do not know these numbers. The next example, [unknown_bias](../unknown_bias/README.md), fits them.
- **The band of the pressure drop is too narrow.** The real plant is within ± 2 sd at only about half of the flow rates. For the temperature it is always within the band.

## Use it with your own model

In [quickstart.py](quickstart.py):

1. Replace `HeatExchanger` with your model: `run(x, t)` returns one row per point $x$ and one column per output, and `bounds` holds the lowest and highest $\boldsymbol{t}$. If you do not have three parameters, change the 3 in `SobolEngine(3, ...)` and `Normalize(3)`.
2. Replace `Plant` with your measurements: `x` has one row per point, `y` one row per point and one column per output.
3. Replace the numbers in `FixedHyperparameters` with yours. If you do not know them, write `OrthogonalBias(x, y)` and
   orthocal fits them.
4. Remove `best_without_bias` and the figures. They run the model thousands of times, and they need to know the real plant.
