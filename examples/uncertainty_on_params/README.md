# How sure are we of the parameters?

Read the [quickstart](../quickstart/README.md) first. It explains the bias and orthogonality.

The other examples end with the best $\boldsymbol{t}$. This one goes to the end: how uncertain is $\boldsymbol{t}$, and how uncertain is
the prediction because of it? The model is simple on purpose.

```
uv run --group examples python examples/uncertainty_on_params/uncertainty_on_params.py
```

It takes about 15 seconds. It shows the five figures of this page and saves them in `figures/`. If you do not see the figures
below, run the script once.

## 1. The problem

Hot water cools down in a tank. We measured its temperature 9 times in 4 hours. The model of the temperature, in °C, is

$$
f(x, \boldsymbol{t}) = 20 + t_1\, e^{-t_2\, x}
$$

| Symbol | Meaning | Known? |
|---|---|---|
| $x$ | time, in hours | yes |
| 20 | temperature of the room, in °C | yes |
| $t_1$ | how much hotter than the room the water is at the start, in °C | no |
| $t_2$ | how fast the water cools down, in 1/hour | no |

![The measurements, the best model with no bias, and the gaps it leaves](figures/1_problem.png)

- **a.** The usual fit, least squares with no bias. The model follows the measurements, but not perfectly.
- **b.** The gaps, up to 2.7 °C. The model takes the temperature of the room as constant, but in reality it goes up and down. This is the **bias** $\zeta(x)$. The measurements also have **noise** $\epsilon$:

$$
y(x) = f(x, \boldsymbol{t}) + \zeta(x) + \epsilon
$$

## 2. What the parameters do

![The model at low, middle and high values of each parameter](figures/2_parameters.png)

$t_1$ moves the start of the curve, and $t_2$ changes how quickly it falls.

## 3. The difficulty: is a gap bias or noise?

With another noise, the same experiment would give another best $\boldsymbol{t}$. So the uncertainty of $\boldsymbol{t}$ depends on how large the noise is,
and we do not know it. It is one of the **hyperparameters**, with the size of the bias and its lengthscale (how fast the bias changes
with $x$).

![Two explanations of the same gaps, and what they say about t1 and t2](figures/3_average.png)

The top row shows the same 9 gaps, explained by two sets of hyperparameters:

- **a. Small noise** (0.2 °C). The bias bends to pass through every point.
- **b. Large noise** (1.2 °C). The bias is smoother, and the rest of each gap is noise.

Nine points are too few to say which one is right. The bottom row shows why this matters: with the small noise, $t_1$ and $t_2$ look very well
known (orange). With the large noise they do not (dashed).

**What goes wrong with fitted hyperparameters.** The fit must choose one set, and with 9 points it chooses the small noise. We repeated the
experiment 200 times, each time with new noise. In 197 of them, the fitted noise was the lowest value that orthocal allows, here
0.19 °C. The true noise is 0.8 °C.

**What averaging does.** `AveragedHyperparameters` does not choose. It takes about 256 sets, computes the answer of each one, and averages the answers.
The sets that explain the measurements better count more. The result (blue) has a peak, from the sets with a small noise, and wide tails, from the
sets with a large noise.

## 4. The uncertainty of $\boldsymbol{t}$

![The 90% regions of t with fitted and with averaged hyperparameters](figures/4_uncertainty.png)

| 90% range | $t_1$ [°C] | $t_2$ [1/hour] |
|---|---|---|
| Fitted hyperparameters | 61.2 to 61.6 | 0.620 to 0.629 |
| Averaged hyperparameters | 59.4 to 63.7 | 0.591 to 0.669 |

The white diamond is the best $\boldsymbol{t}$ we would find with perfect measurements, without noise. The fitted region misses it. The averaged one
holds it.

**How it is computed.** The objective function $J(\boldsymbol{t})$ of orthocal is the logarithm of the probability of $\boldsymbol{t}$ given the
measurements, up to a constant. So we compute $J$ on a grid of $\boldsymbol{t}$, and

$$
p(\boldsymbol{t} \mid \boldsymbol{y}) = \frac{e^{J(\boldsymbol{t})}}{\sum e^{J}}
$$

The model is not run on the grid: the emulator predicts its curves. In the code, after the last run of the search:

```python
bias = OrthogonalBias(x, y, AveragedHyperparameters())
objective = OrthogonalObjective(bias, emulator, T, curves)

J = objective(emulator.posterior(t).mean, t)            # t: all the points of the grid
probability = J.softmax(dim=0)
```

## 5. The prediction

![The prediction, at the best t only and with the uncertainty of t](figures/5_prediction.png)

The prediction is **model + bias**. The band is ± 2 standard deviations.

- **a.** The prediction, with all the uncertainty.
- **b.** Enlarged, and at the best $\boldsymbol{t}$ only. The band is the uncertainty of the bias. The real tank leaves it at some times.
- **c.** Enlarged, with the uncertainty of $\boldsymbol{t}$ too. The band is wider, 1.03 °C instead of 0.65 °C on average (1 sd), and it holds the real tank.

For **c** we draw 300 values of $\boldsymbol{t}$ from their probability, and make the prediction with each one. The variances add up:

$$
\text{variance of the prediction} = \underbrace{\text{variance of the bias at one } \boldsymbol{t}}_{\text{average over the } \boldsymbol{t}} \;+\;
\underbrace{\text{variance between the predictions}}_{\text{because } \boldsymbol{t} \text{ is uncertain}}
$$

The blue line is flatter in **c**. Away from the best $\boldsymbol{t}$ the gaps are larger, and orthogonality does not let the bias explain what a change of
$\boldsymbol{t}$ could. So these gaps are taken for noise, and the predicted bias is smaller. If you need a single curve, use the one of **b**: it was a
little closer to the real tank on average (typical error 0.67 °C against 0.83 °C, 100 experiments). Use **c** for the uncertainty.

## 6. What should you do?

The real problem is that 9 measurements cannot separate bias from noise. This table compares the solutions. A 90% range should hold the
best $\boldsymbol{t}$ of perfect measurements 90% of the time:

| Measurements | Hyperparameters | Average fitted noise (true: 0.8) | Range holds $t_1$ | Range holds $t_2$ |
|---|---|---|---|---|
| 9 | fitted | 0.19 | 29% | 34% |
| **9** | **averaged** | | **98%** | **99%** |
| **9** | **fitted, noise known** | | **95%** | **87%** |
| 9 times, each measured twice | fitted | 0.69 | 83% | 83% |
| 17 | fitted | 0.55 | 75% | 68% |
| 33 | fitted | 0.74 | 86% | 80% |

(100 experiments per row, so each percentage can be off by a few points. Computed with the model itself, without emulator.)

1. **If you know the noise, give it.** It is the best solution, and it costs nothing: `FittedHyperparameters(noise_sd=0.8)`.
2. **If you can measure more, do it.** Measuring twice at the same points shows the noise directly: 9 times measured twice did better than 17 different times.
3. **If you can do neither, average.** With 9 measurements the ranges are then wider than needed, but they do not claim more than we know.
   With 33, fitted and averaged ranges are almost the same.

## Limits of this example

- **The error of the emulator is not in the uncertainty of $\boldsymbol{t}$.** Here it does not matter: with the real model in its place, the range of $t_1$
  is 59.2 to 63.7 °C instead of 59.4 to 63.7 °C. Check it with a few extra runs if your model is harder to emulate.
- **A grid works with two or three parameters.** With more, use the same `objective` in a Markov chain Monte Carlo (MCMC) sampler.
- **The prediction needs the model at the new points.** When you run your model, save its outputs there too.
