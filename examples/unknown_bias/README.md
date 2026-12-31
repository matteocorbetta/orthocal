# Unknown bias: when you know nothing about the bias

Read the [quickstart](../quickstart/README.md) first. It explains the bias and orthogonality.

In the `quickstart` example we assumed known hyperparameters for the bias correction term. But typically, you do not know them. Here orthocal fits them to the measurements for a more realistic case. You only have to leave them out when instantiating the orthogonal bias class:

```python
bias = OrthogonalBias(x, y)
```

To run the example:

```
uv run --group examples python examples/unknown_bias/unknown_bias.py
```

It takes a few seconds. It shows the six figures of this page and saves them in `figures/`. If you do not see the figures
below, run the script once.

## 1. The problem

![The model over flow and speed, before the fit, and what the parameters do](figures/1_model.png)

**The measurements.** We measured the _head_ $H$ of a pump, that is, how high it can lift the water. There are two inputs $\boldsymbol{x} = [x_1, x_2]$, scaled flow rate $x_1$ and scaled pump rotational speed $x_2$. We measured at 40 points: 10 flows at each of 4 speeds. Every measurement has Gaussian noise with zero mean and a standard deviation of 0.4 m. We do not tell orthocal this value.

**The model.** It computes the head from the inputs and two unknown parameters $\boldsymbol{t} = [t_1, t_2]$, both from −1 to 1:

$$
H = 60\; e^{\,0.2 t_1}\; \omega^2 \;-\; 25\; e^{\,0.5 t_2}\; \dot{m}^2
$$

The inputs in the figures are scaled from 0 to 1. The formula uses $\dot{m}=0.1 + 0.9\,x_1$ for the flow and $\omega = 0.7 + 0.3\,x_2$ for the speed, as fractions of their maximum values. So they have no units, and the head $H$ is in metres. Here's an explanation of the subplots:

- **a.** The model at every flow and speed, at a first guess $\boldsymbol{t} = (0, 0)$. The dots are the points where we measured.
- **b.** The same model as one curve per speed. It misses the measurements.
- **c.** A larger $t_1$ gives more head, above all at high speed.
- **d.** A larger $t_2$ gives more losses, above all at high flow.

**What the model misses.** In the real pump, some water recirculates. This adds a wave to the head, which changes with the flow
and hardly with the speed. No value of $\boldsymbol{t}$ can make this wave.

## 2. The fit

![The fit with no bias, and with a bias with orthogonality](figures/2_fit.png)

Each column is one speed.

- **Top, no bias.** The usual least-squares fit. The model passes through the middle of the wave, and the orange gaps remain.
- **Bottom, bias with orthogonality.** The model (green) is almost the same. The bias adds the wave, and the prediction (blue)
  follows the real pump.

![The best t of the two fits, and how uncertain t is](figures/3_best_t.png)

| | $t_1$ | $t_2$ |
|---|---|---|
| No bias | 0.238 | −0.334 |
| Bias with orthogonality | 0.235 | −0.339 |

As in the quickstart, the best $\boldsymbol{t}$ hardly changes when we add a bias with orthogonality, and it is well determined (small blue region). With a bias without orthogonality, $\boldsymbol{t}$ could be anywhere in the large grey region.

The white diamond is the $\boldsymbol{t}$ we used to invent the real pump. It is not the best $\boldsymbol{t}$, because a part of the recirculation looks just like a change of $\boldsymbol{t}$. The quickstart explains this.

## 3. The hyperparameters

| Hyperparameter | Question it answers | Fitted value |
|---|---|---|
| Size of the bias (`bias_sd`) | How large are the errors of the model? | 2.56 m |
| Lengthscale of the flow, $x_1$ | How far must the flow move before the bias changes? | 0.196 |
| Lengthscale of the speed, $x_2$ | How far must the speed move before the bias changes? | 3, the upper limit |
| Noise (`noise_sd`) | How large is the measurement error? | 0.384 m (the true value is 0.4 m) |

Both inputs go from 0 to 1. So a lengthscale of 0.196 means that the bias changes several times over the range of the flow. A
lengthscale of 3 means that it hardly changes with the speed. orthocal found this from the measurements alone.

### Why they matter

![The bias with three wrong sets of hyperparameters, and with the fitted ones](figures/4_why_it_matters.png)

The points are the gaps between the measurements and the model at the lowest speed. The curve is the bias that orthocal
predicts from them.

- **Too wiggly:** the lengthscales are too short and the noise too small. The bias follows the noise, and is very uncertain
  between the points.
- **Too stiff:** the lengthscales are too long. The bias misses the wave.
- **Too noisy:** the noise is too large and the bias too small. The wave is taken for noise and ignored.
- **Fitted:** the bias follows the wave but not the noise.

### How orthocal fits them

Each set of hyperparameters makes some shapes of the bias likely and others unlikely. orthocal takes the set under which the
measurements we really have are most plausible. In the figure above, it is the set with the highest log-plausibility: −33,
against −65, −87 and −358.

The bias is what the model leaves over **at a good $\boldsymbol{t}$**, and at first we do not know a good $\boldsymbol{t}$. So orthocal repeats the fit after
every run of the model:

![The fitted hyperparameters after each run of the model](figures/5_hyperparameters.png)

After the first 6 runs, no $\boldsymbol{t}$ is good yet, and the large gaps are taken for noise. BoTorch then finds better values of $\boldsymbol{t}$. From
run 8 on, the hyperparameters no longer change, and the noise is close to its true value.

## 4. The result at new points

![Errors at 300 new points, with and without the bias](figures/6_new_points.png)

We now predict the head at 300 points that were never measured. The typical error is 1.91 m with the model alone, and
**0.21 m** with the model + bias.

## Advice for your own data

**If you know the measurement noise, give it.** It is the most useful of these numbers, above all with few measurements:

```python
bias = OrthogonalBias(x, y, FittedHyperparameters(noise_sd=0.4))
```

**With few measurements, do not trust the uncertainty too much.** The fit gives one set of hyperparameters and treats it as
certain. This is fine to find the best $\boldsymbol{t}$. But the ranges of $\boldsymbol{t}$ and of the bias may then be too narrow.

To use your own model, follow the steps at the end of the [quickstart](../quickstart/README.md#use-it-with-your-own-model). The
code of this example is in [unknown_bias.py](unknown_bias.py).
