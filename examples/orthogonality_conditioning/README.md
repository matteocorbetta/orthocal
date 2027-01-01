# Conditioning on orthogonality, one number at a time

The other examples show how to **use** orthocal. This one shows the **math** inside it. Read the
[quickstart](../quickstart/README.md) first: it explains the bias and why it must be orthogonal.

Conditioning a Gaussian on a measurement is familiar: $X \mid Y$. orthocal also conditions on the orthogonality condition,
which looks like an integral equal to 0. Where does an integral enter $X \mid Y$? The answer is short:

> **The integral is one more random variable in $Y$, and its observed value is 0.**

To see it, we use a problem so small that every matrix fits on the screen, and we build the full covariance matrix by hand.

```
uv run --group examples python examples/orthogonality_conditioning/orthogonality_conditioning.py
```

It takes a few seconds. It prints all the matrices, shows the five figures of this page and saves them in `figures/`. If you
do not see the figures below, run the script once.

## The problem

We measure the temperature of the water in a tank at 3 heights $x$. The model says that the water is well mixed, so the
temperature is the same everywhere. It has one unknown parameter, $t$:

$$
f(x, t) = t
$$

The real tank is a little warmer at the top. No $t$ can explain that, so there is a bias $\zeta(x)$, plus the noise $\epsilon$:

$$
y(x) = f(x, t) + \zeta(x) + \epsilon
$$

| Height $x$ | 0 | 0.5 | 1 |
|---|---|---|---|
| Measurement $y$ | 21 °C | 22 °C | 22 °C |
| Residual $r = y - f$ at $t = 20$ °C | 1 | 2 | 2 |

In steps 1 to 3, $t$ stays at 20 °C, a first guess. In step 4 we look for the best one.

## Step 1. The covariance matrix without orthogonality

![The problem, the kernel, and the covariance matrix of bias and residuals](figures/1_covariance.png)

There are 6 random variables: the bias at the 3 heights, $\boldsymbol{\zeta}$, which we want to know, and the 3 residuals,
$\boldsymbol{r} = \boldsymbol{\zeta} + \boldsymbol{\epsilon}$, which we observe. Before we look at the measurements, all of them have
mean 0.

**The kernel gives the covariances of the bias** (panel b). The closer two heights, the more similar the bias:

$$
k(x, x') = s^2 \exp\left( -\frac{(x - x')^2}{2 \ell^2} \right), \qquad s = 1\,\text{°C}, \quad \ell = 0.5
$$

Its values at the 3 heights form the matrix $\boldsymbol{K}$. The residuals contain the same bias, plus noise with a standard
deviation of 0.1 °C. So all 6 variables together have this covariance (panel c):

$$
\text{Cov}\begin{pmatrix} \boldsymbol{\zeta} \\ \boldsymbol{r} \end{pmatrix} =
\begin{pmatrix} \boldsymbol{K} & \boldsymbol{K} \\ \boldsymbol{K} & \boldsymbol{K} + \boldsymbol{\Sigma} \end{pmatrix},
\qquad \boldsymbol{\Sigma} = 0.01\, \boldsymbol{I}
$$

This is ordinary Gaussian process regression. Nothing is orthogonal yet.

## Step 2. Condition on orthogonality

**From the integral to a number.** The orthogonality condition says that the bias contains nothing that a small change of $t$
could explain. In the paper of Plumlee (2017) it is an integral over $x$. orthocal uses a sum over the measured points:

$$
a = \sum_{x} \zeta(x)\, \frac{\partial f(x, t)}{\partial t} = 0
$$

Raising $t$ by 1 °C raises this model by 1 °C at every height, so $\partial f / \partial t = 1$ and

$$
a = \zeta_1 + \zeta_2 + \zeta_3
$$

So $a$ is **not a point $x$ where something is zero**. It is one number, made from the three biases. A sum of Gaussian variables
is Gaussian too, so $a$ can join the matrix as a 7th variable.

![The covariance matrix with a as the seventh variable](figures/2_add_a.png)

**The new row needs no new information.** It is a sum of rows that are already there. With $\boldsymbol{g}$ the vector of the
derivatives, here $(1, 1, 1)$:

$$
\text{Cov}(\boldsymbol{\zeta}, a) = \boldsymbol{K} \boldsymbol{g} = (1.742,\; 2.213,\; 1.742),
\qquad
\text{Var}(a) = \boldsymbol{g}^\top \boldsymbol{K} \boldsymbol{g} = 5.697
$$

**Why is $\text{Var}(a)$ not 0, if $a$ must be 0?** Because 5.697 is the variance of $a$ **before** we observe it, and 0 is its
observed value. The same is true of any measurement: $r_1$ has a variance of 1.010 and an observed value of 1. If
$\text{Var}(a)$ were 0 from the start, the bias would already be orthogonal, and there would be nothing to impose.

**Now condition on $a = 0$**, with the usual formula for $X \mid Y$. It has two parts, a mean and a covariance:

$$
\text{E}(\boldsymbol{\zeta} \mid a = 0) = \boldsymbol{0} + \text{Cov}(\boldsymbol{\zeta}, a)\, \text{Var}(a)^{-1}\, (\underbrace{0}_{\text{observed } a} - \underbrace{0}_{\text{mean of } a}) = \boldsymbol{0}
$$

$$
\text{Cov}(\boldsymbol{\zeta} \mid a = 0) = \boldsymbol{K} - \text{Cov}(\boldsymbol{\zeta}, a)\, \text{Var}(a)^{-1}\, \text{Cov}(a, \boldsymbol{\zeta})
$$

**Where is the 0 imposed?** In the mean: it is the observed value of $a$. It does not appear in the covariance, because the
covariance of a Gaussian given $Y$ never depends on the observed value of $Y$. Each part does one half of the work:

- **The covariance says that $a$ is known exactly.** It can no longer vary.
- **The mean says which value it has.** Here it is 0.

To see it, suppose we had observed $a = 3$ instead. Only the mean changes:

| Observed | Mean of $\zeta_1, \zeta_2, \zeta_3$ | Sum of the means | Covariance |
|---|---|---|---|
| $a = 0$ | 0, 0, 0 | **0** | the last matrix below |
| $a = 3$ | 0.917, 1.165, 0.917 | **3** | the same matrix |

The mean was already 0 before, so conditioning on $a = 0$ does not move it. This is why the 0 is easy to miss: all the visible
change is in the covariance.

![The covariance of the bias before, what is subtracted, and after](figures/3_plumlee.png)

For example, the first entry is $1 - 1.742 \times 1.742 / 5.697 = 0.467$. In the last matrix:

- **Every row sums to 0.** The sum of the three biases can no longer vary.
- **$\zeta_1$ and $\zeta_3$ now have a negative covariance.** If the bias is higher at one end of the tank, it must be lower
  somewhere else.

**This is the equation of Plumlee (2017)**, in other symbols:

$$
r_\theta(x, x') = r(x, x') - h_\theta(x)^\top H_\theta^{-1} h_\theta(x')
$$

| Plumlee | Here | Meaning |
|---|---|---|
| $r(x, x')$ | $k(x, x')$, $\boldsymbol{K}$ | covariance of the bias, without orthogonality |
| $h_\theta(x)$ | $\boldsymbol{K} \boldsymbol{g}$ | covariance between the bias at $x$ and $a$ |
| $H_\theta$ | $\boldsymbol{g}^\top \boldsymbol{K} \boldsymbol{g}$ | variance of $a$ |
| $r_\theta(x, x')$ | $\boldsymbol{K}_\perp$ | covariance of the bias, with orthogonality |

_Do not confuse_ Plumlee's $r(x, x')$, a kernel, with our residuals $\boldsymbol{r}$. The script computes the matrix in both ways,
and they agree.

**The 0 is not inside $r_\theta$.** A covariance can only say how much $a$ varies, and $r_\theta$ says "not at all":

$$
\text{Var}(a \mid a = 0) = \boldsymbol{g}^\top \boldsymbol{K}_\perp\, \boldsymbol{g} = H_\theta - H_\theta H_\theta^{-1} H_\theta = 0
$$

The value of $a$ is in the mean that goes with $r_\theta$. The orthogonal bias is a Gaussian process with both:

$$
\zeta \sim \mathcal{GP}\big(\, \underbrace{0}_{\text{the value of } a \text{ is } 0},\;\; \underbrace{r_\theta(x, x')}_{a \text{ does not vary}} \,\big)
$$

With $a = 3$ it would be $\mathcal{GP}\big(h_\theta(x)^\top H_\theta^{-1}\, 3,\; r_\theta(x, x')\big)$: the same $r_\theta$, another mean.

## Step 3. Samples from the posterior

We have not used the measurements yet. Now we condition on the residuals too, with the same formula, and draw random biases
from the result.

![Random biases before and after the measurements, without and with orthogonality](figures/4_samples.png)

- **Before the measurements** (a, b), the bias can be anything smooth. With orthogonality, the 3 dots of **every** curve sum
  to 0, not only their average.
- **The posterior without orthogonality** (c) goes straight through the residuals. The bias explains everything.
- **The posterior with orthogonality** (d) has the same shape, but lies about 1.65 °C lower. The bias may not explain that shift,
  because a change of $t$ could. The gap between the curves and the black diamonds is left to $t$.

| Posterior mean | $\zeta_1$ | $\zeta_2$ | $\zeta_3$ | Sum |
|---|---|---|---|---|
| Without orthogonality | 0.999 | 1.989 | 1.987 | 4.97 |
| With orthogonality | −0.653 | 0.318 | 0.335 | 0 |

Only the 3 measured points are in the sum. Between them, the curves are free.

**How to draw a sample.** With mean $\boldsymbol{m}$ and covariance $\boldsymbol{C} = \boldsymbol{U} \boldsymbol{D} \boldsymbol{U}^\top$, a sample is

$$
\boldsymbol{m} + \boldsymbol{U} \boldsymbol{D}^{1/2} \boldsymbol{z}, \qquad \boldsymbol{z} \sim \mathcal{N}(\boldsymbol{0}, \boldsymbol{I})
$$

The usual method takes the Cholesky factor of $\boldsymbol{C}$. It needs a covariance without zero eigenvalues, and here there is
one: no sample may move along $\zeta_1 + \zeta_2 + \zeta_3$.

## Step 4. The best $t$

Now we try many values of $t$. Each one gives other residuals $\boldsymbol{r}(t)$. The objective function $J(t)$ says how plausible
they are, **before** we condition on them. It is the log marginal likelihood of the measurements:

$$
J(t) = \log \mathcal{N}\big( \boldsymbol{r}(t);\; \boldsymbol{0},\; \boldsymbol{C} \big), \qquad
\boldsymbol{C} =
\begin{cases}
\boldsymbol{K} + \boldsymbol{\Sigma} & \text{without orthogonality} \\
\boldsymbol{K}_\perp + \boldsymbol{\Sigma} & \text{with orthogonality}
\end{cases}
$$

In general $J$ also contains the log prior of $t$. Here all $t$ count the same, so we leave it out.

![The predictions at three values of t, and the objective function J](figures/5_best_t.png)

| | Best $t$ | 95% range |
|---|---|---|
| Bias without orthogonality | 21.45 °C | 19.98 to 22.93 |
| Bias with orthogonality | 21.67 °C | 21.56 to 21.77 |

- **Without orthogonality** (a), the bias repairs every $t$. All the predictions fit the measurements, so a wide range of $t$ is
  plausible.
- **With orthogonality** (b), the bias of this model is the same at every $t$. Only one $t$ brings the prediction to the measurements. It is
  21.67 °C, the mean of the measurements, which is also the least-squares fit of this model.

**Why the peak becomes narrow.** A wrong $t$ shifts all the residuals together, so their sum is far from 0. At $t = 20$ °C the sum
is 5. Whether that is plausible depends on the variance of the sum:

| | Variance of the sum | A sum of 5 is | $J(20\,\text{°C})$ |
|---|---|---|---|
| Without orthogonality | 5.697 + 0.03 | 2.1 standard deviations: possible | −4.7 |
| With orthogonality | 0 + 0.03 | 29 standard deviations: practically impossible | −417 |

The 5.697 is $\text{Var}(a)$ from step 2: the freedom of the bias to imitate a change of $t$. Orthogonality removes it, and only the
noise of the three measurements, $3 \times 0.01$, is left.

## What orthocal does differently

orthocal never builds these matrices. It conditions on the measurements first and on $a = 0$ second. The order does not change
the result, but it saves work: the first part is the same at every $t$, and only the second, which is small, must be repeated.
This is why Plumlee's equation does not appear in the code of the package.

orthocal is also more general than this example:

| Here | In orthocal |
|---|---|
| One output and one parameter | Any number of both. There is one $a$ for each parameter, so $H_\theta$ is a small matrix |
| The gradient is 1 everywhere | The gradient changes with $x$ and $t$, so orthogonality is imposed again at each $t$ |
| The size, lengthscale and noise of the bias are given | They can be fitted, see [unknown_bias](../unknown_bias/README.md) |

The full derivation, with many outputs and parameters, is in [docs/orthogonality.md](../../docs/orthogonality.md).

## Where to look in the code

In [orthogonality_conditioning.py](orthogonality_conditioning.py):

| Step | Class or function |
|---|---|
| 1 | `BiasAndResiduals`: the 6 × 6 matrix |
| 2 | `JointGaussian.with_weighted_sum` adds $a$; `JointGaussian.given` conditions on it; `PlumleeKernel` is the equation of the paper |
| 3 | `JointGaussian.sample` |
| 4 | `ObjectiveFunction` |

The line that imposes orthogonality is this one. The 0 is the observed value of $a$:

```python
self.orthogonal = self.with_a.given("a", torch.zeros(1))
```

## Read more

- M. Plumlee (2017). *Bayesian calibration of inexact computer models.* Journal of the American Statistical Association, 112(519),
  1274–1285.
