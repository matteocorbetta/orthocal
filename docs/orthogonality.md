# Orthogonality

## 1. The problem

We have measurements $\boldsymbol{y}$ at some points $x$, and a model $\boldsymbol{f}$ with unknown parameters
$\boldsymbol{t}$. The model misses some physics, so we add a bias $\boldsymbol{\zeta}$ to correct it:

$$
\boldsymbol{y}(x) = \boldsymbol{f}(x, \boldsymbol{t}) + \boldsymbol{\zeta}(x) + \boldsymbol{\epsilon}
$$

where $\boldsymbol{\epsilon}$ is the measurement noise. Both $\boldsymbol{t}$ and $\boldsymbol{\zeta}$ are unknown, and we want
to find both from the same measurements.

**The difficulty: for every $\boldsymbol{t}$ there is a bias that explains the measurements.** It is simply what the model leaves
over at that $\boldsymbol{t}$.

**In practice** we can choose the bias to be a Gaussian process (GP), which prefers small and smooth biases. Predictions are much better with the bias, but we no longer know $\boldsymbol{t}$. We need one more condition, which says which
part of the measurements belongs to the model and which part to the bias. That's the orthogonality imposed by `orthocal`.

## 2. The orthogonality condition

**Definition of the best $\boldsymbol{t}$.** It is the $\boldsymbol{t}$ that leaves the smallest bias, in the least-squares sense:

$$
L(\boldsymbol{t}) = \sum_{x} \sum_{j} \left( \frac{\zeta_j(x)}{s_j} \right)^2
$$

The sums run over the measured points $x$ and the outputs $j$. The bias $\zeta_j$ depends on $\boldsymbol{t}$: it is the real system,
without noise, minus the model. The scale $s_j$ makes outputs with different units comparable.

**The orthogonality condition.** The real system does not depend on $\boldsymbol{t}$, so
$\partial \zeta_j / \partial t_k = - \partial f_j / \partial t_k$. At the minimum of $L$ all the derivatives are zero, which gives one
equation for each parameter $t_k$:

$$
\sum_{x} \sum_{j} \frac{\zeta_j(x)}{s_j^2}\, \frac{\partial f_j(x, \boldsymbol{t})}{\partial t_k} = 0
$$

In matrix form, with the bias at all points and outputs stacked in one vector $\boldsymbol{\zeta}$:

$$
\boldsymbol{G}(\boldsymbol{t})^\top\, \boldsymbol{W}\, \boldsymbol{\zeta} = \boldsymbol{0}
$$

$\boldsymbol{G}$ is the gradient of the model, with one column per parameter, and $\boldsymbol{W}$ is diagonal with entries $1/s_j^2$. These
are the normal equations of least squares: **the bias is orthogonal to every direction in which a small change of
$\boldsymbol{t}$ moves the model.**

**From a definition to a constraint.** We cannot minimise $L$ directly, because we never see the real system without noise. But we
know that the bias at the best $\boldsymbol{t}$ must satisfy the orthogonality condition. So `orthocal` imposes this condition on the bias at every
candidate $\boldsymbol{t}$, before looking at the measurements. This is the approach of Plumlee (2017). Without orthogonality, we are
back to the approach of Kennedy and O'Hagan (2001).

**What to keep in mind**

- **The orthogonality condition constrains the bias, not the residuals.** The residuals, measurements minus model, also contain
  noise, so they satisfy it only approximately, even at the best $\boldsymbol{t}$.
- **The measured points are part of the definition.** The sum runs over them and over nothing else. With other points, the best
  $\boldsymbol{t}$ can be different.
- **So are the scales.** They matter when two outputs prefer different values of $\boldsymbol{t}$. By default, $s_j$ is the standard
  deviation of the measurements of output $j$ over $x$. To choose your own, use the argument `scales` of `OrthogonalBias`.
- **The orthogonality condition is local.** It holds at any stationary point of $L$, not only at the minimum. It need not hold if the best
  $\boldsymbol{t}$ is on the edge of the allowed range.

## 3. What imposing orthogonality does to the bias

We impose orthogonality by conditioning the GP of the bias on the equation of section 2, exactly as one conditions a GP on data. The only difference is
that the "observed" value is zero, and comes from the definition of the best $\boldsymbol{t}$, not from a measurement.

**The GP without orthogonality.** Each output has its own independent GP with zero mean and a squared exponential kernel:

$$
\kappa_j(x, x') = b_j^2 \exp\left( -\frac{1}{2} \sum_i \frac{(x_i - x_i')^2}{\ell_{ji}^2} \right)
$$

where $b_j$ is the size of the bias of output $j$, and $\ell_{ji}$ its lengthscale along the input $x_i$. At the measured points,
$\boldsymbol{\zeta} \sim \mathcal{N}(\boldsymbol{0}, \boldsymbol{K})$, where $\boldsymbol{K}$ has one block per output.

**The left side of the orthogonality condition is Gaussian too.** Call it
$\boldsymbol{a} = \boldsymbol{G}^\top \boldsymbol{W} \boldsymbol{\zeta}$. It has one entry per parameter and is linear in
$\boldsymbol{\zeta}$, so the two are jointly Gaussian:

$$
\text{Cov}(\boldsymbol{a}, \boldsymbol{a}) = \boldsymbol{H} = \boldsymbol{G}^\top \boldsymbol{W} \boldsymbol{K} \boldsymbol{W} \boldsymbol{G},
\qquad
\text{Cov}(\boldsymbol{\zeta}, \boldsymbol{a}) = \boldsymbol{K} \boldsymbol{W} \boldsymbol{G}
$$

**Conditioning on orthogonality, $\boldsymbol{a} = \boldsymbol{0}$.** The usual Gaussian formula leaves the mean at zero and changes the covariance:

$$
\boldsymbol{\zeta} \mid (\boldsymbol{a} = \boldsymbol{0}) \sim \mathcal{N}(\boldsymbol{0}, \boldsymbol{K}_\perp),
\qquad
\boldsymbol{K}_\perp = \boldsymbol{K} - \boldsymbol{K} \boldsymbol{W} \boldsymbol{G}\, \boldsymbol{H}^{-1} \boldsymbol{G}^\top \boldsymbol{W} \boldsymbol{K}
$$

Multiplying out gives $\boldsymbol{G}^\top \boldsymbol{W} \boldsymbol{K}_\perp = \boldsymbol{0}$. So **every bias drawn from the new GP is
orthogonal**, not only their average. The same formula holds at points that were not measured. There, replace
$\boldsymbol{K} \boldsymbol{W} \boldsymbol{G}$ with the covariance between $\boldsymbol{a}$ and the bias at those points.

**Then come the measurements.** The rest is ordinary GP regression on the residuals
$\boldsymbol{y} - \boldsymbol{f}(\boldsymbol{t})$, with $\boldsymbol{K}_\perp$ in place of $\boldsymbol{K}$. At the measured points, the
predicted bias is

$$
\boldsymbol{K}_\perp \left( \boldsymbol{K}_\perp + \boldsymbol{\Sigma} \right)^{-1} \left( \boldsymbol{y} - \boldsymbol{f}(\boldsymbol{t}) \right)
$$

where $\boldsymbol{\Sigma}$ is the diagonal covariance of the noise. This predicted bias is orthogonal too.

**What changes**

- **There is one GP for each $\boldsymbol{t}$**, because $\boldsymbol{G}$ depends on $\boldsymbol{t}$.
- **The bias loses one degree of freedom per parameter.** These are exactly the ones that compete with $\boldsymbol{t}$. All the others
  stay free.
- **The outputs can become correlated.** Without orthogonality they are independent, but the orthogonality condition sums over all of them.

**In the code**

```python
gp = bias.given(gradient)               # the bias GP at one t, conditioned on a = 0
gp.posterior(x_new, curve)              # the bias at new points, given the measurements
```

`bias` is an `OrthogonalBias` whose hyperparameters have values, `gradient` holds the derivatives of the model at that
$\boldsymbol{t}$, with shape (points, outputs, parameters), and `curve` its outputs. With BoTorch you do not need these calls:
`OrthogonalObjective` makes them for you. Conditioning on orthogonality first or on the measurements first gives the
same result, so the package uses the measurements first. The expensive part is then shared by all $\boldsymbol{t}$ (for given hyperparameters), and each $\boldsymbol{t}$ adds
only small matrices, with one row per parameter.

## 4. The objective function $J(\boldsymbol{t})$

BoTorch searches for the $\boldsymbol{t}$ that maximises an objective function $J(\boldsymbol{t})$. In `orthocal`, $J$ is the log marginal
likelihood of the measurements, with an orthogonal bias, plus the log prior of $\boldsymbol{t}$:

$$
J(\boldsymbol{t}) = \log p(\boldsymbol{y} \mid \boldsymbol{t}, \boldsymbol{a} = \boldsymbol{0}) + \log p(\boldsymbol{t})
$$

So $J$ is the log posterior of $\boldsymbol{t}$, up to a constant. You can give the prior $p(\boldsymbol{t})$ with the argument
`log_prior`. Without it, all $\boldsymbol{t}$ count the same.

**$J$ measures how well the measurements are fitted.** Let $\boldsymbol{r} = \boldsymbol{y} - \boldsymbol{f}(\boldsymbol{t})$ be the residuals,
and $\boldsymbol{C} = \boldsymbol{K}_\perp + \boldsymbol{\Sigma}$ their covariance: orthogonal bias plus noise. Then

$$
\log p(\boldsymbol{y} \mid \boldsymbol{t}, \boldsymbol{a} = \boldsymbol{0}) =
-\frac{1}{2}\, \boldsymbol{r}^\top \boldsymbol{C}^{-1} \boldsymbol{r}
\;-\; \frac{1}{2} \log |\boldsymbol{C}|
\;+\; \text{constant}
$$

- **The first term is the quality of the fit.** It is a weighted sum of squared residuals. Residuals that an orthogonal bias can explain
  cost little. Residuals that only the noise can explain cost a lot.
- **The second term penalises flexibility.** A bias that could explain almost anything gets a lower $J$ than one that expects what
  was measured.

So $J$ does not measure the fit of the model alone. It measures the fit of the model, together with a bias that may not do the work
of $\boldsymbol{t}$.

**Why orthogonality makes $J$ sensitive to $\boldsymbol{t}$.** Take the part of the residuals that a small change of $\boldsymbol{t}$ could
explain, $\boldsymbol{G}^\top \boldsymbol{W} \boldsymbol{r}$. An orthogonal bias contributes nothing to it, so only the noise can explain it:

| | Covariance of $\boldsymbol{G}^\top \boldsymbol{W} \boldsymbol{r}$ |
|---|---|
| Bias with orthogonality | $\boldsymbol{G}^\top \boldsymbol{W} \boldsymbol{\Sigma} \boldsymbol{W} \boldsymbol{G}$ |
| Bias without orthogonality | $\boldsymbol{G}^\top \boldsymbol{W} \boldsymbol{\Sigma} \boldsymbol{W} \boldsymbol{G} + \boldsymbol{H}$ |

$\boldsymbol{H}$ is the contribution of the bias, usually much larger than that of the noise. Without orthogonality, the bias can explain
the residuals of a wrong $\boldsymbol{t}$, and $J$ hardly drops. With orthogonality it cannot, and $J$ drops quickly.

**How the package computes the likelihood.** Bayes' rule splits it into two parts:

$$
\log p(\boldsymbol{y} \mid \boldsymbol{t}, \boldsymbol{a} = \boldsymbol{0}) = \log p(\boldsymbol{y} \mid \boldsymbol{t}) + \log \frac{p(\boldsymbol{a} = \boldsymbol{0} \mid \boldsymbol{y}, \boldsymbol{t})}{p(\boldsymbol{a} = \boldsymbol{0} \mid \boldsymbol{t})}
$$

The first part is the log marginal likelihood without orthogonality. The second part is positive if the measurements make orthogonality
of the bias more credible than it was before them, and negative if they make it less credible.

**In the search.** `OrthogonalObjective` computes $J$ for BoTorch:

- **The model outputs $\boldsymbol{f}(\boldsymbol{t})$** are the real ones where the model was run. At any other $\boldsymbol{t}$ they are drawn
  from the emulator.
- **The model gradient $\boldsymbol{G}(\boldsymbol{t})$** is the derivative of the emulator's mean, or your own function if you have one.
- **The attribute `scores`** holds the values of $J$ at all the runs made so far. Compare values of $J$ only within one
  `OrthogonalObjective`: after each run the emulator and the fitted hyperparameters change, and with them all the values of $J$.

## 5. Orthogonality calculation details

How `orthocal` computes $J(\boldsymbol{t})$ and the bias. The sizes are $n$ measured points, outputs $j = 1, \dots, q$, and $p$ parameters.
If some directions of $\boldsymbol{t}$ are left out (section 6), $p$ is the number of directions that are kept.

### Step 1. Scale each output

$$
\bar{\boldsymbol{r}}_j = \frac{\boldsymbol{y}_j - \boldsymbol{f}_j(\boldsymbol{t})}{s_j},
\qquad
\bar{\boldsymbol{G}}_j = \frac{1}{s_j} \frac{\partial \boldsymbol{f}_j(\boldsymbol{t})}{\partial \boldsymbol{t}},
\qquad
\bar{\boldsymbol{K}}_j = \frac{\boldsymbol{K}_j}{s_j^2},
\qquad
\bar{\sigma}_j^2 = \frac{\sigma_j^2}{s_j^2}
$$

$\bar{\boldsymbol{r}}_j$ ($n$) are the residuals, $\bar{\boldsymbol{G}}_j$ ($n \times p$) the model gradient, $\bar{\boldsymbol{K}}_j$ ($n \times n$)
the covariance of the bias without orthogonality, and $\bar{\sigma}_j^2$ the noise variance. A bar means that the
output is measured in units of its scale $s_j$, so variances and covariances are divided by $s_j^2$.

### Step 2. Diagonalise the covariance of the bias

$$
\bar{\boldsymbol{K}}_j = \boldsymbol{Q}_j \boldsymbol{D}_j \boldsymbol{Q}_j^\top,
\qquad
\boldsymbol{D}_j = \text{diag}(d_{1j}, \dots, d_{nj})
$$

This is the only expensive step, and it does not depend on $\boldsymbol{t}$. Then, at each $\boldsymbol{t}$, rotate:

$$
\tilde{\boldsymbol{r}}_j = \boldsymbol{Q}_j^\top \bar{\boldsymbol{r}}_j,
\qquad
\tilde{\boldsymbol{G}}_j = \boldsymbol{Q}_j^\top \bar{\boldsymbol{G}}_j
$$

### Step 3. Log marginal likelihood without orthogonality

$$
\log p(\boldsymbol{y} \mid \boldsymbol{t}) =
-\frac{1}{2} \sum_{j=1}^{q} \sum_{i=1}^{n} \left[ \frac{\tilde{r}_{ij}^2}{d_{ij} + \bar{\sigma}_j^2} + \log (d_{ij} + \bar{\sigma}_j^2) \right] + \text{constant}
$$

### Step 4. Distribution of $\boldsymbol{a}$

The orthogonality condition is $\boldsymbol{a} = \boldsymbol{G}^\top \boldsymbol{W} \boldsymbol{\zeta} = \boldsymbol{0}$. Before the measurements:

$$
\boldsymbol{a} \mid \boldsymbol{t} \sim \mathcal{N}(\boldsymbol{0}, \boldsymbol{H}),
\qquad
\boldsymbol{H} = \sum_{j} \tilde{\boldsymbol{G}}_j^\top\, \boldsymbol{D}_j\, \tilde{\boldsymbol{G}}_j
$$

After the measurements, with $\boldsymbol{S}_j = \boldsymbol{D}_j (\boldsymbol{D}_j + \bar{\sigma}_j^2 \boldsymbol{I})^{-1}$:

$$
\boldsymbol{a} \mid \boldsymbol{y}, \boldsymbol{t} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{V}),
\qquad
\boldsymbol{\mu} = \sum_{j} \tilde{\boldsymbol{G}}_j^\top\, \boldsymbol{S}_j\, \tilde{\boldsymbol{r}}_j,
\qquad
\boldsymbol{V} = \sum_{j} \bar{\sigma}_j^2\, \tilde{\boldsymbol{G}}_j^\top\, \boldsymbol{S}_j\, \tilde{\boldsymbol{G}}_j
$$

$\boldsymbol{H}$ and $\boldsymbol{V}$ are only $p \times p$. The sums over $j$ are the only place where the outputs meet.

### Step 5. Impose orthogonality

$$
\log \frac{p(\boldsymbol{a} = \boldsymbol{0} \mid \boldsymbol{y}, \boldsymbol{t})}{p(\boldsymbol{a} = \boldsymbol{0} \mid \boldsymbol{t})}
= \frac{1}{2} \log |\boldsymbol{H}| - \frac{1}{2} \log |\boldsymbol{V}| - \frac{1}{2}\, \boldsymbol{\mu}^\top \boldsymbol{V}^{-1} \boldsymbol{\mu}
$$

### Step 6. Objective function

$$
J(\boldsymbol{t}) =
\underbrace{\log p(\boldsymbol{y} \mid \boldsymbol{t})}_{\text{step 3}}
+ \underbrace{\frac{1}{2} \log \frac{|\boldsymbol{H}|}{|\boldsymbol{V}|} - \frac{1}{2}\, \boldsymbol{\mu}^\top \boldsymbol{V}^{-1} \boldsymbol{\mu}}_{\text{step 5}}
+ \underbrace{\log p(\boldsymbol{t})}_{\text{your prior}}
$$

### Step 7. Orthogonal bias at new points

Let $\bar{\boldsymbol{K}}_j^{*}$ be the covariance between the new points and the measured points, $\bar{\boldsymbol{K}}_j^{**}$ the covariance
among the new points, and $\boldsymbol{A}_j = \bar{\boldsymbol{K}}_j^{*} \boldsymbol{Q}_j (\boldsymbol{D}_j + \bar{\sigma}_j^2 \boldsymbol{I})^{-1}$.
Without orthogonality, for each output:

$$
\bar{\boldsymbol{m}}_j = \boldsymbol{A}_j\, \tilde{\boldsymbol{r}}_j,
\qquad
\bar{\boldsymbol{C}}_j = \bar{\boldsymbol{K}}_j^{**} - \boldsymbol{A}_j \left( \bar{\boldsymbol{K}}_j^{*} \boldsymbol{Q}_j \right)^\top,
\qquad
\bar{\boldsymbol{B}}_j = \text{Cov}(\bar{\boldsymbol{\zeta}}_j^{*}, \boldsymbol{a} \mid \boldsymbol{y}, \boldsymbol{t}) = \bar{\sigma}_j^2\, \boldsymbol{A}_j\, \tilde{\boldsymbol{G}}_j
$$

With orthogonality, stack $\bar{\boldsymbol{m}}_j$ and $\bar{\boldsymbol{B}}_j$ over the outputs, and make $\bar{\boldsymbol{C}}$ block diagonal. The
posterior of the bias at the new points is

$$
\bar{\boldsymbol{\zeta}}^{*} \mid \boldsymbol{y}, \boldsymbol{t}, (\boldsymbol{a} = \boldsymbol{0}) \sim \mathcal{N}(\bar{\boldsymbol{\mu}}_\zeta, \bar{\boldsymbol{\Sigma}}_\zeta)
$$

$$
\bar{\boldsymbol{\mu}}_\zeta = \bar{\boldsymbol{m}} - \bar{\boldsymbol{B}} \boldsymbol{V}^{-1} \boldsymbol{\mu},
\qquad
\bar{\boldsymbol{\Sigma}}_\zeta = \bar{\boldsymbol{C}} - \bar{\boldsymbol{B}} \boldsymbol{V}^{-1} \bar{\boldsymbol{B}}^\top
$$

In the units of the outputs, for outputs $j$ and $j'$:

$$
\boldsymbol{\mu}_{\zeta, j} = s_j\, \bar{\boldsymbol{\mu}}_{\zeta, j},
\qquad
\boldsymbol{\Sigma}_{\zeta, jj'} = s_j\, s_{j'}\, \bar{\boldsymbol{\Sigma}}_{\zeta, jj'}
$$

### What is computed when

| Quantity | Computed | Where in the code |
|---|---|---|
| $\boldsymbol{Q}_j$, $\boldsymbol{D}_j$, $\bar{\sigma}_j^2$ | once for each set of hyperparameters | `OrthogonalBias` |
| $\tilde{\boldsymbol{G}}_j$, $\boldsymbol{H}$, $\boldsymbol{V}$ | at each $\boldsymbol{t}$ | `OrthogonalBias.given` |
| $\tilde{\boldsymbol{r}}_j$, $\boldsymbol{\mu}$, steps 3 and 5 | at each $\boldsymbol{t}$, for each curve $\boldsymbol{f}(\boldsymbol{t})$ | `BiasGP.log_marginal` |
| $J(\boldsymbol{t})$ | at each $\boldsymbol{t}$, for each curve $\boldsymbol{f}(\boldsymbol{t})$ | `OrthogonalObjective` |
| Step 7 | when you ask for it | `BiasGP.posterior` |

## 6. Parameters that cannot be told apart

Sometimes a combination of parameters hardly changes the outputs. For example, if only $t_1 + t_2$ matters, the outputs stay the same
when $t_1$ goes up and $t_2$ goes down by the same amount. `orthocal` finds these directions of $\boldsymbol{t}$ and does not impose
orthogonality along them.

### Why orthogonality is not imposed along them

Let $\boldsymbol{u}$ be a direction of $\boldsymbol{t}$ that does not change the outputs, so $\boldsymbol{G} \boldsymbol{u} = \boldsymbol{0}$. Along
$\boldsymbol{u}$, the orthogonality condition holds for every bias, so it says nothing:

$$
\boldsymbol{u}^\top \boldsymbol{a} = (\boldsymbol{G} \boldsymbol{u})^\top \boldsymbol{W} \boldsymbol{\zeta} = 0
\qquad \text{for all } \boldsymbol{\zeta}
$$

But the gradient comes from the emulator, with an error $\boldsymbol{\delta}$. With
$\hat{\boldsymbol{G}} = \boldsymbol{G} + \boldsymbol{\delta}$, what we would impose is

$$
(\hat{\boldsymbol{G}} \boldsymbol{u})^\top \boldsymbol{W} \boldsymbol{\zeta} = (\boldsymbol{\delta} \boldsymbol{u})^\top \boldsymbol{W} \boldsymbol{\zeta} = 0
$$

This constrains the bias with nothing but the error of the emulator. It creates false maxima of $J(\boldsymbol{t})$, and makes us far
too sure of $\boldsymbol{t}$.

### Step 1. Measure the effect of the parameters

Take the runs $\boldsymbol{t}_1, \dots, \boldsymbol{t}_m$ closest to the measurements ($m = 8$, or all the runs if there are fewer), and the
range $\Delta_k$ of each parameter over all the runs. With $\boldsymbol{\Delta} = \text{diag}(\Delta_1, \dots, \Delta_p)$:

$$
\boldsymbol{M} = \frac{1}{m\, n\, q} \sum_{l=1}^{m} \sum_{j=1}^{q}
\boldsymbol{\Delta}\, \bar{\boldsymbol{G}}_j(\boldsymbol{t}_l)^\top\, \bar{\boldsymbol{G}}_j(\boldsymbol{t}_l)\, \boldsymbol{\Delta}
$$

$M_{kk}$ is the mean square change of the scaled outputs when $t_k$ moves over its range.

### Step 2. Find the directions

Give every parameter an effect of 1, then diagonalise:

$$
R_{kk'} = \frac{M_{kk'}}{c_k\, c_{k'}},
\qquad
c_k = \max\left( \sqrt{M_{kk}},\; 0.1\, \max_i \sqrt{M_{ii}} \right),
\qquad
\boldsymbol{R} = \boldsymbol{U}\, \text{diag}(\lambda_1, \dots, \lambda_p)\, \boldsymbol{U}^\top
$$

The eigenvectors are the directions, and $\lambda_k$ is the effect of direction $k$: 0 changes no output, 1 is as strong as a typical
parameter. The lower limit on $c_k$ keeps a very weak parameter weak, instead of magnifying the error of its gradient.

### Step 3. Impose orthogonality along the others

Keep the directions with $\lambda_k \geq \tau$, where $\tau$ is the argument `tolerance` of `OrthogonalObjective`. With their
eigenvectors in the columns of $\boldsymbol{U}_\tau$:

$$
\boldsymbol{P} = \text{diag}\left( \frac{\Delta_1}{c_1}, \dots, \frac{\Delta_p}{c_p} \right) \boldsymbol{U}_\tau,
\qquad
\boldsymbol{P}^\top \boldsymbol{G}(\boldsymbol{t})^\top \boldsymbol{W} \boldsymbol{\zeta} = \boldsymbol{0}
$$

All the equations of sections 3 to 5 stay the same, with $\boldsymbol{G} \boldsymbol{P}$ in place of $\boldsymbol{G}$. If all the directions are
kept, this is the full orthogonality condition of section 2.

| `tolerance` | Orthogonality is imposed |
|---|---|
| 0 | along all directions |
| 0.01 (default) | along the directions that change the outputs at least 0.1 times as much as a typical parameter ($\sqrt{0.01} = 0.1$) |
| infinity | along no direction: the bias without orthogonality |

### What this means for the results

- **Along a direction that is left out, $\boldsymbol{t}$ stays uncertain.** The measurements cannot determine it, and $J$ does not pretend
  that they can.
- **$\boldsymbol{P}$ is the same at every $\boldsymbol{t}$.** It is computed once in each `OrthogonalObjective`. Otherwise $J$ would jump where
  a direction enters or leaves.
- **To see the directions**, their effects, and which ones are left out, use `print(objective.directions)`.

## Read more

- M. Plumlee (2017). *Bayesian calibration of inexact computer models.* Journal of the American Statistical Association, 112(519),
  1274–1285. The approach used by `orthocal`.
- M. C. Kennedy and A. O'Hagan (2001). *Bayesian calibration of computer models.* Journal of the Royal Statistical Society: Series B,
  63(3), 425–464. Calibration with a bias without orthogonality.
- [Where the orthogonality condition comes from](../examples/studies/unified_formulation/orthogonality_condition.md): a derivation in plain
  language.
- [Orthogonal calibration as GP regression](../examples/studies/unified_formulation/orthogonal_gp_regression.md): the full derivation, in
  the language of GP regression.
