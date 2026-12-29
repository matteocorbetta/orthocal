# Calibration when nobody tells you how large, how smooth and how noisy

*What we learned in `examples/studies/bias_hyperparameter_estimation/`, steps 1 to 3.*

**The question.** A Bayesian calibration needs three numbers besides the parameters $t$: how large the bias
is, how smooth it is, and how noisy the measurements are. In the [gradient study](../gradient_study/gradient_study.md)
we chose them by hand. In a real problem they are unknown. Can the same data tell us, and what does it change?

**The short answer.**

1. The data tell us the noise and the smoothness of the bias, once there are a few tens of measurements. The
   size of the bias stays uncertain, by almost a factor of 2, however densely we measure.
2. Do not pick one best set of values and then trust it. With few data this can make the result far too
   confident: regions that should contain the truth 90% of the time contained it 7% of the time.
3. **Average over all plausible values instead.** Then it is not necessary to know the measurement noise. Knowing it
   still helps, and even a rough range gives most of the benefit.
4. With an *estimated* gradient, the warning light $\eta$ of the gradient study becomes a curve: it depends on
   how smooth the bias is. If the bias is smooth, some constraints are mostly error.
5. So average only over the values where the gradient can be trusted, $\eta \le 1$. With 8 parameters and
   160 runs this kept the damage at 4 to 5%, where using the *true* values gave up to 72%.

**How to read this file.** Part I builds the intuition, with few formulas. Part II gives the math behind it,
section by section. You should know roughly what a Gaussian process (GP) is. What the gradient does in a calibration,
and what $\eta$ is, is explained in [gradient_study.md](../gradient_study/gradient_study.md), sections 1 to 5.

The figures and all the numbers, unless noted, come from running the study (about two and a half minutes):

```
uv run --group examples python examples/studies/bias_hyperparameter_estimation/bias_hyperparameter_estimation.py
```

---

# Part I. The intuition

## 1. Three numbers that nobody gives you

We explain the measurements $Y$ with three ingredients:

$$
Y = \underbrace{f(X, t)}_{\text{computer model}} + \underbrace{z(X)}_{\text{bias}} + \text{noise}.
$$

For one candidate $t$, the model part is known. What is left over, the **residual**, must be shared between the bias
and the noise. Three numbers decide how, the **hyperparameters**:

| hyperparameter | question it answers |
|---|---|
| sd of the bias | how large is the bias, typically? |
| lengthscale of the bias | how quickly does it change with $x$? Short is rough, long is smooth |
| sd of the noise | how much do the measurements scatter? |

There are also two kinds of prior for the bias. In the older approach of Kennedy & O'Hagan (KOH) the bias can be any
curve. In Plumlee's **orthogonal** approach, the bias must not look like the effect of a parameter: it must be
orthogonal to the gradients of the model.

To know whether an estimate is right we need to know the truth. So here the bias is *drawn* from the orthogonal prior,
with hyperparameters of our choice: usually sd 0.3, lengthscale 0.1 and noise 0.1. Steps 1 and 2 use 2 parameters and
the exact gradient, to look at one difficulty at a time.

## 2. How can data tell us?

Here is the same set of residuals, explained in three ways.

![Three explanations of the same residuals](figures/step1a_three_explanations.png)

- **Left:** it is all noise. This wastes the obvious pattern in the data.
- **Right:** the bias can do anything. It passes near every point, but such a bias could have passed near *any* points,
  so it predicted nothing.
- **Centre:** a bias that is just flexible enough.

The **likelihood** scores exactly this trade: how probable were these data, according to this explanation? It rewards a
good fit, and punishes an explanation that would have fitted anything else as well. The centre wins by more than 20 units,
and a difference of 5 is already strong evidence.

## 3. What the data can teach us, and what they cannot

We repeated this for 200 data sets, at the true $t$ (orthogonal prior). The table shows the range that contains the middle
80% of the estimates:

| measurements | sd of the bias (true 0.3) | lengthscale (true 0.1) | sd of the noise (true 0.1) |
|---|---|---|---|
| 9 | 0.16 to 0.43 | 0.06 to 0.34 | 0.01 to 0.16 |
| 17 | 0.17 to 0.43 | 0.06 to 0.23 | 0.04 to 0.13 |
| 33 | 0.17 to 0.43 | 0.07 to 0.15 | 0.07 to 0.12 |
| 65 | 0.17 to 0.42 | 0.07 to 0.14 | 0.08 to 0.11 |

![Estimates against the number of measurements](figures/step1c_recovery.png)

- **The noise is the easy one.** Every measurement brings its own fresh piece of noise, so more measurements help.
- **The size of the bias never gets better.** There is only *one* bias curve, and with this lengthscale it contains about 4
  independent wiggles. Measuring them more densely shows the same 4 wiggles more sharply. It is like estimating how
  much people differ in height from 4 people: a better ruler does not help.

With 9 measurements the best estimate can be anywhere, and even "there is no bias" is acceptable. A single best estimate
does not warn you about that. The map of all acceptable values does (left panel).

![Which hyperparameters explain the data almost as well as the best](figures/step1b_likelihood_maps.png)

## 4. When $t$ is wrong, who takes the blame?

A calibration has to judge many candidates $t$, most of them wrong. A wrong $t$ leaves a misfit, and something has to
explain it. If we estimate the hyperparameters again for each $t$, they will.

![Who takes the blame for a wrong t](figures/step1d_wrong_t.png)

- **KOH: the bias takes the blame.** With $t_1$ wrong by 0.5, the estimated bias grows from 0.24 to 0.77. The fit stays good, so the
  data hardly object.
- **Orthogonal: the noise takes the blame.** The bias is not allowed to look like the effect of a parameter, so it cannot absorb
  the misfit. The only thing left is noise, which grows from 0.10 to 0.74.

In both cases the wrong $t$ has found an excuse, and the evidence against it becomes weaker (right panel; the scale is
logarithmic). For the orthogonal prior and an error of 0.5 it falls from 787 to 57 units. Close to the true $t$, where it
matters for the posterior, little changes.

The orthogonal prior keeps its advantage: 57 units is still overwhelming evidence, while KOH has 7.

## 5. Which values to use for many candidates?

We compared three ways to judge the candidates without knowing the hyperparameters:

| way | idea |
|---|---|
| refit at each $t$ | every candidate gets the values that suit it best |
| one shared estimate | find the best candidate and its values, then judge everyone with those |
| average | every set of values has a say, in proportion to how well it explains the data |

The second one is what many packages do. Here is why it is dangerous:

![Posterior for one data set](figures/step2a_one_data_set.png)

With 9 measurements, a bias passing through every point with almost *no noise* is the best single explanation. Taken as
certain, it says that $t$ is known very precisely (orange, left). The estimate is not absurd. The mistake is to forget that
other explanations are nearly as good.

To test this we count, over 100 data sets, how often the true parameters are inside the region that should contain them 90%
of the time. An honest method scores about 0.90; anything from 0.84 to 0.96 can be chance. With unknown noise
and the orthogonal prior:

| data | refit at each $t$ | one shared estimate | average |
|---|---|---|---|
| 33 measurements | 0.87 | 0.75 | 0.86 |
| 9 measurements | 0.98 | **0.07** | 1.00 |
| 17 measurements, rough bias | 1.00 | **0.14** | 1.00 |
| 17 measurements, smooth bias | 0.89 | 0.59 | 0.90 |

![Honesty and width of the posteriors](figures/step2b_honesty.png)

**The best $t$ is practically the same for all three. What changes is how sure we are about it.** Averaging is honest or too
cautious here, and never much too sure. It is our default.

## 6. Do we have to measure the noise?

**No, if we average. Yes, if we insist on one shared estimate.** The same test with the noise known repairs the shared
estimate (0.85 to 0.91). Averaging did not need the repair.

Knowing the noise is still useful. In the two hard cases (9 measurements, or a rough bias) the averaged posterior is about twice
as wide when the noise is unknown:

| average, width of the posterior | 33 meas. | 9 meas. | 17 meas., rough | 17 meas., smooth |
|---|---|---|---|---|
| noise unknown | 0.012 | 0.053 | 0.046 | 0.018 |
| noise known within a factor 2 | 0.012 | 0.036 | 0.027 | 0.018 |
| noise known | 0.012 | 0.031 | 0.021 | 0.016 |

Two practical points:

- **A rough idea is enough** for most of the benefit. "Between 0.05 and 0.2" does nearly as well as "0.1".
- **A wrong value that is trusted does harm.** Take the noise to be half of what it is. With 33 measurements every method is
  then too sure of itself: the 0.90 falls to 0.53. If in doubt, give a range.

With 33 measurements we also tried 4 and 8 parameters, averaging in each case. Not knowing the noise costs at most 5 points: 0.78 to
0.82 instead of 0.80 to 0.87. Even the true hyperparameters score only 0.80 to 0.88 on these data sets, so most of the distance to 0.90
does not come from the unknown noise. *(60 data sets for each case, a separate check.)*

## 7. What a BO would see

![J across the whole box](figures/step2c_across_the_box.png)

Averaging leaves the top of $J(t)$ where it is, and makes the flanks much less steep: at the edge of the box $J$ is lower by tens,
not by more than a thousand. The reason is section 4, where bad candidates get an excuse. Here that is welcome. In the
gradient study we had to compress $J$ by hand, because the search could not handle such depths.

## 8. With an estimated gradient, $\eta$ becomes a curve

From here on the gradient is estimated by a GP fitted to the model runs, as it would be in practice.

The gradient study introduced $\eta$: the error of an orthogonality constraint, divided by the size of the faintest one. Well below 1, the
constraints are the ones we wanted. Above 1, at least one of them is mostly error.

Which hyperparameters does $\eta$ depend on? Only the lengthscale. A larger bias makes the constraint and its error larger by the
same factor, and the noise plays no role. But the lengthscale matters enormously:

![Eta against the lengthscale](figures/step3a_eta_curves.png)

*Top row.* From a rough bias (left end) to a smooth one (right end), $\eta$ grows by a factor of a thousand or more. With 8
parameters and 160 runs it crosses 1 at a lengthscale of about 0.11. The GP's own estimate (solid) is far too optimistic for smooth
biases, but it crosses 1 in the right place, and that is all we need.

*Bottom row.* How plausible each lengthscale is, given the data. In the right panel the bias is smooth. With the exact gradient
(black) the data say so. With the estimated one (green) the probability moves to rougher biases. For a smooth
bias the constraints are mostly error, they explain the data badly, and the likelihood notices.

So averaging has a built-in protection. It is only partial, as the next section shows.

## 9. Do not average over what you cannot trust

The remedy is simple: **leave out the lengthscales where $\eta > 1$**, and average over the others.

We measure the damage as **misplaced probability**: the share of the posterior that ends up in a different place than with the
exact gradient. 0% means identical and 100% means no overlap. The median of 40 data sets, with the worst one in brackets:

| parameters, runs | true lengthscale | true values given | average over all | average where $\eta \le 1$ |
|---|---|---|---|---|
| 8, 160 | 0.1 | 1% (6%) | 7% (34%) | 4% (15%) |
| 8, 160 | 0.2 | 72% (100%) | 14% (50%) | **5% (17%)** |
| 8, 60 | 0.1 | 12% (97%) | 15% (57%) | 14% (57%) |
| 4, 20 | 0.2 | 6% (65%) | 6% (61%) | 6% (50%) |

*(Every constraint imposed. The script does the same with 12 data sets, to save time. Those are too few for stable medians, so this
table comes from a separate run.)*

![What the gradient error costs](figures/step3b_bias_from_prior.png)

The second row is the surprise. **Knowing the true hyperparameters is the worst option**: they say that the bias is smooth, and we are
then forced to use constraints that are mostly error. It is better to pretend that the bias is a little rougher than it is, and
use constraints we can compute.

That is a deliberate choice, not a result of probability theory. We give up a little of what the data say about the bias, in exchange for
a gradient we can trust.

The last two rows show the limit: with few runs, none of this helps. The gradient needs more runs.

**The soft constraint** imposes each constraint only as well as the GP knows it. In these four cases it is as good or better: 1 to 3% with
160 runs. The next section shows why it is still not our choice.

## 10. Redundant parameters

Now the toy of the gradient study: 8 parameters, and one fixed bias curve that is not a draw from any prior. The hyperparameters are
averaged. Median misplaced probability, 160 runs:

| parameters | impose all | soft constraint | drop redundant directions | drop, and average where $\eta \le 1$ |
|---|---|---|---|---|
| independent | 3% | 4% | 3% | 3% |
| pair with $\rho = 0.95$ | 6% | 20% | 6% | 5% |
| hidden triple | 91% | 51% | 21% | 20% |

![Misplaced probability with redundant parameters](figures/step3c_redundant.png)

- **Redundant directions must still be found and dropped.** Averaging does not replace that step.
- **The soft constraint is no longer good.** Averaging makes it worse than it was with a fixed lengthscale (27% for the triple). We have
  not studied why.
- Restricting the average changes nothing here, because in this toy the data already prefer lengthscales with a small $\eta$.

**A correction to the gradient study.** This toy was studied there with two lengthscales chosen by hand, 0.05 and 0.1. The data prefer 0.052,
and reject 0.1 by about 16 units. So part of the damage reported there for a "smooth" bias came from assuming
the wrong smoothness: with independent parameters and 160 runs it is 10% with 0.1 fixed, and 3% with averaging. That document is corrected.

## 11. The warning light, revisited

With an unknown lengthscale, $\eta$ is no longer one number to look at. The natural replacement is the **untrusted share**: the total
probability of the lengthscales with $\eta > 1$. In words, how much of the answer rests on constraints that we do not really know.

![The untrusted share as a warning light](figures/step3d_warning_light.png)

- **With 160 runs it works.** Where the share is above one half, the damage without any remedy is two to three times larger
  (16 to 20% against 6 to 8%, medians of the 40 data sets of section 9).
- **With few runs it says almost nothing.** The gradient can be wrong in ways that the GP does not suspect. A small share is then no
  reassurance.

## 12. What to take away

**In practice:**

1. Never fix the size or the smoothness of the bias by hand. A wrong value can
   multiply the damage of an imperfect gradient (section 10).
2. Average over the hyperparameters. Do not plug in one best estimate, least of all with few data.
3. If you know something about the noise, give it as a range. If you do not, averaging still works.
4. State the ranges you allow. With few data the width of the answer depends on them.
5. With an estimated gradient: drop the redundant directions, impose the other constraints, and average only over the lengthscales with
   $\eta \le 1$.
6. Look at the untrusted share, but believe it only when there are many runs per parameter (it worked with 20, and not with 5 to 8).

**What we have not shown.** These are toy problems, and some choices make them easier than reality:

- In sections 2 to 9 the bias really is a draw from a GP of the kind we assume. A real bias is not. Section 10 has a bias of another
  kind, but only one.
- The runs for the gradient were placed around the true parameters. We have not yet estimated the hyperparameters inside a full BO
  loop, which starts from nothing.
- The model output is exact. Only its gradient is estimated.
- With 4 or 8 parameters, lengthscales above 0.3 were left out, because the arithmetic is not reliable there (section H).
- The redundant cases use 3 sets of runs each. Trust the large differences only.
- We did not try dropping the redundant directions *and* softening the other constraints. After section 9 that is an obvious candidate.

**What comes next.** Averaging over the hyperparameters inside the full BO loop.

---

# Part II. The math

## A. Notation and the likelihood

| symbol | meaning |
|---|---|
| $\mathbf e_t = \mathbf Y - f(X,t)$ | residual at candidate $t$, with $n$ entries |
| $\psi = (\sigma, l, s)$ | hyperparameters: sd of the bias, its lengthscale, sd of the noise |
| $\mathbf R(l)$ | KOH correlation of the bias between the measurement points: the kernel with $\sigma = 1$ |
| $\mathbf C(l,t)$ | the same for the prior in use, KOH or orthogonal |
| $\mathbf G$, $\mathbf W$, $\Xi$ | gradient curves as columns, weights of the inner product, and its grid of points |
| $\mathbf h$, $\mathbf H$ | covariances of the constraints, see the gradient study, section A |

With the bias averaged out, the data at $t$ are Gaussian:

$$
\log p(\mathbf Y\mid t,\psi) = -\tfrac12\,\mathbf e_t^\top\mathbf K^{-1}\mathbf e_t - \tfrac12\log\lvert\mathbf K\rvert - \tfrac n2\log 2\pi,
\qquad \mathbf K = \sigma^2\,\mathbf C(l,t) + s^2\,\mathbf I .
$$

The first term is the misfit: it is small when $\mathbf K$ allows residuals like $\mathbf e_t$. The second is the price of flexibility: it grows
when $\mathbf K$ allows many other residuals too. This is the trade of section 2.

For the two priors,

$$
\text{KOH:}\quad \mathbf C = \mathbf R(l),
\qquad
\text{orthogonal:}\quad \mathbf C = \mathbf R(l) - \mathbf h^\top\mathbf P\,\mathbf h ,
$$

where $\mathbf P = \mathbf H^{-1}$ if every constraint is imposed, and another matrix for the other remedies. The orthogonal $\mathbf C$ depends on $t$
through the gradients. Neither depends on $\sigma$ or $s$: replacing $r$ by $\sigma^2 r$ multiplies $\mathbf h$ and $\mathbf H$ by $\sigma^2$, and
$\mathbf h^\top\mathbf H^{-1}\mathbf h$ by $\sigma^2$.

## B. One decomposition for all the sds

Averaging needs the likelihood at thousands of $\psi$ for every $t$. This is cheap, because $\mathbf C$ contains neither $\sigma$ nor $s$. Write
$\mathbf C = \mathbf Q\,\mathrm{diag}(d_1,\dots,d_n)\,\mathbf Q^\top$ once, and let $\mathbf u = \mathbf Q^\top\mathbf e_t$. Then

$$
\log p(\mathbf Y\mid t,\psi) = -\tfrac12\sum_{i=1}^n\left[\frac{u_i^2}{\sigma^2 d_i + s^2} + \log\big(2\pi(\sigma^2 d_i + s^2)\big)\right] .
$$

The whole grid costs one decomposition per lengthscale, and no model run.

The formula also shows what the data see. Each $u_i$ is one independent observation, with variance $\sigma^2 d_i + s^2$. Where $d_i$ is large it tells
us about the bias, and where $d_i \approx 0$ about the noise.

## C. Why the noise is easy and the size of the bias is not

*(Section 3.)* Suppose $m$ of the $d_i$ are large and the other $n-m$ are practically zero. An sd estimated from $k$ independent Gaussian values has a
relative error of about $1/\sqrt{2k}$. So

$$
\frac{\text{error of } s}{s} \approx \frac{1}{\sqrt{2(n-m)}},
\qquad
\frac{\text{error of } \sigma}{\sigma} \approx \frac{1}{\sqrt{2m}} .
$$

The first shrinks when we measure more. The second does not, because $m$ is a property of the curve. We can count it with

$$
m = \frac{\big(\sum_i d_i\big)^2}{\sum_i d_i^2} ,
$$

which gives $m$ when $m$ of the $d_i$ are equal and the rest are zero. For the toy with 2 parameters:

| lengthscale | $m$ with 9 measurements | with 33 | with 65 |
|---|---|---|---|
| 0.03 | 8.5 | 18.0 | 17.7 |
| 0.1 | 4.8 | 4.4 | 4.3 |
| 0.2 | 2.4 | 2.3 | 2.2 |
| 0.4 | 1.3 | 1.2 | 1.2 |

*Check.* For $l = 0.1$, $1/\sqrt{2\times4.4} = 34\%$. The middle 80% of a bell curve is $\pm1.28$ times its sd, so we expect estimates from 0.17 to
0.43. Step 1 finds 0.17 to 0.43. *(The table and this check were computed separately for this document, as were the two checks in sections
D and F.)*

## D. Where the misfit of a wrong $t$ goes

*(Section 4.)* Near $\theta$ a wrong $t$ adds $\mathbf G\,(\theta - t)$ to the residual: a mix of the gradient curves.

**KOH.** $\mathbf R$ allows such shapes, since they are curves like any other. A larger $\sigma$ makes them likely, and the price is only the logarithm
$\tfrac12\log\lvert\mathbf K\rvert$.

**Orthogonal.** The prior variance along the gradients is zero, whatever $\sigma$ is. (Exactly so when the constraints are imposed at the
measurement points, otherwise nearly.) Along those directions $\mathbf K$ is just $s^2$, so the misfit is charged to the noise:

$$
\text{loss at a fixed } s = \frac{\lVert\mathbf G(\theta-t)\rVert^2}{2s^2} .
$$

If $s$ may be refitted, it grows until it explains the misfit. For $n$ values that are only noise, the loss with the best $s$ becomes

$$
\text{loss with } s \text{ refitted} \approx \frac n2\log\Big(1 + \frac{2\,\text{loss at fixed } s}{n}\Big) .
$$

A quadratic has turned into a logarithm. That is why the flanks of $J$ are so much less steep in section 7.

*Check*, for the orthogonal prior and 33 measurements:

| error in $t_1$ | loss, true $\psi$ | loss, $\psi$ refitted | formula |
|---|---|---|---|
| 0.02 | 1.2 | 1.4 | 1.2 |
| 0.05 | 9.5 | 6.9 | 7.5 |
| 0.1 | 37.8 | 17.5 | 19.7 |
| 0.2 | 152.5 | 32.8 | 38.4 |
| 0.5 | 787.4 | 56.6 | 64.1 |

Near the truth the two columns agree, because $\log(1+a) \approx a$ for small $a$. The formula is a little too high far away. It ignores that
$\sigma$ and $l$ adapt too.

## E. The three treatments

*(Section 5.)*

$$
\begin{aligned}
\textbf{refit at each } t:\quad & J(t) = \max_\psi\ \log p(\mathbf Y\mid t,\psi) \\
\textbf{one shared estimate}:\quad & J(t) = \log p(\mathbf Y\mid t,\hat\psi), \qquad (\hat t,\hat\psi) = \arg\max_{t,\psi}\ p(\mathbf Y\mid t,\psi) \\
\textbf{average}:\quad & J(t) = \log\int p(\mathbf Y\mid t,\psi)\,\pi(\psi)\,d\psi
\end{aligned}
$$

Only the third is what probability theory asks for. It is the exact posterior of $t$, given the prior $\pi(\psi)$. The first two act as if one
$\psi$ were certain.

**The prior** is flat in $(\log\sigma, \log l, \log s)$ inside a box: every order of magnitude is equally likely, within stated limits. The limits are
part of the answer. Without them the integral does not converge: as $\sigma \to 0$, for example, the likelihood tends to the value of "no
bias", which is not zero, over an infinite range of $\log\sigma$.

**The integral** is a sum over a grid with the formula of section B, using the trapezoidal rule (end points count half). Known noise is a grid with one value of $s$,
and "within a factor 2" is a shorter range. Neither needs new code.

## F. Why the noise decides how sure we are

*(Sections 5 and 6.)* For the orthogonal prior, only the noise blurs the directions of the gradients (section D). For parameters whose gradients are
uncorrelated, the posterior sd is therefore

$$
\mathrm{sd}(t_k) \approx \frac{s}{\sqrt n\,\lVert g_k\rVert} ,
$$

where $\lVert g_k\rVert$ is the root mean square of the gradient curve, 1.5 in the toy. The bias does not appear at all.

*Check.* With the true $\psi$, step 2 finds:

| measurements | formula | posterior sd |
|---|---|---|
| 33 | 0.012 | 0.012 |
| 17, smooth bias | 0.016 | 0.016 |
| 17, rough bias | 0.016 | 0.019 |
| 9 | 0.022 | 0.023 |

This explains three results at once:

- **The shared estimate** is overconfident exactly when the noise is underestimated. If the best $\hat s$ is 10 times too small, the posterior is 10
  times too narrow. That happens when a bias can pass through all the points, which needs few points or a rough bias: $m \approx n$ in section C, so
  that nothing is left to measure the noise.
- **Trusting half of the true noise** halves the width, whichever treatment we use.
- **Averaging** mixes narrow posteriors (small $s$) with wide ones (large $s$), so the width it reports includes our doubt about $s$.

For KOH this formula does not hold. Its bias blurs the gradient directions too, so its posterior is several times wider, and it depends less on $s$.

## G. $\eta$ depends on the lengthscale only

*(Section 8.)* Let $\boldsymbol\Delta$ be the error of the gradient, and let $\mathbf R_\Xi(l)$ be the correlation of the bias on the grid $\Xi$. The
constraints and their error have the prior variances

$$
\mathbf H = \sigma^2\,\mathbf G^\top\mathbf W\mathbf R_\Xi(l)\mathbf W\mathbf G,
\qquad
\mathbf D = \sigma^2\,\mathbb E\big[\boldsymbol\Delta^\top\mathbf W\mathbf R_\Xi(l)\mathbf W\boldsymbol\Delta\big],
\qquad
\eta^2(l) = \lambda_{\max}\big(\mathbf H^{-1}\mathbf D\big) .
$$

$\sigma^2$ cancels, and $s$ never appears. In $l$, both matrices are blurred by $\mathbf R_\Xi(l)$, but not equally. The gradient of a fast wave is almost
erased by a smooth kernel, while its error also contains slow shapes, which survive. So $\eta$ explodes as $l$ grows.

**Restricted average.** Let $\hat t$ be the best candidate so far. We keep

$$
\mathcal L = \lbrace\, l : \eta(l) \le 1 \text{ at } \hat t \,\rbrace,
\qquad
J(t) = \log\int_{l\in\mathcal L} p(\mathbf Y\mid t,\psi)\,\pi(\psi)\,d\psi .
$$

The set is chosen once, at $\hat t$, and is the same for every candidate. If it changed with $t$, the values of $J$ would not be comparable. If no
lengthscale passes, the one with the smallest $\eta$ is kept. The limit 1 means "error as large as the constraint". It is a choice, not a
result.

**Untrusted share.** With $p(l\mid\mathbf Y,\hat t)$ the posterior of the lengthscale, after averaging over $\sigma$ and $s$,

$$
\text{untrusted share} = \sum_{l\,:\,\eta(l) > 1} p(l\mid\mathbf Y,\hat t) .
$$

## H. How the results are scored, and a numerical limit

**Honesty** (section 5). For each data set we take the mean $\bar t$ and covariance $\mathbf S$ of the posterior, and check whether

$$
(\theta-\bar t)^\top\mathbf S^{-1}(\theta-\bar t) < \chi^2_{p,\,0.90} .
$$

With 100 data sets the share of "yes" has a standard error of 0.03, hence the range from 0.84 to 0.96. The averaged method need not score exactly
0.90: that is guaranteed only when the true $\psi$ is itself drawn from $\pi(\psi)$, and here it is fixed.

**Damage** (sections 9 and 10). The misplaced probability is the total variation distance of the gradient study, section E. The reference is the posterior with
the exact gradient and the *same* treatment of the hyperparameters, so it measures the error of the gradient alone. For the restricted average the reference is the
unrestricted one, so what the restriction itself costs is included.

**Running out of digits.** For 8 parameters and a smooth bias, $\mathbf H$ is so close to singular that ordinary arithmetic fails. Compared with a
calculation in 60 digits, the error of $\mathbf C$ is about $2\times10^{-4}$ at $l = 0.3$, and already 0.02 at $l = 0.4$. This is why the range stops at 0.3 with many
parameters. It costs little, because $\eta$ is above 1 there anyway.

---

# Where things are in the code

| idea | file | step and figures |
|---|---|---|
| likelihood, its grid, the best $\psi$: `BiasLikelihood`, `LikelihoodAtT`, `MaximumLikelihood` | [bias_likelihood.py](bias_likelihood.py) | [step 1](step1_what_data_say.py): 1a to 1d |
| ranges, known or rough noise: `HyperparameterRange` | same | all |
| data with a known bias: `BiasToy` | [bias_toy.py](bias_toy.py) | all |
| `RefitAtEachT`, `SharedEstimate`, `AverageOver` | [hyperparameter_treatment.py](hyperparameter_treatment.py) | [step 2](step2_many_t.py): 2a to 2c |
| $\eta(l)$, trusted lengthscales, untrusted share: `TrustReport` | [gradient_trust.py](gradient_trust.py) | [step 3](step3_estimated_gradient.py): 3a to 3d |
| checks, including the 60-digit one | [test_bias_likelihood.py](test_bias_likelihood.py), [test_hyperparameter_treatment.py](test_hyperparameter_treatment.py), [test_gradient_trust.py](test_gradient_trust.py) | |

Every treatment answers the same call, `treatment.log_evidence(candidates)`, and returns $J$ at each candidate. The calibration never knows which one it is
using, so you can plug in your own. With an estimated gradient, the recommended choice takes two lines:

```python
report = TrustReport.of(likelihood_at_best_t, prior)
J = AverageOver(prior, keep=report.trusted).log_evidence(candidates)
```
