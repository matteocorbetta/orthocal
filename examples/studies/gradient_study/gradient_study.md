# Orthogonal calibration when nobody gives you the gradient

*What we learned in `examples/studies/gradient_study/`, steps 1 to 9.*

**The question.** Plumlee's orthogonal calibration needs the gradient of the computer model with
respect to its parameters. An expensive simulator does not provide one. Can we estimate it,
what does it cost, and what goes wrong when the estimate is imperfect?

**The short answer.**

1. Yes, we can estimate it. The best source is a GP fitted to the model runs that Bayesian
   optimisation (BO) makes anyway, so the gradient costs no extra runs.
2. A small gradient error is usually harmless. It hurts where the model fits badly, and when some
   of the orthogonality constraints are very faint.
3. It gets harder with more parameters: a handful of runs is enough for 1, but it takes about a
   hundred for 8.
4. Redundant parameters can be detected without an exact gradient, using the same GP and a few
   extra model runs.
5. The best remedy we found is to drop only the directions detected that way. The standard cures for
   a nearly singular matrix can do more harm than good.
6. Taking a redundant direction out of the coordinates as well makes the same model runs worth more, if
   the direction is known well. In a full BO loop with 4 parameters it did not pay.
7. The whole loop works from scratch, without knowing where the optimum is. With 4 parameters and 60 runs
   it gets close to the posterior of the exact gradient, and $\eta$ tells when not to trust it. What
   limits it then is no longer the gradient, but how few runs a BO makes near the optimum.

> **Corrected after the next study.** Sections 5 to 8 compare a "rough" and a "smooth" bias prior (lengthscales
> 0.05 and 0.1), both chosen by hand. [The next study](../bias_hyperparameter_estimation/bias_hyperparameter_estimation.md)
> estimates the lengthscale instead. In the toy with 8 parameters the data favour about 0.05 and clearly
> reject 0.1. So the mechanism described here is right, but the damage reported for the smooth prior is
> exaggerated, and one conclusion ("faint does not mean useless") was wrong. The text below is corrected. The
> figures and their numbers are the original ones.

**How to read this file.** Part I builds the intuition, with few formulas. Part II gives the
math behind it, section by section. You should know roughly what a Gaussian process (GP) is. The
orthogonality condition itself is explained in
[orthogonality_condition.md](../unified_formulation/orthogonality_condition.md).

The figures and all the numbers, unless noted, come from running the study (about three minutes):

```
uv run --group examples python examples/studies/gradient_study/gradient_study.py
```

---

# Part I. The intuition

## 1. Why calibration needs a gradient

We have measurements $Y$ of a real system and a computer model $f(x, t)$, where $x$ is an input we
control and $t$ is a parameter we want to calibrate. The model is not perfect. Even with the best
parameter $\theta$ there is something left over, the **bias**:

$$
\text{reality}(x) = f(x, \theta) + \text{bias}(x).
$$

This creates an ambiguity. Suppose the model output is too low. Is the parameter wrong, or is
that the bias? If the bias is allowed to be any function, both explanations are equally good,
and the data cannot choose between them.

Plumlee's way out is a rule: **whatever the parameter could explain must not be called bias.**
To apply it we must know what the parameter *can* explain, that is, how the output curve changes
when we nudge $t$. That is the gradient:

$$
g(x) = \frac{\partial f(x, t)}{\partial t}.
$$

For one parameter, $g$ is a **curve over $x$**. It is the shape that gets added to the output when
$t$ increases a little. The rule says that the bias must contain none of that shape: it must be
*orthogonal* to $g$. With $p$ parameters there are $p$ such shapes, and the bias must be
orthogonal to all of them.

> **Two different gradients.** This is *not* the slope of the calibration objective $J(t)$, which
> an optimiser would use to climb. It is the sensitivity of the model *output*. We need it to
> build $J(t)$ in the first place.

### What happens if we skip it

The older approach of Kennedy & O'Hagan (KOH) uses no gradient and puts no such rule on the bias.
In our one-parameter example its posterior has about 84% of its probability in a different place
from Plumlee's. So a rough gradient has a lot of room to be better than no gradient at all.

"Misplaced probability" is our yardstick throughout. It is the share of probability you would
have to move to turn one posterior into the other: 0% means identical, 100% means no overlap.

## 2. Three ways to estimate the gradient

One model run means one value of $t$, and it returns the whole curve over $x$. So we count the
cost as the number of different $t$ we run.

**Nudge and compare (finite differences).** Run the model at $t$, run it again at $t + h$, and
divide the change by $h$. That is a *forward difference*. A *central difference* uses $t - h$ and
$t + h$ instead, and is more accurate.

The difficulty is the step $h$, which can be wrong in two ways:

- **Too large:** you measure the slope of a chord, not of the curve.
- **Too small:** the two outputs are almost equal, and their difference is mostly **solver noise**:
  the small erratic errors of any real code, due to tolerances or re-meshing. Dividing by a tiny
  $h$ magnifies that noise.

The result is the V shape below. The best step depends on the noise level, which you often do not
know.

![Error against step size](figures/step1c_step_size.png)

**Learn, then differentiate (GP emulator).** Fit a GP to the runs you already have. The GP is a
smooth formula that passes close to those runs, and a formula can be differentiated exactly.

There is no step to choose. Noise is averaged over all the runs, and there are **no extra runs**.
The price is that the GP needs enough runs before it can be trusted. With 6 runs in the figure
below it has not yet understood the curve, and with 10 it is nearly perfect.

![The GP learning the gradient](figures/step1b_emulator.png)

The GP also reports how unsure it is, which becomes essential in section 6. That error bar is too
optimistic when there are very few runs.

| gradient at 20 candidate values of $t$ | total model runs | gradient error |
|---|---|---|
| forward difference, 1% step | 40 | 5.6% |
| central difference, 1% step | 60 | 0.24% |
| GP, runs evenly spaced | 20 | 0.009% |
| GP, runs at random places | 20 | 0.27% |

*(1 parameter, no solver noise. The 20 runs are the ones the 20 candidates need in any case.)*

The last two rows carry a warning: **where** the runs are matters as much as how many there are.
The runs of a BO will not be evenly spaced.

## 3. When does a gradient error matter?

For each candidate $t$, take the **residual**: the measurements minus the model output. The
orthogonal rule splits it in two:

- The part **along the gradient** cannot be bias, so it must be measurement noise. If it is much
  larger than the noise, this $t$ is a bad candidate and is penalised heavily.
- **The rest** may be bias, and is penalised lightly.

A wrong gradient puts the dividing line in the wrong place. Two things follow.

**Only the direction counts.** Doubling the gradient does not change which shape is forbidden. An
error in its length is free, and an error in its direction is not.

**What matters is how much residual crosses the line.** If the direction is off by a small angle,
the amount that ends up on the wrong side, the **leak**, is at most

$$
\text{leak} = \lvert\text{residual}\rvert \times \sin(\text{angle error}).
$$

If the leak is far below the measurement noise, nobody can notice it.

Here are actual numbers from the one-parameter example, using the forward difference. The noise is
0.05.

| candidate | size of residual | angle error | leak | compared with the noise |
|---|---|---|---|---|
| $t = 0.023$, the best one | 0.385 | 0.09° | 0.0006 | about 80 times smaller: harmless |
| $t = 0.9$, a poor one | 1.474 | 7.8° | 0.20 | 4 times larger: harmful |

Both factors work in our favour near the best parameter here: the residual is smaller, and so is
the angle error. The second is specific to this model, but the first is general. **Near the
optimum the model fits as well as it can, so the gradient has less to spoil.** That is also where
the posterior has most of its probability.

![Leak against noise](figures/step2c_mechanism.png)

This is why the good estimates give nearly the right posterior: 0.3% misplaced for the central
difference, 0.1% for the GP with 10 runs, and 5.9% for the forward difference.

![Posteriors with good gradients](figures/step2a_good_gradients.png)

Two situations are more demanding:

- **More precise measurements.** With less noise, a smaller leak becomes visible.
- **A bias prior that tolerates large biases.** It leaves more probability on badly fitting
  candidates, where the leak is large. The forward difference then misplaces 24 to 28%.

## 4. More parameters

With $p$ parameters there are $p$ gradient curves. Together they span a **space** of forbidden
shapes: every mix of those curves. The error is now the angle between the exact space and the
estimated one: 0° is perfect, and 90° means that some forbidden shape is missed completely.

The two methods struggle in different ways.

**Finite differences become expensive.** They nudge one parameter at a time, at *every* candidate.
For 100 candidates and 8 parameters, that is 900 runs (forward) or 1700 (central), where the
candidates alone need 100. Their accuracy hardly depends on $p$.

**The GP becomes less accurate.** It has to learn the model over the whole parameter space, and
the same number of runs covers a larger space more thinly. The runs needed to get within 5° are:

| parameters | anywhere in the space | near the optimum |
|---|---|---|
| 1 | 5 | 5 |
| 2 | 9 | 7 |
| 4 | 44 | 24 |
| 8 | more than 320 | 81 |

The last column is the encouraging one. We do not need the gradient everywhere, only where the
posterior is. A BO concentrates its runs there by itself, which is just what the GP needs. (For
that column, half of the runs were placed near the optimum by hand, to imitate a BO.)

![Angle against runs, near the optimum](figures/step4b_near_optimum.png)

### Two kinds of damage

The *character* of the error matters too, because a BO has to climb $J(t)$:

- **Finite differences make $J$ jagged.** The solver noise changes from one $t$ to the next, so two
  neighbouring candidates are not comparable. The BO sees a noisy objective although the model is
  deterministic.
- **The GP keeps $J$ smooth but may shift it.** The BO works well, but may head for a slightly wrong
  answer. The shift shrinks as runs are added.

![The objective along a line](figures/step5b_objective.png)

## 5. The surprise: faint constraints

Going from 4 to 8 parameters, the angle error of the central difference barely changes (1.5° and
1.6°). Yet the misplaced probability jumps from about 5% to 70%. Dimension alone is not the reason.

**The reason is the smoothness we assume for the bias.** A smooth bias prior acts like a blur: it
passes slow shapes and almost erases fast ones. In this toy, parameter 8 moves a fast wave with 8
cycles. A smooth bias contains almost nothing of it, so "the bias must not contain this wave" is
nearly true before we even impose it. That constraint is **faint**.

You might expect a faint constraint to be harmless. It is not, for this reason:

1. The constraint is imposed *exactly*, however faint it is. It always removes one shape from the
   allowed biases.
2. To find that shape, the fast wave goes through the blur. Almost nothing survives.
3. A tiny gradient error is not a clean fast wave. It contains some slow shapes, and *those* pass
   through the blur untouched.
4. So after the blur, the error can be as large as the real thing, and the constraint removes the
   **wrong shape**: one that a real bias could well have.

It is like turning the volume up on a very quiet recording: you mostly hear the hiss.

We can see this directly. With the smoother prior, take the faintest mix of constraints and
compare the shape removed with the exact gradient to the one removed with the estimated gradient.
Their similarity is typically only 0.2, where 1 means identical. With a rougher prior it is 0.99,
for the same kind of gradient error.

Making the prior smoother, and changing nothing else, makes the damage explode:

| assumed smoothness of the bias (lengthscale) | angle error | misplaced probability | how well it explains the data |
|---|---|---|---|
| 0.03 (rough) | 1.6° | 6% | 4 units below the best |
| 0.05 | 1.6° | 6% | the best of these |
| 0.07 | 1.6° | 13% | 3 units below |
| 0.10 | 1.6° | 70% | 15 units below |
| 0.13 (smooth) | 1.6° | 95% | 36 units below |

*(8 parameters, central difference with a 1% step. Last column: log-likelihood at the best parameter, with the
exact gradient.)*

The last column was missing in the first version of this document, and it matters. The two worst rows assume a
bias much smoother than the one in the data. We come back to this below.

The number that does follow the damage is **η** (eta): the size of the error divided by the size of the
faintest constraint, both seen through the blur. Well below 1, the constraints are the ones we wanted.
Around 1 or above, at least one of them is mostly error.

![Error against the faintest constraint](figures/step5e_faint_constraints.png)

The right panel shows why this is easy to miss. Checked one parameter at a time, every constraint is
at least 6 times larger than its error. The trouble is in a *mix* of the two fastest waves, which is
fainter than either of them.

The GP suffers from this too, but more runs cure it. With 8 parameters, and half of the runs near the optimum:

| source of the gradient | lengthscale fixed at 0.10 | lengthscale learned from the data |
|---|---|---|
| none (KOH) | 99% | 94% |
| forward difference, 1% step | 83% | 17% |
| central difference, 1% step | 70% | 7% |
| GP, 80 runs | 30% | 8% |
| GP, 160 runs | 10% | 4% |
| GP, 320 runs | 5% | 1% |

### How much of this is real?

In the last column nobody chooses the lengthscale. Every value has a say, in proportion to how well it explains
the data. Most of the damage disappears, because the data give practically no weight to a lengthscale of 0.1
or more.

The bias of this toy is simply not that smooth. If a bias really *is*, the damage is real. In data sets
made with a lengthscale of 0.2, imposing every constraint with a GP gradient (160 runs) misplaces 72% (median),
even though the lengthscale used is the true one.
So the lesson of this section stands, with one addition: **do not choose the smoothness of the bias by hand.**
How to learn it, and what to do when the bias really is smooth, is the subject of
[the next study](../bias_hyperparameter_estimation/bias_hyperparameter_estimation.md).

### Can we delete a faint constraint?

It depends on whether the assumed smoothness is right. With the *exact* gradient, deleting the faintest mix of
constraints misplaces:

| the bias in the data | assumed lengthscale | misplaced |
|---|---|---|
| really has lengthscale 0.1 or 0.2 | the true one | 2% |
| really has lengthscale 0.05: nothing is very faint | the true one | 25% |
| this toy: rougher than assumed | 0.1 | 41% |

*(First two rows: median of 40 data sets.)*

Only the last row was in the first version, and we concluded from it that "faint does not mean useless". The
first row says otherwise. When the bias really is that smooth, the rule "the bias must not contain this wave"
is true whether we impose it or not, so leaving it out costs almost nothing. Imposing it *wrongly* is what
hurts. The 41% comes from assuming a smoothness that the data contradict.

## 6. Redundant parameters

### What redundant means

Two parameters are **collinear** when they do the same thing to the output. Raise one, lower the
other, and nothing changes. No data can tell them apart, so there is no point in searching over
both.

More generally, a **direction** in parameter space can be redundant: a recipe that changes several
parameters together and leaves the output where it was.

> Collinearity is about the *effects* of the parameters: the correlation $\rho$ between their
> gradient curves. It has nothing to do with whether the sampled values of $t$ are correlated.

### Why looking at pairs is not enough

The obvious check is to compute $\rho$ for every pair and drop one of the two when it is close to
1. Now suppose that parameter 3 does exactly what parameters 1 and 2 do together. It is
completely redundant, yet its correlation with either of them is only 0.71. No pair looks
suspicious.

So we ask a different question: *is there any direction along which the output does not move?* The
answer comes from the eigenvalues of the correlation matrix. Each one is the **effect** of a
direction: 1 for a typical parameter, 0 for a redundant direction.

![Correlations and eigenvalues](figures/step3b_collinearity_dial.png)

### Doing it with an estimated gradient

Here is the real-world difficulty. With an imperfect gradient the smallest effect is **never
exactly zero**, because the error has an effect of its own. If we measure 0.016, is that a weak
but real effect, or just error?

The GP knows how large its own error is, so we can split what we see:

$$
\text{effect} = \text{signal} + \text{noise},
$$

and give one of *three* answers:

- **redundant**: even counting the error, the effect is negligible;
- **active**: the signal clearly exceeds the error;
- **undecided**: the runs so far cannot tell.

"Undecided" is the important one. A method with only two answers would have to guess, and would
throw away good parameters whenever the GP is poor.

### The probe: ask the model directly

Proving that a direction is redundant takes the GP many runs. But the GP names the right
*suspect* much earlier, and a suspect is cheap to check. Move the parameters along it, run the
real model at both ends, and see whether the output changes. We do this at 3 places, for 6 runs in
total.

In the figure, moving $t_1$ alone changes the curve clearly. Moving along the suspect changes three
parameters, one of them across half of its range, and the output stays practically the same.

![Moving along the suspect direction](figures/step6b_suspect.png)

With 4 parameters, 60 runs and 6 probe runs:

| case | largest $\rho$ found | GP alone | effect seen by the probe | final answer |
|---|---|---|---|---|
| independent | 0.02 | active | 0.97 | active |
| pair with $\rho = 0.95$ | 0.94 | undecided | 0.051 | active |
| pair with $\rho = 0.999$ | 0.98 | undecided | 0.0015 | redundant |
| hidden triple | 0.72 | undecided | 0.0003 | redundant |

For the triple, the method also finds the recipe: $-0.70\,t_1 - 0.69\,t_2 + 1.00\,t_3$.

### Can we trust it?

With 8 parameters we repeated the test 96 times, with different cases, designs and numbers of
runs. No useful parameter was ever called redundant. From 80 runs, 10 per parameter, every answer
was right. With fewer runs it sometimes *missed* a redundancy. That is the safe mistake, because
nothing gets dropped, and repeating the check later corrects it.

![Reliability of the verdict](figures/step6c_trust.png)

### Two illnesses with the same symptom

Sections 5 and 6 describe two different problems. Both make the same matrix ($\mathbf H$ in Part II)
almost impossible to invert:

| | faint constraint (section 5) | redundant parameter (section 6) |
|---|---|---|
| cause | the bias prior is smooth | two or more parameters do the same thing |
| does the parameter matter? | yes | no |
| is dropping it right? | only if the bias really is that smooth | yes |

Looking at $\mathbf H$ cannot tell you which one you have. The diagnostic can, because it looks only
at the gradients and never at the bias prior.

![Two causes of a singular H](figures/step6d_two_causes.png)

## 7. What to do about it

Knowing that a constraint is redundant or faint, how should we act? We compared five options with 8
parameters, each with the rough prior (lengthscale 0.05, which the data accept) and with the smooth one (0.1, which
they reject):

| option | idea |
|---|---|
| impose all | do nothing special |
| drop by pairs | skip a parameter whose $\rho$ with another one is above 0.9 |
| cut eigenvalues of $\mathbf H$ | the textbook cure for a nearly singular matrix |
| soft constraint | impose each constraint only as well as the GP knows it |
| drop diagnosed directions | skip only what section 6 found redundant |

### Doing nothing is not an option

Along a redundant direction the model does not change, so $J$ must be perfectly flat. But with an
estimated gradient the constraint for that direction is *pure error*, and it is imposed exactly. The
result is a landscape of hills and valleys, more than 100 log units deep, that do not exist. A BO would
spend its budget on them. More runs do not remove them; they only move them.

![False hills along a redundant direction](figures/step7a_false_hills.png)

### Comparing the remedies

A first test needs no estimate at all. With the **exact** gradient there is no error to cure, so a good
remedy should change nothing (left). The second test uses a GP with 160 runs (right).

![The price of each remedy](figures/step7b_price.png)

- **Drop by pairs** misses the triple. At $\rho = 0.95$ it throws away a useful constraint and misplaces
  about 45%, even with the exact gradient.
- **Cutting eigenvalues of $\mathbf H$** works with a rough bias prior. With a smooth one it cuts the faint
  constraints as well, and misplaces 55% or more with the exact gradient. No tolerance works in both
  situations. Part of that is the wrong lengthscale: with the lengthscale learned from the data the cost is
  about 31%, and with data whose bias really is that smooth it is about 5%.
- **The soft constraint** has nothing to tune, and it does cure the false hills. In this comparison it was a
  disappointment, but the comparison was unfair to it. Softening a faint constraint goes halfway towards
  deleting it, which is harmful only when the assumed smoothness is wrong. When the bias comes from the
  prior and nothing is redundant, it is the *best* option (1 to 3% misplaced, 160 runs). It remains a poor one
  with redundant parameters.
- **Dropping the diagnosed directions** changes nothing when every parameter matters, and is among the best
  when one does not. It is our choice. It decides once, from what the *model* does, so it does not
  depend on the smoothness we assume for the bias.

It is not free. For the pair with $\rho = 0.999$ the dropped constraint was weak but real, and losing it
misplaces about 25%.

### Why the hidden triple is still poor

With the smooth prior and 160 runs, even the best options leave 64 to 79% misplaced for the triple. With the rough
one, which fits the data, dropping leaves 18%. That is much better, but not good. We dropped the right
constraint, so what is left?

The posterior is long and flat along the redundant direction, because nothing in the data limits it. It
therefore reaches far from the runs, to places where the GP has not learned the gradient. Near the best
parameter the remaining constraints are good ($\eta$ between 0.3 and 0.9, smooth prior). Where the posterior
actually lies they are not ($\eta$ between 2 and 4).

The lesson is that a redundant direction should leave the **search** too, not only the constraints. That
is the subject of section 8.

### A warning light

In a real problem the actual $\eta$ is unknown, but the GP can estimate it from its own error bar. The
estimate is usually within a factor of 2, and it is available at every step of a BO. A large value means: do
not trust this posterior yet, add runs. A small value is encouraging but no guarantee.

![Eta as a warning light](figures/step7e_warning_light.png)

## 8. Search in better coordinates

### Slide the redundant direction away

Suppose the output does not change when $t$ moves along $(-0.7, -0.7, 1)$. Then we may slide any point
along that direction, as far as we like, without changing anything the model says. So let us slide every
point until $t_3$ is back at its central value, 0. What $t_3$ was doing is now done by the other two:

$$
s_1 = t_1 + 0.7\,t_3, \qquad s_2 = t_2 + 0.7\,t_3 .
$$

Two numbers instead of three, still in the units of the original parameters.

The benefit is in the left panel below. Runs that looked far apart (black) can land close together
(green), because they differed mostly in a way that does not matter. **The runs we already have become
denser**, and no new run is needed.

![Two changes of coordinates](figures/step8a_coordinates.png)

This is better than fixing $t_3$ and forgetting it. In the figure some green points lie outside the
allowed box. With the redundant parameter fixed, those outputs would be out of reach. We keep them: when
the model has to be run there, we slide back to a point inside the box.

### What it brings

Everything is as in section 7: the same runs, the same diagnosis and the same remedy. Only the coordinates
of the emulator change. For the hidden triple:

| runs | rough prior: before → after | smooth prior: before → after |
|---|---|---|
| 40 | 79% → 20% | 96% → 61% |
| 80 | 29% → 9% | 80% → 32% |
| 160 | 18% → 2% | 79% → 11% |

This solves the problem that section 7 left open. When nothing is redundant, nothing changes. The column to trust
is the one for the rough prior; the data reject the other.

![Misplaced probability in each set of coordinates](figures/step8b_misplaced.png)

For the pair with $\rho = 0.999$ the gain is large with few runs. Then the result settles near 27% (rough
prior) or 40% (smooth prior), because there the direction we removed was weak but real.

### Whitening: make the rest round

After removing what is redundant, the remaining parameters can still be correlated. Then $J$ has a long
slanted **ridge** (centre panel of figure 8a): to stay on top you must change two parameters together. A GP
with one lengthscale per parameter describes stretching along the axes, but not along a slanted line.

**Whitening** rescales and mixes the parameters until every direction has the same effect. The ridge
becomes round (right panel).

It does *nothing* for the orthogonality constraints, which depend only on the space of the gradients
(section 4). It can only make the emulators' work easier. It does so when parameters are correlated but
not redundant. For the pair with $\rho = 0.95$, a rough prior and 80 runs, the misplaced probability drops
from 45% to 12%. With 160 runs the two are close, and in the other cases whitening changes little.

### The BO's own emulator

A BO also fits a GP to $J(t)$, to decide where to go next. That GP suffers from bad coordinates even more:

![Error of the emulator of J](figures/step8c_emulator_of_J.png)

The dotted line shows how much $J$ varies over the posterior. An emulator whose error is above that line
tells the BO nothing useful there. In the original parameters, the redundant cases never get below it. With
the direction removed they do, or come close, from 80 values on. Whitening halves the error for the
$\rho = 0.95$ pair with 160 values.

### The price

A BO package wants to search a box. After the change of coordinates the allowed region is a slanted shape,
and the box around it contains points that correspond to no allowed parameter. The search must reject
them. The share of the box that is usable, with 8 parameters:

| | redundant directions removed | removed and whitened |
|---|---|---|
| independent | 100% | 82% |
| pair, $\rho = 0.95$ | 100% | 15% |
| pair, $\rho = 0.999$ | 98% | 82% |
| hidden triple | 79% | 64% |

There is a way around it, used in the next section: let the BO search over $t$, in the original box, and let
only its GP work in $s$. Every point it proposes is then allowed.

Judged by this section alone, one should always remove what is redundant, and whiten only when parameters
are strongly correlated and runs are scarce. But here the runs sat near the optimum, and the output at a new
$t$ came from the model itself. The next section drops both comforts, and the first advice does not survive
unchanged.

## 9. The full loop

### How it works

Until now the runs were placed around the right answer. Now nobody knows where it is. We start with 12 runs
spread over the whole box, and then repeat:

1. fit the emulator of $f$ to all runs, which gives the gradient;
2. from time to time, look for redundant directions near the best run so far (the probe runs count
   towards the budget);
3. compute $J$ at **all** runs with the current gradient;
4. ask the BO package where to run next, and run the model there.

Step 3 is where this differs from an ordinary BO. $J$ is built from the gradient, and the gradient improves
with every run. So **the value of $J$ at an old run changes too**. In the right panel below, the same five runs
are revised by hundreds or thousands of units. Mixing old and new values would be like comparing prices in
different currencies. Computing them again is free, because we saved the output curves.

![One loop, run by run](figures/step9a_one_loop.png)

The BO package here is BoTorch. The loop only needs something that answers "given these values, where next?",
so another package can take its place. Two settings mattered:

- **Tell the GP that $J$ has no noise.** By default BoTorch estimates a noise level. It took the narrow peak of
  $J$ for noise, and the search got stuck.
- **Compress $J$.** Far from the optimum it is lower by thousands, near it only a few units matter. The GP is
  given a logarithmic version, with the same order and the same maximum.

### Finding a good run is the easy part

With 4 parameters and 60 runs, every treatment of the gradient finds a reasonably good run, even the one without
any gradient (top row). Ten loops for each are too few to rank them.

![Progress of the loops](figures/step9b_progress.png)

The bottom row is what we were after. It shows the $\eta$ that the GP expects, which needs no knowledge of the
truth:

- *Nothing redundant:* $\eta$ falls steadily, from about 1 to 0.01. The gradient becomes good enough by itself.
- *Hidden triple, every constraint imposed:* $\eta$ stays around 2 to 3, however many runs we add. The loop is telling us
  that something is wrong, and that more runs will not fix it.
- *Hidden triple, with the diagnosis:* the redundant direction is found in all 10 loops: in 8 of them at
  the first check (20 runs, plus 6 for the probe), in 2 at the second. Its constraint is dropped, and $\eta$
  falls to about 0.1 and keeps going down.

### What we conclude at the end

![The posterior after 60 runs](figures/step9c_posterior.png)

Misplaced probability after 60 runs, median of 10 loops. "Runs only" is what we could do in practice: the
output at a new $t$ also comes from the emulator.

| | independent, model output | independent, runs only | triple, model output | triple, runs only |
|---|---|---|---|---|
| no gradient (Kennedy & O'Hagan) | 95% | 95% | 91% | 91% |
| impose all | 3% | 4% | 83% | 83% |
| redundancies not imposed | same as above | same as above | 6% | 9% |
| redundancies also removed from the coordinates | same as above | same as above | 5% | 20% |
| exact gradient | 0% | 1% | 0% | 11% |

Three lessons:

1. **The orthogonal posterior can be had without an exact gradient, from a cold start.** With the diagnosis, the
   loop does about as well as with the exact gradient (9% against 11%, too close to tell apart).
2. **A good best run proves nothing about the posterior.** "Impose all" finds decent runs for the triple, and its
   posterior is almost entirely in the wrong place.
3. **Removing the direction from the coordinates did not pay here.** The posterior from the runs got worse in 8 of
   10 loops, and the search was no better. The direction is only *estimated*, from few runs. A small error in it
   hardly matters for the gradient. But the emulated output has to be right to a fraction of the measurement
   noise, and in the reduced coordinates the emulator cannot see what it is missing. With 8 parameters, where runs
   are scarcer, removing it did help, a little, in all 4 loops we tried (a separate check, not in the
   script).

### What limits us now

Look at the left panel of figure 9a again. After run 40 BoTorch considers the top of $J$ found, and goes to explore
the far corners. That is its job. But a posterior needs to know $J$ *all around* the optimum, and in a typical loop
only 4 runs of 60 are close to it.

So the last part of the budget would be better spent on runs drawn from the current posterior. A
first test (6 loops, not in the script) is promising. For the triple, with the direction removed, replacing the
last 20 of the 60 runs in this way took the misplaced probability from 28% to 15%, and the worst loop from 63% to 22%.

## 10. What to take away

**In practice, for an expensive model:**

1. Save the whole output curve of every BO run, and fit a GP to them. Use its gradient.
2. Do not trust that gradient below roughly 10 runs per parameter. The exact number depends on how
   wiggly your model is.
3. Prefer finite differences only when runs are cheap and parameters few. Then use the central one,
   with a step well above the solver noise.
4. Do not fix the smoothness of the bias by hand: average over it ([next study](../bias_hyperparameter_estimation/bias_hyperparameter_estimation.md)).
   If the data say that the bias is smooth and there are many parameters, the gradient must be much more
   accurate, or some constraints must be left out.
5. Look for redundant *directions*, not pairs, and confirm a suspect with a few real runs. Then drop
   that direction, and nothing else, from the constraints. Take it out of the coordinates too only if runs are
   very scarce for the number of parameters.
6. Watch the $\eta$ that the GP expects. If it is near 1 or above, do not trust the result. If more runs do not
   bring it down, look for a redundancy.
7. After every run, compute $J$ again at all the runs, with the new gradient.
8. Do not judge a calibration by its best run.
9. If parameters are strongly correlated but not redundant, whitening helps the emulators when runs are
   scarce.

**What we have not shown.** These are toy problems, and some choices make them easier than
reality:

- Both toys are smooth in $t$. A rougher model needs more runs.
- Up to section 8 the runs were placed around the true answer. Only section 9 starts from nothing, with 4
  parameters, one bias prior and 10 loops for each treatment.
- The posterior computed from the runs ignores the emulator's own uncertainty about the output.
- With several parameters, the scale and smoothness of the bias and the noise were fixed, not estimated, and we
  looked only at the posterior around the best parameter. The smooth prior turned out to be one that the data
  reject. The [next study](../bias_hyperparameter_estimation/bias_hyperparameter_estimation.md) estimates all three.
- Collinearity in the toy is the same everywhere. In a real model it may exist only in part of the
  parameter space.
- The wave toy flatters central differences: they get the direction of a sine wave's gradient right
  with any step, so solver noise is their only error.
- The remedies and the coordinates were compared for 8 parameters on one toy, with 3 sets of runs for each
  setting.
- The toy is kind to the removal of a direction: there, each remaining coordinate moves one wave only.
- In section 8 the emulator of $J$ was tested on values computed with the exact gradient, to look at one
  difficulty at a time.

**What comes next.** First, the numbers we fixed by hand:
[estimating the bias hyperparameters](../bias_hyperparameter_estimation/bias_hyperparameter_estimation.md). Then,
spending the last runs where the posterior is, instead of where a BO would look.

---

# Part II. The math

## A. Notation and starting point

| symbol | meaning |
|---|---|
| $t \in \Theta \subset \mathbb R^p$ | a candidate parameter vector; $\Theta$ is a box |
| $\theta$ | the best parameter: the minimiser of the loss |
| $g_k(x) = \partial f(x,t)/\partial t_k$ | gradient curve of parameter $k$ |
| $\langle a, b\rangle = \sum_j w_j\, a(\xi_j)\, b(\xi_j)$ | inner product of two curves; the $w_j$ are the weights of the measure $\mu$ |
| $\mathbf G \in \mathbb R^{n\times p}$, $\mathbf W = \mathrm{diag}(w)$ | gradient curves as columns; weights |
| $\hat{\mathbf G} = \mathbf G + \boldsymbol\Delta$ | estimated gradient and its error |
| $z$, with prior $\mathcal{GP}(0, r)$ | the bias, before orthogonality is imposed; the scale $\sigma^2$ is included in $r$ |
| $\mathbf R$ | the matrix of $r$ between the points $\xi_j$ |
| $v_\varepsilon$ | variance of the measurement noise |
| $\mathbf v \in \mathbb R^p$ | a direction in parameter space, or a mix of constraints |

The orthogonality condition is $\ell(z) = \mathbf 0$, where $\ell_k(z) = \langle g_k, z\rangle$. Before
conditioning, $\ell(z)$ is Gaussian with

$$
\mathbf h(x) = \mathrm{Cov}\big(\ell(z), z(x)\big) = \mathbf G^\top\mathbf W\, r(\Xi, x),
\qquad
\mathbf H = \mathrm{Var}\,\ell(z) = \mathbf G^\top\mathbf W\mathbf R\mathbf W\mathbf G .
$$

Conditioning the GP on $\ell(z) = \mathbf 0$ gives the orthogonal kernel

$$
r_t(x,x') = r(x,x') - \mathbf h(x)^\top\mathbf H^{-1}\mathbf h(x') .
$$

The derivation is in
[orthogonal_gp_regression.md](../unified_formulation/orthogonal_gp_regression.md), sections 4
and 5. The objective is the log posterior,

$$
J(t) = \log\pi(t) + \log\mathcal N\big(\mathbf Y;\ \mathbf f_t,\ \mathbf K_t\big),
\qquad \mathbf K_t = \mathbf R_t + v_\varepsilon\mathbf I ,
$$

where $\mathbf R_t$ is $r_t$ evaluated at the measurement points. **The gradient enters only through
$\mathbf R_t$.** In this study the output $\mathbf f_t$ is always the true model output, as in a BO
that runs the model at every candidate.

## B. Only the space of the gradients matters

*(Section 3: "only the direction counts".)*

Replace $\mathbf G$ by $\mathbf G\mathbf A$, with $\mathbf A$ any invertible $p\times p$ matrix. Then
$\mathbf h \to \mathbf A^\top\mathbf h$ and $\mathbf H \to \mathbf A^\top\mathbf H\mathbf A$, so

$$
\mathbf h^\top\mathbf A\,(\mathbf A^\top\mathbf H\mathbf A)^{-1}\mathbf A^\top\mathbf h
= \mathbf h^\top\mathbf H^{-1}\mathbf h .
$$

The kernel does not change. It depends on $\mathbf G$ only through $\mathrm{span}(g_1,\dots,g_p)$. For
$p = 1$ this says that the length of $g$ is irrelevant. It also means that changing units, or mixing
the parameters, leaves the answer the same.

**Measuring the error.** The right measure is therefore an angle between spaces. Take orthonormal
bases $\mathbf Q$ and $\hat{\mathbf Q}$ of the columns of $\mathbf W^{1/2}\mathbf G$ and
$\mathbf W^{1/2}\hat{\mathbf G}$. The largest angle $\alpha$ between the two spaces satisfies

$$
\sin\alpha = \big\lVert (\mathbf I - \mathbf Q\mathbf Q^\top)\,\hat{\mathbf Q}\big\rVert_2 .
$$

The matrix inside is the part of the estimated space that falls outside the exact one.

## C. Finite differences: the two errors

*(Section 2.)* Let $s$ be the sd of the solver noise, and let derivatives be taken along $t_k$. A Taylor
expansion gives

$$
\text{forward:}\quad \frac{f(t+h)-f(t)}{h} = f' + \underbrace{\frac h2 f''}_{\text{chord}} + \dots
\qquad \text{noise sd } \frac{\sqrt2\, s}{h},
$$

$$
\text{central:}\quad \frac{f(t+h)-f(t-h)}{2h} = f' + \underbrace{\frac{h^2}{6} f'''}_{\text{chord}} + \dots
\qquad \text{noise sd } \frac{s}{\sqrt2\, h}.
$$

One error grows with $h$ and the other shrinks, which gives the V shape. Balancing them:

| | best step | error at the best step |
|---|---|---|
| forward | $h \propto s^{1/2}$ | $\propto s^{1/2}$ |
| central | $h \propto s^{1/3}$ | $\propto s^{2/3}$ |

*Check.* From $s = 10^{-4}$ to $10^{-2}$ the noise grows 100 times. The theory predicts that the best
error grows 10 times (forward) and 22 times (central). Step 1 measures $1.53\% \to 15.35\%$, which is 10
times, and $0.18\% \to 4.15\%$, which is 23 times.

**Cost** for $N$ candidates, counting the run at $t$ itself: $N(p+1)$ runs for forward, $N(2p+1)$ for
central.

## D. The gradient of a GP emulator

*(Section 2.)* Rescale the parameters to $u \in [0,1]^p$. Each output $f(\xi_j, \cdot)$ gets a GP with
mean $m_j$, variance $s_j^2$ and the shared kernel

$$
k(u,u') = \exp\Big(-\tfrac12\sum_k \frac{(u_k-u'_k)^2}{l_k^2}\Big).
$$

From $N$ runs at $u_1,\dots,u_N$ the prediction is

$$
\hat f_j(u) = m_j + \sum_{i=1}^N \alpha_{ij}\, k(u, u_i),
\qquad \boldsymbol\alpha_j = \mathbf K^{-1}(\mathbf F_j - m_j\mathbf 1),
$$

where $\mathbf K$ includes a small nugget on its diagonal to absorb solver noise. Only $k$ depends on $u$,
so differentiating is immediate:

$$
\frac{\partial \hat f_j}{\partial u_k} = \sum_i \alpha_{ij}\,
\Big(-\frac{u_k - u_{ik}}{l_k^2}\Big)\, k(u,u_i).
$$

Dividing by the range of $t_k$ gives the derivative with respect to $t_k$. No new run is needed.

**Error bar.** The derivative of a GP is a GP. Let $\partial\mathbf k \in \mathbb R^{N\times p}$ hold the
derivatives of $k(u,u_i)$. The covariance between the $p$ slopes of output $j$ is $s_j^2\,\mathbf C(u)$,
with

$$
\mathbf C(u) = \underbrace{\mathrm{diag}(1/l_k^2)}_{\text{prior}}
- \underbrace{\partial\mathbf k^\top\,\mathbf K^{-1}\,\partial\mathbf k}_{\text{learned from the runs}} .
$$

The off-diagonal terms matter. The runs may determine $\text{slope}_1 + \text{slope}_2$ well and
leave $\text{slope}_1 - \text{slope}_2$ uncertain, which is precisely the situation of two collinear
parameters.

**Caveat.** $\mathbf C$ treats the fitted lengthscales as if they were known. That is why the error bar
is too narrow with very few runs.

## E. From gradient error to posterior error

*(Section 3.)* Take $p = 1$, equal weights, and constraints imposed at the measurement points. Let
$\mathbf e = \mathbf Y - \mathbf f_t$ be the residual, and split it along the unit vector of $g$:

$$
\mathbf e = e_\parallel\,\mathbf u + \mathbf e_\perp, \qquad \mathbf u = \mathbf g/\lVert\mathbf g\rVert .
$$

Because $\mathbf R_t\mathbf g = \mathbf 0$, the kernel has no variance along $\mathbf g$ except noise, and

$$
\mathbf e^\top\mathbf K_t^{-1}\mathbf e
= \frac{e_\parallel^2}{v_\varepsilon} + \mathbf e_\perp^\top\mathbf K_t^{-1}\mathbf e_\perp .
$$

The first term is the heavy penalty: it is divided by the noise variance alone. If the estimated
gradient is rotated by $\alpha$, the component charged at that rate becomes, in the plane of the
rotation,

$$
\hat e_\parallel = e_\parallel\cos\alpha + e_\perp\sin\alpha .
$$

At $\theta$ the exact component $e_\parallel$ is about zero. The estimated gradient then sees a component
of $e_\perp\sin\alpha$ that is not there. This is at most

$$
\text{leak} = \lVert\mathbf e\rVert\,\sin\alpha ,
$$

and its penalty is negligible when $\text{leak} \ll \sqrt{v_\varepsilon}$.

**Comparing posteriors.** The misplaced probability is the total variation distance

$$
\mathrm{TV} = \tfrac12\int\big\lvert\pi(t\mid\mathbf Y) - \hat\pi(t\mid\mathbf Y)\big\rvert\,dt .
$$

For $p = 1$ we integrate on a grid. For $p > 1$ a grid is impossible, so we draw samples $t_i$ from one
wide distribution $q$ and use the normalised weights $\omega_i \propto e^{J(t_i)}/q(t_i)$. Then
$\mathrm{TV} \approx \tfrac12\sum_i\lvert\omega_i - \hat\omega_i\rvert$. The samples are shared, and only
the weights depend on the gradient.

## F. Faint constraints: why a small angle can do large damage

*(Section 5.)* The angle of section B ignores the bias prior. This section adds it.

**What a constraint removes.** Take a mix $\mathbf v$ of the $p$ constraints. It says
$\langle g_v, z\rangle = 0$ with $g_v = \mathbf G\mathbf v$. Imposed alone, it subtracts
$\varphi_v(x)\,\varphi_v(x')$ from the kernel, where

$$
\varphi_v(x) = \frac{\sum_j r(x,\xi_j)\, w_j\, g_v(\xi_j)}{\sqrt{\mathbf v^\top\mathbf H\mathbf v}} .
$$

So $\varphi_v$ is the **shape removed** from the bias. Taking for $\mathbf v$ the eigenvectors of $\mathbf H$
and adding up the $p$ terms gives back $\mathbf h^\top\mathbf H^{-1}\mathbf h$.

Read the formula from the numerator:

- The numerator is the **blur**: $g_v$ averaged with the kernel $r$. A smooth kernel nearly erases a
  fast $g_v$.
- The denominator is the prior sd of the constraint. For a fast $g_v$ it is tiny too: the constraint is
  faint.
- Their ratio is *not* tiny. That is the amplification.

**The error goes through the same blur.** With $\hat{\mathbf G} = \mathbf G + \boldsymbol\Delta$, the
constraint we actually impose is

$$
\underbrace{\langle g_v, z\rangle}_{\text{prior variance } \mathbf v^\top\mathbf H\mathbf v}
+ \underbrace{\langle \boldsymbol\Delta\mathbf v, z\rangle}_{\text{prior variance } \mathbf v^\top\mathbf D\mathbf v}
= 0,
\qquad \mathbf D = \boldsymbol\Delta^\top\mathbf W\mathbf R\mathbf W\boldsymbol\Delta .
$$

If the second term is comparable with the first, we impose a different constraint. The worst case over
all mixes is

$$
\eta^2 = \max_{\mathbf v}\ \frac{\mathbf v^\top\mathbf D\mathbf v}{\mathbf v^\top\mathbf H\mathbf v}
= \lambda_{\max}\big(\mathbf H^{-1}\mathbf D\big).
$$

Like the angle, $\eta$ does not change when $\mathbf G \to \mathbf G\mathbf A$. Unlike the angle, it knows
about the bias prior. For $p = 8$ and the central difference:

| lengthscale | condition number of $\mathbf H$ | angle | $\eta$ | misplaced |
|---|---|---|---|---|
| 0.03 | $3\times10^0$ | 1.6° | 0.02 | 6% |
| 0.05 | $2\times10^1$ | 1.6° | 0.04 | 6% |
| 0.07 | $3\times10^2$ | 1.6° | 0.12 | 13% |
| 0.10 | $2\times10^4$ | 1.6° | 1.2 | 70% |
| 0.13 | $3\times10^6$ | 1.6° | 12 | 95% |

The angle is blind to the problem, while $\eta$ follows it. Treat $\eta$ as an indicator, not a formula
for the damage: at equal $\eta$, different gradient methods can differ by several times.

**Why "over all mixes" matters.** Checked one at a time, the constraints look safe: at lengthscale 0.1
the largest ratio is only 0.16, for parameter 8 (right panel of figure 5e). For the worst *mix*, mostly of
constraints 7 and 8, it is 1.1.

**The mechanism in numbers**, for the faintest mix (medians over 61 values of $t$ near $\theta$):

| | lengthscale 0.05 | lengthscale 0.10 |
|---|---|---|
| prior sd of the exact constraint | 0.034 | 0.0012 |
| prior sd of the error term | 0.0014 | 0.0013 |
| sign changes of $g_v$ over $x$ | 16 | 16 |
| sign changes of the removed shape $\varphi_v$ | 15 | 1 |
| similarity of $\varphi_v$, exact against estimated | 0.99 | 0.21 (mostly between −0.4 and 0.6) |

At 0.10 the fast wave is so completely erased that what survives is a *slow* shape, and the estimated
gradient picks a different one. (Similarity is the cosine of the angle between the two shapes.)

> The mechanism table and the test below were computed separately for this document. No step of the
> study prints them.

**What deleting a constraint does.** Leaving out the eigenvector $\mathbf v$ of $\mathbf H$, with eigenvalue
$\lambda$, adds $\varphi_v(x)\varphi_v(x')$ to the kernel: the bias may now contain the shape $\varphi_v$. That is a
problem only if $\varphi_v$ can be mistaken for the effect of a parameter. How much it looks like the
gradient curves follows from its definition:

$$
\langle g_k, \varphi_v\rangle = \frac{(\mathbf H\mathbf v)_k}{\sqrt{\mathbf v^\top\mathbf H\mathbf v}} = \sqrt{\lambda}\; v_k .
$$

So the overlap *is* the faintness. Compare it with what the measurements can resolve, roughly the noise sd
divided by $\sqrt n$, here $0.1/\sqrt{33} = 0.017$:

| lengthscale | overlap $\sqrt\lambda$ of the faintest mix | misplaced by deleting it, bias drawn from this prior |
|---|---|---|
| 0.05 | 0.034 | 25% |
| 0.1 | 0.0012 | 2% |
| 0.2 | 0.000001 | 2% |

*(Exact gradient, median of 40 data sets, worst 38%, 5% and 18%.)*

A faint constraint that is imposed exactly, or not at all, gives nearly the same answer. Imposed with a wrong
gradient it removes a different shape, one that the bias may well contain, and that is the damage of this
section.

This argument needs data that the prior can explain. In the toy of this study, lengthscale 0.1 cannot
explain them, and there removing the 8th constraint misplaces 52%, and removing the faintest eigenvector 41%. With the
lengthscale averaged out the two numbers are 33% and 32%: the data then select lengthscales near 0.05, where no
constraint is very faint.

> This table was also computed separately, as were the numbers for a learned lengthscale in sections 5 and 7.

## G. The collinearity diagnostic

*(Section 6.)*

**Effect of a direction.** Moving the parameters along $\mathbf v$ changes the output by
$\mathbf G\mathbf v$, to first order. Its mean squared size, averaged over some values of $t$, is

$$
\text{effect}(\mathbf v) = \mathbf v^\top\mathbf M\mathbf v,
\qquad \mathbf M = \mathop{\mathrm{mean}}_t\ \mathbf G^\top\mathbf W\mathbf G .
$$

**With an estimated gradient.** The GP gives a mean $\hat{\mathbf G}$ and a covariance (section D). The
expected value of a square is the square of the mean plus the variance, so

$$
\mathbb E\big[\text{effect}(\mathbf v)\big]
= \underbrace{\mathbf v^\top\hat{\mathbf M}\mathbf v}_{\text{signal}}
+ \underbrace{\mathbf v^\top\mathbf E\,\mathbf v}_{\text{noise}},
\qquad
\mathbf E = \mathop{\mathrm{mean}}_t\ \Big(\sum_j w_j s_j^2\Big)\,\mathbf C(t).
$$

**Scaling.** Parameters have different units and strengths. Each is expressed as a fraction of its
range and divided by its own size, so that its own effect is 1:

$$
\text{size}_k = \max\Big(\sqrt{(\hat{\mathbf M}+\mathbf E)_{kk}},\ \ 0.1\,\max_j\sqrt{(\hat{\mathbf M}+\mathbf E)_{jj}}\Big).
$$

The lower limit is for parameters that do almost nothing. Scaling those up to 1 would only magnify
their noise. With the limit they show up as weak directions of their own.

**Directions.** The eigenvectors of the scaled $\hat{\mathbf M} + \mathbf E$ are the directions to examine,
and the eigenvalues are their effects. With an exact gradient and no very weak parameter, the scaled
matrix is the correlation matrix of the gradients:

- **Pair** with correlation $\rho > 0$: the eigenvalues are $1+\rho$ and $1-\rho$. The weak direction is
  $t_1$ up, $t_2$ down.
- **Hidden triple:** if $g_3 \propto g_1 + g_2$, with $g_1 \perp g_2$ of equal size, then
  $\rho_{13} = \rho_{23} = 1/\sqrt2 \approx 0.71$. The eigenvalues are 0, 1 and 2. The zero belongs to
  $(-\tfrac1{\sqrt2}, -\tfrac1{\sqrt2}, 1)$, which matches the $(-0.70, -0.69, 1.00)$ found from estimated
  gradients.

**Verdicts**, with tolerance $\tau = 0.01$:

$$
\begin{aligned}
\textbf{redundant:}\quad & \text{signal} + \text{noise} < \tau \\
\textbf{active:}\quad & \text{signal} > 4 \times \text{noise} \\
\textbf{undecided:}\quad & \text{otherwise.}
\end{aligned}
$$

Effects are squares. So $\tau = 0.01$ means an output change 10 times smaller than that of a typical
parameter (for a pair, $\rho > 0.99$), and the factor 4 means "more than two error bars". Both numbers are
choices, not results.

Finite differences do not know their own error. With them the noise is taken as 0, the report says so,
and an "active" verdict should not be trusted.

**The probe.** For a suspect $\mathbf v$, run the model at both ends of a segment centred at $t$:

$$
\text{effect}(\mathbf v) \approx \mathop{\mathrm{mean}}_{t}\
\frac{\big\lVert f(\cdot, t + h\mathbf v) - f(\cdot, t - h\mathbf v)\big\rVert^2_\mu}{(2h)^2} .
$$

The step $h$ is chosen so that the parameter that moves most moves by 10% of its range on each side.
That is large on purpose: a direction that matters should stand out from the solver noise. The cost is
2 runs per centre $t$.

The two answers of the probe are not equally strong. "Redundant" was observed on the real model, at the
centres tried. "Active" concerns only *this* $\mathbf v$: a truly redundant direction may lie slightly to
the side of a poorly estimated suspect.

## H. Two causes of a singular H

*(End of section 6.)* From section A,

$$
\mathbf v^\top\mathbf H\mathbf v = (\mathbf W\mathbf G\mathbf v)^\top\,\mathbf R\,(\mathbf W\mathbf G\mathbf v) .
$$

This can be close to zero for two reasons:

1. $\mathbf G\mathbf v \approx \mathbf 0$: moving along $\mathbf v$ does nothing. **Collinearity**, a property
   of the model.
2. $\mathbf G\mathbf v$ is not small, but $\mathbf R$ nearly erases it. A **faint constraint**, a property of
   the bias prior.

$\mathbf H$ mixes the two. $\mathbf M = \mathbf G^\top\mathbf W\mathbf G$ contains no $\mathbf R$, so it responds only
to the first. For $p = 8$ and 80 runs:

| parameters | bias lengthscale | condition number of $\mathbf H$ | effect of the weakest direction |
|---|---|---|---|
| independent | 0.05 | $2\times10^1$ | 0.89 |
| independent | 0.13 | $3\times10^6$ | 0.89 |
| hidden triple | 0.05 | $\sim 10^{16}$ | 0.002 |
| hidden triple | 0.13 | $\sim 10^{16}$ | 0.002 |

## I. Remedies: replacing the inverse of H

*(Section 7.)* Every remedy keeps the form of the orthogonal kernel and replaces $\mathbf H^{-1}$ by another
matrix $\mathbf P$:

$$
r_t(x,x') = r(x,x') - \mathbf h(x)^\top\,\mathbf P\,\mathbf h(x') .
$$

| remedy | $\mathbf P$ |
|---|---|
| impose all | $\mathbf H^{-1}$ |
| drop by pairs | inverse of the block of $\mathbf H$ for the parameters kept, zero elsewhere |
| cut eigenvalues of $\mathbf H$ | $\sum_{\lambda_i > \tau\lambda_{\max}} \lambda_i^{-1}\,\mathbf q_i\mathbf q_i^\top$, with $\mathbf q_i$ the eigenvectors |
| soft constraint | $(\mathbf H + \mathbf E_{\mathbf H})^{-1}$ |
| drop diagnosed directions | $\mathbf V(\mathbf V^\top\mathbf H\mathbf V)^{-1}\mathbf V^\top$, with the directions kept as columns of $\mathbf V$ |

**Where the soft constraint comes from.** Write the true gradient as
$\mathbf G = \hat{\mathbf G} + \boldsymbol\Delta$, where $\boldsymbol\Delta$ is now our *uncertainty* about it, with
zero mean and the covariance given by the GP. Then

$$
\ell(z) = \hat{\mathbf G}^\top\mathbf W\mathbf z + \boldsymbol\Delta^\top\mathbf W\mathbf z .
$$

The second term has zero mean and is uncorrelated with $z(x)$. So $\mathrm{Cov}(\ell(z), z(x))$ is still
$\mathbf h(x)$, while the variance grows:

$$
\mathrm{Var}\,\ell(z) = \mathbf H + \mathbf E_{\mathbf H},
\qquad
\mathbf E_{\mathbf H} = \mathbb E\big[\boldsymbol\Delta^\top\mathbf W\mathbf R\mathbf W\boldsymbol\Delta\big]
= \Big(\sum_{i,j} (\mathbf W\mathbf R\mathbf W)_{ij}\, S_{ij}\Big)\,\mathbf C(t) .
$$

Here $\mathbf C$ is the covariance of the slopes (section D) and $\mathbf S$ is the covariance between the
outputs at different $x$, estimated from the same runs. Conditioning with these two moments replaces
$\mathbf H$ by $\mathbf H + \mathbf E_{\mathbf H}$. This is an approximation, because a product of two Gaussian
quantities is not Gaussian.

It is the same as saying that $\ell(z) = \mathbf 0$ was observed *with noise*. A mix with ratio
$\eta_v^2 = \mathbf v^\top\mathbf E_{\mathbf H}\mathbf v / \mathbf v^\top\mathbf H\mathbf v$ is imposed with a strength of
$1/(1+\eta_v^2)$: fully when $\eta_v \ll 1$, by half at $\eta_v = 1$, and hardly at all beyond. That is the
right behaviour for a redundant direction. For a faint but real constraint it amounts to deleting it, which is
harmless if the bias really is as smooth as assumed (section F), and harmful if not.

**Why dropping a redundant direction is exact.** If $\mathbf G\mathbf v = \mathbf 0$, then
$\langle\mathbf G\mathbf v, z\rangle = 0$ holds for every $z$. The constraint is empty, and the span of $\mathbf G$ is
the span of $\mathbf G\mathbf V$, with $\mathbf V$ any basis of directions that completes $\mathbf v$. By section B
the kernel depends only on that span, so leaving $\mathbf v$ out changes nothing. With an estimated gradient,
$\hat{\mathbf G}\mathbf v = \boldsymbol\Delta\mathbf v$ is pure error, and leaving it out removes exactly that.

If $\mathbf G\mathbf v$ is small but not zero, the constraint is real however small it is, because by section B its
size does not matter. This is the price paid at $\rho = 0.999$.

**The warning light.** Replace the actual error by the expected one:
$\hat\eta^2 = \lambda_{\max}(\mathbf H^{-1}\mathbf E_{\mathbf H})$, computed with $\hat{\mathbf G}$ and for the kept
directions only. Over the 72 settings of step 7 the ratio $\hat\eta/\eta$ has a median of 1.2, and ranges from
0.17 to 2.2. It is most optimistic when $\eta$ is large, where both already say "do not trust this". Grouped by
$\hat\eta$:

| $\hat\eta$ | settings | misplaced: median | range |
|---|---|---|---|
| below 0.1 | 19 | 14% | 3 to 38% |
| 0.1 to 0.3 | 7 | 33% | 15 to 64% |
| 0.3 to 1 | 20 | 54% | 8 to 82% |
| above 1 | 26 | 77% | 17 to 100% |

The spread is wide for two reasons. $\hat\eta$ is measured near $\theta$, not over the whole posterior, and it
does not count the price of a direction that was dropped although it was slightly real. Half of the settings use
the smooth prior that the data reject, so read the table as "a larger $\hat\eta$ is worse", not as a forecast.

> The values of $\eta$ along the posterior of the triple, in section 7, were computed separately for this
> document.

## J. Changes of coordinates

*(Section 8.)* The search coordinates $s \in \mathbb R^m$, $m \le p$, are linear in $t$. With $c$ the centre
of $\Theta$,

$$
s = \mathbf S\,(t - c), \qquad t = c + \mathbf A s + \mathbf N\kappa,
\qquad \mathbf S\mathbf A = \mathbf I, \quad \mathbf S\mathbf N = \mathbf 0 .
$$

The columns of $\mathbf N$ are the $r = p - m$ redundant directions. $\kappa$ says how far we slide along them;
it does not affect $s$.

**Removal.** For each redundant direction one parameter is absorbed: the one that takes the largest part in
it. Scale $\mathbf N$ so that its rows for the absorbed parameters form the identity. Then the kept parameters
$k$ become

$$
s_k = (t - c)_k - \sum_{j\ \text{absorbed}} N_{kj}\,(t - c)_j .
$$

For the triple, $\mathbf N = (-0.7, -0.7, 1)^\top$ gives $s_1 = t_1 + 0.7\,t_3$.

**Going back.** To run the model at $s$ we need a $t \in \Theta$. We take the smallest slide $\kappa$ that puts
$c + \mathbf A s + \mathbf N\kappa$ inside the box. With one redundant direction, each side of the box gives an
interval for $\kappa$, and we intersect them; with several it is a small linear program. If there is no
solution, $s$ is *infeasible*: no allowed parameter corresponds to it.

**Gradients.** An emulator fitted in $s$ gives $\partial f/\partial s$. The chain rule brings it back:

$$
\mathbf G_t = \mathbf G_s\,\mathbf S .
$$

Along $\mathbf N$ this is exactly zero, so it must be used together with the remedy that skips those directions.

**Whitening.** Let $\mathbf M$ be the effect matrix of section G, for the coordinates that remain after the
removal. Moving by $ds$ changes the output by $ds^\top\mathbf M\,ds$ (mean square). Define
$\tilde s = \mathbf M^{1/2} s$. Then

$$
ds^\top\mathbf M\,ds = \lVert d\tilde s\rVert^2 ,
$$

so all directions have the same effect, and the new gradients are uncorrelated with unit size, on average
over $t$. Any rotation of $\tilde s$ has the same property. The symmetric square root is the choice that
stays closest to the coordinates we started from.

**Why the constraints do not notice.** $\mathbf M^{1/2}$ is invertible, so by section B the orthogonal kernel, and
with it $J$, is the same as before. (Checked: $J$ changes by less than $10^{-12}$.) Removing a direction is
different: it is exact only if the direction is exactly redundant.

**The prior.** Suppose $t$ is uniform on $\Theta$. If $J$ does not depend on $\kappa$, the posterior of $s$ is

$$
\pi(s \mid \mathbf Y) \;\propto\; e^{J(s)}\;\mathrm{Vol}(s),
\qquad \mathrm{Vol}(s) = \text{size of the set of allowed slides } \kappa ,
$$

which is the length of a segment when $r = 1$. In words: an $s$ that corresponds to many values of $t$ counts
more. Given $s$, the slide $\kappa$ is uniform on its set, so the posterior of the original parameters can be
recovered. Leaving out $\mathrm{Vol}(s)$ amounts to a uniform prior on $s$. The comparisons in this study
are made in $t$, so they do not need this factor. Neither does the loop of section K, which searches over $t$. A
BO that searches over $s$ would.

## K. The full loop

**The moving objective.** After $n$ runs $\mathcal D_n = \{(t_i, f(\cdot, t_i))\}$ the emulator gives the gradient
$\hat{\mathbf G}_n(t)$, and with it the objective

$$
J_n(t) = -\tfrac12\, e_t^\top \mathbf K_n(t)^{-1} e_t - \tfrac12 \log\lvert \mathbf K_n(t)\rvert ,
\qquad e_t = \mathbf Y - f(X, t),
$$

where $\mathbf K_n(t)$ is the orthogonal covariance built with $\hat{\mathbf G}_n(t)$, plus the measurement noise. The
residual $e_{t_i}$ of an old run never changes, but $\mathbf K_n(t_i)$ does. So the training set of the BO's GP is
$\{(t_i, J_n(t_i))\}_{i \le n}$, all of it recomputed at each $n$. This costs $n$ small matrix factorisations and no
model run.

**The scale.** The GP is fitted to

$$
u_i = -\log\!\left(1 + \frac{J_{\max} - J_i}{c}\right), \qquad
c = \max\!\big(10,\; \mathrm{median}_i\,(J_{\max} - J_i)\big).
$$

This increases with $J_i$, so the order and the maximiser stay the same. For $J_{\max} - J_i \ll c$ it is
$-(J_{\max} - J_i)/c$, a straight line.

**The next run** maximises the (logarithm of the) expected improvement of $u$ over the best value so far, for
$t \in \Theta$. When a direction has been removed, the GP has the kernel $k\big(S(t - c_0),\, S(t' - c_0)\big)$, with $S$
from section J and $c_0$ the centre of the box. The GP works in $s$ and the search in $t$, so there are no forbidden
points and no factor $\mathrm{Vol}(s)$. Along a redundant direction the expected improvement is constant.

**Why the output is more delicate than the gradient.** Suppose the removed direction is $\hat v$, and the output
still changes along it with a small slope $\varepsilon$ (output per unit of $t$). Two parameters that differ by
$\kappa \hat v$ get the same emulated output, although their outputs differ by about $\varepsilon\kappa$. No number of
runs repairs that. The size of the error to compare with is the measurement noise $\sigma$ divided by the square
root of the number of data, because $J$ adds up the errors over all the data. Along a redundant direction the
posterior is wide, so $\kappa$ is large. In our loops $\varepsilon$ was between 0.004 and 0.08, and the misplaced
probability from the runs grew with it, from 6% to 63%.

**A yardstick for the best run.** If the posterior is roughly Gaussian in the $m$ parameters that matter, a draw
from it has $2\,(J_{\max} - J) \sim \chi^2_m$, so it loses $m/2$ on average. A best run with a loss of this size is as
good as a typical draw. This is the dotted line in the top row of figure 9b.

---

# Where things are in the code

| idea | file | step and figures |
|---|---|---|
| swappable gradients: `AnalyticGradient`, `ForwardDifference`, `CentralDifference`, `GPEmulatorGradient` | [gradient_core.py](gradient_core.py) | [step 1](step1_gradients.py): 1a to 1d |
| one-parameter toy, posteriors, leak | [section32_toy.py](section32_toy.py) | [step 2](step2_posteriors.py): 2a to 2d |
| toy with $p$ parameters and a collinearity dial | [multi_parameter_toy.py](multi_parameter_toy.py) | [step 3](step3_multi_parameter_toy.py): 3a, 3b |
| gradient error against dimension | same toy | [step 4](step4_dimension.py): 4a to 4c |
| $J(t)$ and posteriors for $p$ parameters | [multi_parameter_calibration.py](multi_parameter_calibration.py) | [step 5](step5_calibration.py): 5a to 5e |
| `CollinearityDiagnostic`, `DirectionProbe` | [collinearity.py](collinearity.py) | [step 6](step6_collinearity.py): 6a to 6d |
| remedies and $\eta$: `ConstraintRegularizer`, `DropRedundant`, `SoftConstraint`, `Constraints.eta` | [constraint_regularizer.py](constraint_regularizer.py) | [step 7](step7_regularization.py): 7a to 7e |
| coordinates: `ParameterTransform`, `RemoveRedundant`, `Whitening`, `TransformedSimulator` | [parameter_transform.py](parameter_transform.py) | [step 8](step8_coordinates.py): 8a to 8c |
| the loop: `CalibrationLoop`, `RunArchive`, `Treatment`, `Advisor` | [calibration_loop.py](calibration_loop.py) | [step 9](step9_loop.py): 9a to 9c |
| BoTorch behind the `Advisor` interface: `BoTorchAdvisor` | [botorch_advisor.py](botorch_advisor.py) | same |

Every gradient answers the same call, `provider.gradient(x, t)`, and every remedy the same call,
`regularizer.weight(constraints)`. The calibration code never knows which one it is using, so you can plug
in your own. The same holds for the BO package: the loop only calls `advisor.suggest(T, J, transform)`.
