# Where the orthogonality condition comes from

*A plain-language walk through Plumlee (2017), Section 3.2, using the numbers from
[orthogonality_condition.py](orthogonality_condition.py).*

---

## 1. The setup: two numbers, nothing more

We look at the system at only two inputs, x₁ = 1 and x₂ = 2. The real system gives

| | at x₁ | at x₂ |
|---|---|---|V
| truth y(x) | 2.3 | 3.9 |

The computer model is f(x, t) = t/4 + 2x + sin(tx), where the parameter t is a knob we can turn. Below, "knob" always means the
parameter t, never the input x.

Since there are only two inputs, every output is **a point in a plane**:

- the truth is the point **y = (2.3, 3.9)**,
- the model at knob value t is the point **f(t) = (f(1, t), f(2, t))**.

Turning the knob moves the model point along a curve, the dashed line in the
figure below. The truth is **not on the curve**: no setting of the knob reproduces
both numbers. That is what "the model is wrong" means.

![model curve](figures/step1b_output_space.png)

The **bias** at knob value t is the arrow from the model point to the truth:

  z_t = y − f(t)

---

## 2. The problem: the bias is not unique

Every knob value gives its own perfectly valid way to split the truth into
"model + bias":

| t | model f(t) | bias z_t | model + bias |
|---|---|---|---|
| −0.500 | (1.396, 3.034) | (+0.904, +0.866) | (2.3, 3.9) |
| −0.107 | (1.866, 3.760) | (+0.434, +0.140) | (2.3, 3.9) |
| +0.023 | (2.028, 4.051) | (+0.272, −0.151) | (2.3, 3.9) |
| +0.242 | (2.300, 4.526) | (0.000, −0.626) | (2.3, 3.9) |
| +0.500 | (2.604, 4.966) | (−0.304, −1.066) | (2.3, 3.9) |

Every row adds up to the truth. So the question "what is the true parameter, and
what is the true bias?" **has no answer yet**. Asking it makes no sense until we
say what we *mean* by "the best t".

---

## 3. Define "best" with a loss

Plumlee's answer: *you* choose a loss, and **θ is defined as the t that minimises it.**

The simplest loss is loss #2: the squared distance between the model point and the
truth.

  L(t) = (y₁ − f(1, t))² + (y₂ − f(2, t))² = |z_t|²

So θ is simply **the point on the curve closest to the truth.** Here θ ≈ 0.023.
In the table above, that's the row with the shortest bias arrow
(|z|² = 0.097, against 0.208, 0.391, 1.57, …).

So far this is an ordinary minimisation. Nothing new yet.

---

## 4. School geometry: the shortest path hits at a right angle

Take a point and a line. The shortest path from the point to the line is the one
that meets it **at a right angle**. Any slanted path is longer.

The same is true for a curve: at the closest point, the arrow from the curve to the
point is **perpendicular to the curve** there.

Look at the aqua point in the zoomed figure. The aqua arrow (the bias z_θ) is
perpendicular to the aqua bar, which runs along the curve.

**This is the whole orthogonality condition:**

> At the best parameter, the bias is perpendicular to the direction the model moves
> when you turn the knob.

---

## 5. The same thing without pictures

**In one sentence:** we write the loss at a perturbed parameter θ + δ, using a
first-order Taylor expansion of the model, and ask what must be true for no small
perturbation to lower it.

**Vocabulary.** Keep these two apart:

| symbol | name | what it is |
|---|---|---|
| z_t = y − f(t) | **bias** | the gap between truth and model at parameter t |
| δ | **perturbation** | a small change to the parameter t (never to the input x) |

### Step 1: the gradient tells you how the model moves

g = (∂f/∂t at x₁, ∂f/∂t at x₂) is how fast each model output changes per unit of t.
At θ = 0.0227 it is g = (1.250, 2.248).

Change the parameter from θ to θ + δ. Each output changes by about
*slope × change*, so the model moves by about δ·g. This is the first-order Taylor
expansion of the model:

  f(θ + δ) ≈ f(θ) + δ·g

With δ = 0.05:

| | at x₁ | at x₂ |
|---|---|---|
| f(θ), θ = 0.0227 | 2.028 | 4.051 |
| f(θ + δ), θ + δ = 0.0727 | 2.091 | 4.163 |
| actual change | +0.063 | +0.112 |
| predicted change δ·g = 0.05 × (1.250, 2.248) | +0.0625 | +0.1124 ✓ |

### Step 2: the bias changes by the opposite amount

The definition of the bias never changes. It is always truth minus model:

  z_θ+δ = y − f(θ + δ) ≈ y − (f(θ) + δ·g) = (y − f(θ)) − δ·g = **z_θ − δ·g**

- **δ·g** is the *change* in the model output.
- The bias changes by the same amount with the opposite sign, because the truth
  y doesn't move.
- **z_θ − δ·g** is the *value* of the new bias: the old value minus that change.

| | at x₁ | at x₂ |
|---|---|---|
| old bias z_θ = y − f(θ) | 0.272 | −0.151 |
| shortcut z_θ − δ·g | 0.209 | −0.263 |
| direct y − f(θ + δ) | 0.209 | −0.263 ✓ |

### Step 3: put the new bias into the loss and expand the square

The loss is the squared length of the bias, so

  L(θ + δ) ≈ |z_θ − δ·g|²  =  |z_θ|²  −  2δ (g · z_θ)  +  δ² |g|²

Read it term by term:

- **|z_θ|²** is the old loss, L(θ).
- **δ² |g|²** is tiny, because δ² is tiny.
- **−2δ (g · z_θ)** is the only term that matters for small δ.

### Step 4: a minimum can't be improved, so the δ term must vanish

Suppose g · z_θ were **not** zero, say positive. Then pick a small positive δ. The
middle term is negative, so the loss goes **down**. But then θ wasn't the minimum,
which is a contradiction. If g · z_θ is negative, pick a negative δ instead; same
contradiction.

So at the minimum the coefficient of δ must be zero:

  **g · z_θ = 0**

A dot product of zero means "perpendicular". The orthogonality does not come from
anywhere mysterious: **it is the cross term you get when you expand a squared
length.**

**Check with the numbers.** g = (1.250, 2.248) and z_θ = (0.272, −0.151):

  1.250 × 0.272 + 2.248 × (−0.151) = 0.339 − 0.339 = 0 ✓

At θ the bias can only get longer under a perturbation. With δ = 0.05, |z|² goes
from 0.097 to 0.113.

### We never needed to know where θ is

This argument is a **test you can apply to any candidate t**: perturb it a little
each way and see whether the loss goes down. That can happen **exactly when
g · z_t ≠ 0**. So whatever θ turns out to be, it must be a t where g · z_t = 0.
We are deriving a property the minimum must have, not computing the minimum. It is
like saying "wherever the bottom of the valley is, the ground there is flat."

**A candidate that fails the test.** Take t = −0.107. There, g = (1.244, 2.204) and
z_t = (0.434, 0.140), so g · z_t = +0.847, not zero. The test says that increasing t
should lower the loss. Indeed, moving to t = −0.057 drops the loss from 0.208 to
0.139. So t = −0.107 cannot be the best t for this loss.

---

## 6. "But that's just slope = 0!"

**Yes, exactly.** "The slope of the loss is zero" and "the bias is perpendicular to
the gradient" are **the same equation**, written in two languages:

| language | statement |
|---|---|
| calculus | dL/dt = 0 at θ |
| geometry | g · z_θ = 0 (bias ⟂ gradient) |

In fact dL/dt = −2 (g · z_t) for every t. The figure below plots both, computed
independently. They lie exactly on top of each other.

![mismatch](figures/step1c_mismatch.png)

So you are right: on the *optimisation* side, nothing new is happening. Plumlee
doesn't use this equation to *find* θ. He uses it for something else.

---

## 7. Why the paper cares: we don't know the truth

In real calibration **we never see y**, only noisy measurements of it. So we
don't know the bias either. Bayesian calibration handles that by putting a **prior**
on the bias, i.e. by saying which bias vectors z are plausible.

Here is the key step. Section 5 says:

> *If* θ is the best parameter, *then* the bias z_θ must satisfy g · z_θ = 0.

That is **information about the unknown bias that you get for free**, just from
how you defined θ.

In our 2-D picture:

- **Without** a definition of θ, the bias could be **any point in the plane**.
- **With** θ defined by the loss, the bias must lie on **one line**: the line
  perpendicular to g.

A prior that ignores this (Kennedy & O'Hagan) spreads its probability over the
whole plane. It gives probability to bias vectors that are impossible once θ is
defined.

### Why those impossible biases cause trouble

They let you trade parameter for bias. Start from the correct split at θ = 0.023:

- model (2.028, 4.051) + bias (0.272, −0.151) = truth.

Now turn the knob to t = 0.073:

- model (2.091, 4.163) + bias (0.209, −0.263) = truth.

Both splits explain the truth **perfectly**, so the data cannot tell them apart.
Kennedy & O'Hagan's prior finds both biases about equally plausible. So the
posterior on θ smears across all such trades, and θ is poorly identified.

The second bias fails the condition: g · z = −0.33, not 0. A prior that only allows
biases on the perpendicular line **rules it out**. Only one split survives.

That is the job of the orthogonal prior (eq. (6) in the paper), which is step 2 of
the example. Figure 2 of the paper is this picture: Kennedy & O'Hagan give a fat
2-D ellipse, and the orthogonal prior gives an ellipse squashed flat onto the line.

---

## 8. What the weights do

Loss #1 only cares about x₁:

  L(t) = (y₁ − f(1, t))²

"Distance" now means horizontal distance only. The closest point is the one
directly above or below the truth (θ ≈ 0.242). The bias arrow is **vertical**:
z_θ = (0, −0.626). It is perpendicular to the horizontal direction, which is the
only direction this loss can see. Here the condition reduces to z_θ(x₁) = 0.

In general, the weights μ (or a matrix W) **change what "distance" means**, and
therefore what "perpendicular" means:

| loss | what "distance" measures | the condition |
|---|---|---|
| #2, μ = (1, 1) | ordinary distance | bias ⟂ curve |
| #1, μ = (1, 0) | horizontal distance only | z_θ(x₁) = 0 |
| Kennedy & O'Hagan, W = Σ⁻¹ | distance stretched by the prior | bias ⟂ curve, measured in the prior's metric |

The mechanism is always the same: closest point ⇒ right angle. One rule follows:
the prior on the bias must use **the same** distance as the loss that defines θ.

---

## 9. The same idea you already know: least squares

In linear regression, y ≈ Xβ, the least-squares residuals are always perpendicular
to the columns of X. This is the normal equation Xᵀ(y − Xβ̂) = 0, and it is why
residuals always sum to zero when there is an intercept.

Calibration is the same picture:

| regression | calibration |
|---|---|
| β̂ | θ |
| columns of X | gradient g = ∂f/∂t |
| residual | bias z_θ |

---

## 10. A parameter can be defined only once: orthogonality *or* user knowledge

So far every parameter was defined by the loss. Some parameters, though, have a
physical meaning, and we may know something about them. The **mask S⊥** decides
which parameters the loss defines (orthogonalised) and which are left to user
knowledge (physical). Step 6 uses a two-parameter toy:

- model: a straight line f(x, t) = t₁ + t₂x;
- reality: a curve that bends, with initial slope ζ′(0) = 0.65;
- t₁ is an offset, a tuning knob; t₂ is the physical initial slope.

User knowledge is a statement about the bias. Here it is "the model's slope is
exact at x = 0", that is **z′(0) = 0**. Since z_t′(0) = ζ′(0) − t₂, this says
**t₂ = 0.65**. In other words, it defines t₂.

The orthogonality condition for t₂, ∫ x · z dμ = 0, *also* defines t₂: it says
"t₂ is the slope of the best-fitting line over [0, 4]", which is **t₂ = 0.192**.

These are two definitions of the same number, and they disagree:

| candidate | ∫ x · z dμ (orthogonality for t₂) | z′(0) (user knowledge) |
|---|---|---|
| best fit, t₂ = 0.192 | 0 ✓ | +0.458 ✗ |
| physical, t₂ = 0.65 | −0.61 ✗ | 0 ✓ |

No value of t₂ makes both zero. A prior that imposes both (pure Plumlee + z′(0) = 0)
is still a valid GP for each candidate t, but for every candidate it rules out the
bias that actually exists. The posterior is then a compromise between two
contradictory statements, and t₂ means neither "best fit" nor "physical slope".

Hence the rule: **each parameter is defined by exactly one source.**

- parameters in S⊥: defined by the loss, through their orthogonality condition;
- parameters outside S⊥: defined by user knowledge, through constraints on z.

User knowledge must not pin a parameter that is in S⊥. "z(0) = 0", for example, says
t₁ = ζ(0) = 1. It would clash with any mask that orthogonalises t₁, and it pairs
with S⊥ = {t₂} instead. Kennedy & O'Hagan + user knowledge never clashes, because
K&O'H defines no parameter through a loss. That is why step 6 compares against it.

---

## Summary

1. A wrong model can be split into "model + bias" in infinitely many ways. There
   is no true θ until you define one.
2. Define θ as the minimiser of a squared-distance loss: the closest point on the
   model curve.
3. Closest point ⇒ the bias meets the curve at a right angle: **g · z_θ = 0**.
   Algebraically, this is the cross term of |z − δg|², i.e. slope = 0.
4. In calibration the bias is unknown, so this becomes a **constraint on the prior**:
   only biases perpendicular to the gradient are allowed. That removes the
   parameter–bias trade-off that makes Kennedy & O'Hagan's θ poorly identified.
5. With several parameters, the mask S⊥ chooses which ones the loss defines. The
   rest are defined by user knowledge about z. Never both for the same parameter:
   the two definitions generally disagree.
