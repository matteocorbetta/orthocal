# Where the orthogonality condition comes from

*A plain-language walk through Plumlee (2017), Section 3.2, using the numbers from
[orthogonality_condition.py](orthogonality_condition.py).*

---

## 1. The setup: two numbers, nothing more

We look at the system at only two inputs, x₁ = 1 and x₂ = 2. The real system gives

| | at x₁ | at x₂ |
|---|---|---|
| truth y(x) | 2.3 | 3.9 |

The computer model is f(x, t) = t/4 + 2x + sin(tx), where t is a knob we can turn.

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

Call **g** the direction the model point moves when you turn the knob a tiny bit.
In numbers, g = (∂f/∂t at x₁, ∂f/∂t at x₂), the gradient. At θ it is
g = (1.250, 2.248).

Now turn the knob from θ to θ + δ, with δ tiny:

- the model point moves by about δ·g,
- so the bias arrow shrinks by the same amount: the new bias is z − δ·g.

The new loss is the squared length of that new arrow. Expand the square:

  |z − δ·g|²  =  |z|²  −  2δ (g · z)  +  δ² |g|²

Read it term by term:

- **|z|²** is the old loss.
- **δ² |g|²** is tiny, because δ² is tiny.
- **−2δ (g · z)** is the only term that matters for small δ.

Suppose g · z were **not** zero, say positive. Then pick a small positive δ. The
middle term is negative, so the loss goes **down**. But then θ wasn't the minimum,
which is a contradiction. The same argument works if g · z is negative: pick a
negative δ.

So at the minimum we must have

  **g · z_θ = 0**

A dot product of zero means "perpendicular". The orthogonality does not come from
anywhere mysterious: **it is the cross term you get when you expand a squared
length.**

**Check with the numbers.** g = (1.250, 2.248) and z_θ = (0.272, −0.151):

  1.250 × 0.272 + 2.248 × (−0.151) = 0.339 − 0.339 = 0 ✓

**What if the condition fails?** Take t = −0.107. There, g = (1.244, 2.204) and
z = (0.434, 0.140), so g · z = +0.847, not zero. The argument above says that
turning the knob up should lower the loss. Indeed, moving to t = −0.057 drops the
loss from 0.208 to 0.139. So t = −0.107 cannot be the best t for this loss.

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
