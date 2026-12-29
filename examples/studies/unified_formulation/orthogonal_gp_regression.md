# Orthogonal calibration as GP regression

*The fundamental math of Plumlee (2017), stated in the language of standard GP
regression: mean function, kernel, marginal likelihood, hyperparameters.*

**One-line answer.** Calibration is GP regression with a **nonlinear parametric mean**
that is the computer model $f(x,\theta)$. Plumlee's contribution is a **$\theta$-dependent kernel**: the base
kernel *conditioned* on the $p$ linear "observations"
$\int \nabla_\theta f(\xi,\theta)\, z(\xi)\, d\mu(\xi) = 0$. This integral being 0 means the discrepancy z has no component along any direction the model can move in by changing $\theta$. $p$ is the dimension of $\theta$, so you have $p$ equations in the integral that needs to be satisfied. The integral is $\mu$-weighted, in case you want to apply weights to the model output according to the input $x$. Everything you already know
carries over with $K \to K_\theta$: the log marginal likelihood (LML), hyperparameter
fitting, and the predictive equations.

---

## 0. Notation

| symbol | meaning |
|---|---|
| $x \in \mathcal X \subset \mathbb R^d$ | input (the GP's index variable) |
| $t \in \Theta \subset \mathbb R^p$ | a **candidate** value of the calibration parameter (the variable inference scores) |
| $\theta \in \Theta$ | the **true best** value: the unique minimiser of the chosen loss (unknown) |
| $f(x,t)$ | computer model; $\;g_t(x) := \nabla_t f(x,t) \in \mathbb R^p$ |
| $y(x)$ | true mean response |
| $z_t(x) = y(x) - f(x,t)$ | bias / discrepancy if $t$ were the best; $z_\theta$ is the actual bias |
| $Y_i = y(x_i) + \varepsilon_i$, $\;\varepsilon_i \sim \mathcal N(0,v)$ | observations, $i = 1..n$ |
| $\sigma^2 r_\psi(x,x')$ | base kernel, hyperparameters $\psi$ (e.g. lengthscales) |
| $\mu$ | weighting measure of the loss (Section 2.3 of the paper) |
| $\mathbf f_t = [f(x_i,t)]_i$, $\;\mathbf R = [r(x_i,x_j)]_{ij}$ | vectors and matrices at the data |
| $\mathbf G_t = [g_t(x_i)^\top]_i \in \mathbb R^{n\times p}$ | gradient matrix at the data |

---

## 1. Recap: GP regression with a parametric mean

Model:

$$
Y_i = m_\beta(x_i) + z(x_i) + \varepsilon_i,\qquad z \sim \mathcal{GP}(0,\sigma^2 r_\psi),\qquad \varepsilon_i \overset{iid}{\sim} \mathcal N(0,v).
$$

Integrating out $z$ gives $\mathbf Y \sim \mathcal N(\mathbf m_\beta, \mathbf K)$ with $\mathbf K = \sigma^2\mathbf R_\psi + v\mathbf I$, and the LML

$$
\log p(\mathbf Y\mid\beta,\psi,\sigma^2,v) = -\tfrac12(\mathbf Y-\mathbf m_\beta)^\top\mathbf K^{-1}(\mathbf Y-\mathbf m_\beta) - \tfrac12\log|\mathbf K| - \tfrac n2\log 2\pi .
$$

Type-II maximum likelihood maximises this over $(\beta,\psi,\sigma^2,v)$. The predictive distribution at $x_0$ is

$$
z(x_0)\mid\mathbf Y \sim \mathcal N\!\Big(\sigma^2\mathbf r(x_0)^\top\mathbf K^{-1}(\mathbf Y-\mathbf m_\beta),\;\; \sigma^2 r(x_0,x_0) - \sigma^4\mathbf r(x_0)^\top\mathbf K^{-1}\mathbf r(x_0)\Big).
$$

With a linear mean $m_\beta(x) = h(x)^\top\beta$, this is **universal kriging**.

---

## 2. Calibration is this, with the model as the mean: KOH vs Plumlee

### 2.1 One true $\theta$, many candidates $t$

There is exactly one best parameter $\theta$, the minimiser of the chosen loss. But it is
**unknown**. Bayesian inference handles that by scoring every **candidate** $t\in\Theta$:

$$
\pi(t\mid\mathbf Y) \;\propto\; \pi(t)\; p(\mathbf Y\mid t).
$$

The paper writes $\theta$ both for the true value and for the variable inside $\pi(\cdot\mid\mathbf Y)$.
Here, $\theta$ means the true value and $t$ means a candidate.

### 2.2 The model for a candidate $t$

To compute $p(\mathbf Y\mid t)$, *suppose $t$ were the best parameter*. Then the truth splits as
$y = f(\cdot,t) + z_t$, and

$$
Y_i = f(x_i,t) + z_t(x_i) + \varepsilon_i .
$$

This is §1 with the parametric mean $m_t(x) = f(x,t)$. The bias $z_t = y - f(\cdot,t)$ is a **different
function for every candidate**. So the prior on it is a **family** of priors, one per
candidate:

$$
\pi(z_t \mid t),\qquad t\in\Theta .
$$

**This family is the only modelling choice, and it is the only place KOH and Plumlee
differ.** The mean, the noise model, and the form of the likelihood are identical.

### 2.3 The two choices side by side

| | Kennedy & O'Hagan | Plumlee |
|---|---|---|
| prior on $z_t$ given candidate $t$ | $\mathcal{GP}(0,\ \sigma^2 r)$ | $\mathcal{GP}(0,\ \sigma^2 r_t)$ |
| does the kernel depend on $t$? | no: the same prior for every candidate | yes: each candidate gets a prior built from **its own gradient** $g_t = \nabla_t f(\cdot,t)$ |
| what the prior says | "the bias is a smooth function" | "the bias is a smooth function **orthogonal to $g_t$**, because $t$ is assumed to minimise $L$" |
| kernel | $r(x,x')$ | $r_t(x,x') = r(x,x') - h_t(x)^\top\mathbf H_t^{-1}h_t(x')$ (derived in §5) |
| covariance of $\mathbf Y$ given $t$ | $\mathbf K = \sigma^2\mathbf R + v\mathbf I$ | $\mathbf K_t = \sigma^2\mathbf R_t + v\mathbf I$ |
| $t$ in GP language | a mean hyperparameter | a mean hyperparameter that **also shapes the kernel** |
| which $\theta$ the posterior targets | the minimiser of the prior's RKHS norm, so it depends on the kernel (§3) | the minimiser of the chosen loss $L$, which does not depend on the kernel |

The two posteriors differ only in $\mathbf K$ versus $\mathbf K_t$. With $\mathbf e_t = \mathbf Y - \mathbf f_t$:

$$
\pi_{\text{KOH}}(t\mid\mathbf Y) \propto \pi(t)\,|\mathbf K|^{-1/2}\exp\!\big\{-\tfrac12\,\mathbf e_t^\top\mathbf K^{-1}\mathbf e_t\big\},
\qquad
\pi_{\text{orth}}(t\mid\mathbf Y) \propto \pi(t)\,|\mathbf K_t|^{-1/2}\exp\!\big\{-\tfrac12\,\mathbf e_t^\top\mathbf K_t^{-1}\mathbf e_t\big\}.
$$

### 2.4 The two-point example

Take $n=2$, $p=1$, $x=(1,2)$, $y=(2.3,3.9)$, loss #2 ($\mathbf W=\mathbf I$), and $\sigma^2\mathbf R = \tfrac1{25}\begin{pmatrix}1&0.75\\0.75&1\end{pmatrix}$.
For three candidates:

| candidate $t$ | gradient $g_t$ | KOH prior $\times 25$ | Plumlee prior $\sigma^2\mathbf R_t\times 25$ | actual bias $y-\mathbf f_t$ | $g_t\cdot(y-\mathbf f_t)$ |
|---|---|---|---|---|---|
| $-0.500$ | $(1.128,\ 1.331)$ | $\begin{pmatrix}1&.75\\.75&1\end{pmatrix}$ | $\begin{pmatrix}.146&-.124\\-.124&.105\end{pmatrix}$ | $(+0.904,\ +0.866)$ | $+2.173$ |
| $+0.023$ | $(1.250,\ 2.248)$ | $\begin{pmatrix}1&.75\\.75&1\end{pmatrix}$ | $\begin{pmatrix}.204&-.113\\-.113&.063\end{pmatrix}$ | $(+0.272,\ -0.151)$ | $0.000$ |
| $+0.242$ | $(1.221,\ 2.020)$ | $\begin{pmatrix}1&.75\\.75&1\end{pmatrix}$ | $\begin{pmatrix}.193&-.116\\-.116&.070\end{pmatrix}$ | $(0.000,\ -0.626)$ | $-1.264$ |

How to read the table:

- **KOH** gives every candidate the same full-rank 2-D ellipse.
- **Plumlee** gives each candidate a **rank-1** covariance, so each $\mathbf R_t$ has determinant 0. It is a
  flat ellipse lying on the line $\perp g_t$, a different line for each candidate. You can
  check that $\mathbf R_t\, g_t = \mathbf 0$.
- **The last column** measures how far the candidate's actual bias is from its own line.
  - Only $t=0.023$ has its bias on the line, and it is the loss-#2 minimiser.
  - For the other candidates, under Plumlee's prior, the off-line part of the bias can only be
    explained by noise, so their likelihood is heavily penalised (§6.1).
  - Under KOH's prior that part costs little, because the full 2-D ellipse covers it.

### 2.5 Why KOH's choice is the problem

KOH's prior for candidate $t$ allows bias components **along $g_t$**. By the Taylor
expansion $f(\cdot,t+\delta)\approx f(\cdot,t)+\delta\, g_t$, those are exactly the components that a small
change of $t$ could produce instead. So "candidate $t$ with bias $z$" and "candidate $t+\delta$
with bias $z-\delta g_t$" fit the data equally well. The data cannot separate the two, and the
kernel ends up deciding $\theta$. Plumlee's prior removes the components along $g_t$, so the
trade is impossible. §3 makes this precise.

> **Not the BO surrogate.** In BO, the GP's index variable is the parameter and it models
> $t \mapsto \text{objective}$. Here the GP's index variable is $x$, and $t$ enters through the
> **mean** (and, for Plumlee, through the kernel). These are different GPs; §8 shows how
> they combine.

---

## 3. The identifiability problem, in kriging terms

### 3.1 Linear mean

Take $f(x,\beta) = g(x)^\top\beta$. The type-II ML (equivalently GLS) estimator is

$$
\hat\beta_{\text{GP}} = (\mathbf G^\top\mathbf K^{-1}\mathbf G)^{-1}\mathbf G^\top\mathbf K^{-1}\mathbf Y,
$$

which is the projection of $\mathbf Y$ onto $\operatorname{span}(\mathbf G)$ **in the $\mathbf K^{-1}$ metric**. The
parameter you actually want is defined by a loss, e.g. the $L_2(\mu)$ projection

$$
\beta^\star = \arg\min_\beta \int (y(\xi)-g(\xi)^\top\beta)^2\,d\mu(\xi)
\;\;\Longleftrightarrow\;\;
\int g(\xi)\,\big(y(\xi)-g(\xi)^\top\beta^\star\big)\,d\mu(\xi) = 0 .
$$

These two projections differ unless $\mathbf K \propto \mathbf I$. So $\hat\beta_{\text{GP}}$ depends on the
kernel hyperparameters, and it does not converge to $\beta^\star$ as $n\to\infty$ (Tuo & Wu, 2015).

The cause is that the prior on $z$ puts mass on functions with a component along
$\operatorname{span}\{g_1,\dots,g_p\}$. That component is indistinguishable from a change in $\beta$:

$$
g^\top\beta + z \;=\; g^\top(\beta+\Delta) + (z - g^\top\Delta).
$$

The likelihood cannot separate the two. Only the prior can, so the prior decides
$\hat\beta$.

### 3.2 Nonlinear mean: linearise

Around $\theta$,

$$
f(x,\theta+\delta) = f(x,\theta) + g_\theta(x)^\top\delta + O(\|\delta\|^2).
$$

Locally, calibration is universal kriging with basis functions $g_\theta(x) = \nabla_\theta f(x,\theta)$. Everything
in §3.1 applies, with the basis now depending on $\theta$. This is why the gradient
of the model is the object that matters.

---

## 4. Defining $\theta$ gives a linear constraint on $z_\theta$

Define $\theta$ as the minimiser of $L(t) = \|y - f(\cdot,t)\|^2_{L_2(\mu)}$, with $\theta$ in the interior of $\Theta$
(assumption (iii)). The first-order condition is (Theorem 1)

$$
\boxed{\;\ell_\theta(z_\theta) := \int g_\theta(\xi)\, z_\theta(\xi)\, d\mu(\xi) = \mathbf 0 \in \mathbb R^p\;}
$$

The symbol $\ell_\theta$ is our shorthand. The paper writes the integral out in full
(eq. (8) and (10)).

### 4.1 What $\ell_\theta$ is, in words

$\ell_\theta$ is a machine that **takes a whole function $z$ and returns $p$ numbers**, one
per parameter. Each number is a weighted average of $z$, weighted by the model's
gradient $g_\theta$ (and by $\mu$). It measures **how much of $z$ points along the gradient direction**,
i.e. along the direction the model moves when you change the parameter.

- $\ell_\theta(z) = \mathbf 0$ means $z$ has **no component** the model could produce by changing the parameter.
- $\ell_\theta(z) \neq \mathbf 0$ means part of $z$ could instead be explained by changing the parameter.

It is the orthogonality mismatch of the step 1c plot, written as an operation on $z$.
The orthogonality condition is simply $\ell_\theta(z_\theta) = \mathbf 0$. It is also the continuous-$x$ analogue of
the normal equations $\mathbf G^\top(\mathbf Y - \mathbf G\beta) = \mathbf 0$ of least squares.

### 4.2 In the two-point example

With loss #2 ($\mu$ = one unit of weight at each of $x_1, x_2$) the integral becomes a sum.
Since $p = 1$, $\ell_\theta$ returns a single number:

$$
\ell_\theta(z) = g_\theta(x_1)\,z(x_1) + g_\theta(x_2)\,z(x_2) = 1.250\,z_1 + 2.248\,z_2 .
$$

| input function $z$ | $\ell_\theta(z)$ | orthogonal? |
|---|---|---|
| true bias $z_\theta = (0.272,\ -0.151)$ | $0$ | yes ✓ |
| $(1,\ 0)$ | $1.250$ | no |
| $(2.248,\ -1.250)$, which is $\perp g_\theta$ | $0$ | yes |

In general, for a discrete $\mu = \sum_j w_j\delta_{\xi_j}$: $\;\ell_\theta(z) = \sum_j w_j\, g_\theta(\xi_j)\, z(\xi_j)$.

### 4.3 Why "linear functional", and why that matters

- **Functional:** its input is a function, its output is a number (or $p$ numbers).
- **Linear:** $\ell_\theta(a z_1 + b z_2) = a\,\ell_\theta(z_1) + b\,\ell_\theta(z_2)$, because it is a weighted sum or integral of $z$.

**Linearity is what makes §5 possible.** If $z$ is a GP, its values are jointly Gaussian.
A weighted sum of jointly Gaussian values is again Gaussian, and jointly Gaussian with
every $z(x)$. So we can **condition on $\ell_\theta(z)$** with the ordinary Gaussian conditioning
formula, exactly as if it were an observation.

This is familiar from GP regression:

| "observation" of $z$ | linear functional |
|---|---|
| a function value $z(x_i)$ | evaluation at a point |
| a derivative $z'(x)$ | derivative at a point |
| an integral $\int z\, d\mu$ | an unweighted average |
| **$\ell_\theta(z)$** | **a gradient-weighted average** |

The only differences for $\ell_\theta$: its value is not measured but **set to zero**, and the
reason for setting it is the definition of $\theta$, not data.

---

## 5. The orthogonal kernel is Gaussian conditioning

*This section keeps the paper's notation and writes $\theta$. Read it as "for a given candidate":
the same construction is repeated for every candidate $t$, which gives the family $r_t$ of §2.3.*

**Key fact (§4.3).** Linear functionals of a GP are jointly Gaussian with the GP. Let
$z \sim \mathcal{GP}(0, r)$; the scale $\sigma^2$ factors out of everything below. Then
$\big(z(x),\ z(x'),\ \ell_\theta(z)\big)$ is jointly Gaussian with zero mean and

$$
\operatorname{Cov}\big(z(x), z(x')\big) = r(x,x'),\qquad
\operatorname{Cov}\big(\ell_\theta(z), z(x)\big) = h_\theta(x),\qquad
\operatorname{Var}\big(\ell_\theta(z)\big) = \mathbf H_\theta,
$$

$$
h_\theta(x) = \int g_\theta(\xi)\, r(x,\xi)\, d\mu(\xi) \in \mathbb R^p,
\qquad
\mathbf H_\theta = \iint g_\theta(\xi')\, g_\theta(\xi)^\top\, r(\xi',\xi)\, d\mu(\xi')\, d\mu(\xi) \in \mathbb R^{p\times p}.
$$

(Both follow from moving $\operatorname{Cov}$ inside the integral, which is linearity again.)

**In words:**
- $\mathbf H_\theta$ is **the prior variance of $\ell_\theta(z)$**: how far from orthogonal the base prior lets $z$ be.
- $h_\theta(x)$ is **how strongly $\ell_\theta(z)$ covaries with $z$ at the point $x$**.

These are the two quantities any Gaussian conditioning formula needs.

**In the two-point example** (loss #2, $\sigma^2\mathbf R = \tfrac1{25}\begin{pmatrix}1&0.75\\0.75&1\end{pmatrix}$, $g_\theta = (1.250,\ 2.248)$, $\sigma^2$ kept in):

| quantity | discrete formula | value |
|---|---|---|
| $\mathbf H_\theta = \operatorname{Var}(\ell_\theta(z))$ | $g^\top(\sigma^2\mathbf R)\,g$ | $0.433$: under the base prior, $\ell_\theta(z)$ has sd $\approx 0.66$, so it is free to be non-zero |
| $h_\theta(x_i) = \operatorname{Cov}(\ell_\theta(z), z(x_i))$ | $(\sigma^2\mathbf R\, g)_i$ | $(0.117,\ 0.127)$ |
| $r_\theta = r - h_\theta\,\mathbf H_\theta^{-1}h_\theta^\top$ | condition on $\ell_\theta(z)=0$ | $\tfrac1{25}\begin{pmatrix}0.204&-0.113\\-0.113&0.063\end{pmatrix}$ |

The last row is exactly the Plumlee prior for $t = 0.023$ in the §2.4 table.

Condition on the noise-free "observation" $\ell_\theta(z) = \mathbf 0$. The standard Gaussian
conditioning formula gives

$$
\boxed{\; z \mid \ell_\theta(z) = \mathbf 0 \;\sim\; \mathcal{GP}\big(0,\; r_\theta\big),\qquad
r_\theta(x,x') = r(x,x') - h_\theta(x)^\top \mathbf H_\theta^{-1} h_\theta(x') \;}
$$

This is **exactly eq. (6)** of the paper. It is the same operation as conditioning a GP on
integral or derivative observations. The only difference is that the observed value is
zero, and that it is imposed for the definition of $\theta$, not measured.

**Almost-sure orthogonality (Theorem 3).** Under $r_\theta$,

$$
\operatorname{Var}\big(\ell_\theta(z)\big) = \mathbf H_\theta - \mathbf H_\theta\mathbf H_\theta^{-1}\mathbf H_\theta = \mathbf 0
\;\;\Rightarrow\;\; \ell_\theta(z) = \mathbf 0 \text{ with probability one.}
$$

Every sample path satisfies the first-order condition.

**Discrete $\mu$.** Take $\mu = \sum_{j=1}^N w_j\,\delta_{\xi_j}$, e.g. quadrature nodes, a Monte Carlo sample
(paper §4.1), or the data points themselves. With $\mathbf W = \operatorname{diag}(w)$, $\boldsymbol\Gamma_\theta = [g_\theta(\xi_j)^\top]_j$ and
$\mathbf r(x,\Xi) = [r(x,\xi_j)]_j$:

$$
h_\theta(x) = \boldsymbol\Gamma_\theta^\top\mathbf W\,\mathbf r(\Xi,x),
\qquad
\mathbf H_\theta = \boldsymbol\Gamma_\theta^\top\mathbf W\,\mathbf R_{\Xi\Xi}\,\mathbf W\boldsymbol\Gamma_\theta .
$$

When $\Xi$ is the set of data points, the kernel matrix at the data is

$$
\mathbf R_\theta = \mathbf R - \mathbf R\mathbf W\mathbf G_\theta\big(\mathbf G_\theta^\top\mathbf W\mathbf R\mathbf W\mathbf G_\theta\big)^{-1}\mathbf G_\theta^\top\mathbf W\mathbf R,
\qquad\text{so}\qquad \mathbf R_\theta\,(\mathbf W\mathbf G_\theta) = \mathbf 0 .
$$

$\mathbf R_\theta$ has rank $n-p$, and its null space is $\operatorname{span}(\mathbf W\mathbf G_\theta)$. This matches the
two-point example: there, $n=2$ and $p=1$, so the prior covariance is rank 1, a
degenerate ellipse lying on the line $\perp \mathbf W g$.

---

## 6. The orthogonal marginal likelihood

The model is the same as §2, with the kernel replaced:

$$
\mathbf Y\mid t \sim \mathcal N\big(\mathbf f_t,\ \mathbf K_t\big),\qquad \mathbf K_t = \sigma^2\mathbf R_t + v\mathbf I,
$$

$$
\log p(\mathbf Y\mid t,\psi,\sigma^2,v) = -\tfrac12\,\mathbf e_t^\top\mathbf K_t^{-1}\mathbf e_t - \tfrac12\log|\mathbf K_t| - \tfrac n2\log 2\pi,
\qquad \mathbf e_t := \mathbf Y - \mathbf f_t .
$$

There are two differences from standard GP regression: **the kernel depends on the mean
parameter**, and it is **rank-deficient** (in the discrete case on the data points), so
$v > 0$, or jitter, is needed.

### 6.1 The likelihood contains the first-order condition

**Proposition.** Take $\Xi$ = the data points and let $P_t$ be the Euclidean orthogonal projector
onto $\operatorname{span}(\mathbf W\mathbf G_t)$. Then

$$
\mathbf e_t^\top\mathbf K_t^{-1}\mathbf e_t
\;=\; \frac{1}{v}\;\hat{\mathbf m}(t)^\top\big(\mathbf G_t^\top\mathbf W^2\mathbf G_t\big)^{-1}\hat{\mathbf m}(t)
\;+\; (\mathbf I-P_t)\mathbf e_t^{\;\top}\,\mathbf K_t^{-1}\,(\mathbf I-P_t)\mathbf e_t ,
$$

$$
\text{with}\qquad
\hat{\mathbf m}(t) = \mathbf G_t^\top\mathbf W\,\mathbf e_t = \sum_i w_i\,\nabla_t f(x_i,t)\,\big(Y_i - f(x_i,t)\big) = -\tfrac12\,\nabla_t \hat L(t),
$$

where $\hat L(t) = \sum_i w_i (Y_i - f(x_i,t))^2$ is the empirical loss.

*Proof.* $\mathbf R_t\mathbf W\mathbf G_t = \mathbf 0$ gives $\mathbf K_t\mathbf W\mathbf G_t = v\,\mathbf W\mathbf G_t$. So $\operatorname{span}(\mathbf W\mathbf G_t)$ is an
eigenspace of the symmetric matrix $\mathbf K_t$, with eigenvalue $v$. Its orthogonal
complement is therefore also invariant. Split $\mathbf e_t = P_t\mathbf e_t + (\mathbf I-P_t)\mathbf e_t$; the cross terms
vanish, and $\mathbf K_t^{-1}$ acts as $1/v$ on the first piece. Finally,
$\|P_t\mathbf e_t\|^2 = \mathbf e_t^\top\mathbf W\mathbf G_t(\mathbf G_t^\top\mathbf W^2\mathbf G_t)^{-1}\mathbf G_t^\top\mathbf W\mathbf e_t$. $\square$

(Checked numerically on the two-point example. For $p=1$ and $\mathbf W=\mathbf I$, the first term is
$\hat m(t)^2 / (v\,\|g_t\|^2)$.)

**Reading it.**

1. **First term: a penalty on the slope of the empirical least-squares loss**, divided by the
   noise variance. The orthogonal prior gives the GP zero variance along $\mathbf W\mathbf G_t$. Any residual
   in that direction can only be explained by noise, and it is penalised with weight $1/v$.
   The posterior on $t$ concentrates near the stationary points of $\hat L$. This is the step 1c
   plot, built into the likelihood.
2. **Second term: an ordinary GP fit of the residual in the remaining $n-p$ directions.**
   Large biases cost a lot under $\sigma^2\mathbf R_t$. This is what chooses among the stationary points:
   valleys with a small residual beat hilltops and distant valleys.
3. **Noise-free limit** $v\to 0$: the first term forces $\hat{\mathbf m}(t) = \mathbf 0$ exactly, so the posterior lives
   on the stationary set of $\hat L$.
4. **KOH has no first term.** $\mathbf K = \sigma^2\mathbf R + v\mathbf I$ has no special eigenspace along $\mathbf G_t$, so the GP can
   absorb residual along the gradient, paying only the RKHS price set by $\mathbf R$. That is the
   parameter–bias trade-off of §3, and it is why $\hat\theta_{\text{KOH}}$ minimises a kernel-dependent norm.

For a general (non-discrete, or non-data) $\mu$, $\mathbf R_t$ is not exactly singular at the data,
and the first term becomes a soft penalty instead of a $1/v$ one. The mechanism is the same.

---

### 6.2 The GLS score does not see the orthogonal discrepancy

Let $\boldsymbol\Sigma_\varepsilon$ be the noise covariance (here $v\mathbf I$), $\mathbf K_\perp$ the orthogonal
discrepancy covariance at the data, and $\mathbf C = \boldsymbol\Sigma_\varepsilon + \mathbf K_\perp$. Take the loss metric
$\mathbf W = \boldsymbol\Sigma_\varepsilon^{-1}$, so the constraint matrix is $\mathbf A = \boldsymbol\Sigma_\varepsilon^{-1}\mathbf G_t$ and
$\mathbf K_\perp\mathbf A = \mathbf 0$ (§5: conditioning kills the variance of $\mathbf A^\top z$).

**Claim.** $\mathbf G_t^\top\mathbf C^{-1} = \mathbf G_t^\top\boldsymbol\Sigma_\varepsilon^{-1}$.

*Proof.*
$\;\mathbf C\,\boldsymbol\Sigma_\varepsilon^{-1}\mathbf G_t = (\boldsymbol\Sigma_\varepsilon + \mathbf K_\perp)\,\boldsymbol\Sigma_\varepsilon^{-1}\mathbf G_t = \mathbf G_t + \mathbf K_\perp\mathbf A = \mathbf G_t$.
Multiply by $\mathbf C^{-1}$ and transpose: $\boldsymbol\Sigma_\varepsilon^{-1}\mathbf G_t = \mathbf C^{-1}\mathbf G_t$. $\square$

So the GLS estimating equation $\mathbf G_t^\top\mathbf C^{-1}\mathbf e_t = \mathbf 0$ is exactly the weighted least-squares
equation $\mathbf G_t^\top\boldsymbol\Sigma_\varepsilon^{-1}\mathbf e_t = \mathbf 0$: the orthogonal discrepancy does not move the
point estimate. If $\mathbf W \neq \boldsymbol\Sigma_\varepsilon^{-1}$, the middle step gives
$\mathbf G_t + \mathbf K_\perp\boldsymbol\Sigma_\varepsilon^{-1}\mathbf G_t \neq \mathbf G_t$, and the identity fails.

---

## 7. Hyperparameters and inference: what changes

| | standard GP regression | orthogonal calibration |
|---|---|---|
| mean | $m_\beta(x)$ | $f(x,t)$, nonlinear in $t$ |
| kernel | $\sigma^2 r_\psi$ | $\sigma^2 r_{\psi,t}$, built from $r_\psi$ and $\nabla_t f$ |
| fitted by LML | $\beta,\psi,\sigma^2,v$ | $t,\psi,\sigma^2,v$, the same objective with $\mathbf K\to\mathbf K_t$ |
| $\partial\,\text{LML}/\partial t$ | through the mean only | through the mean **and** the kernel; needs $\partial g_t/\partial t$, i.e. second derivatives of $f$ |
| conditioning | $\mathbf K$ full rank | $\mathbf R_t$ may be rank $n-p$; requires $v>0$ |
| prediction of $z(x_0)$ | §1 formulas | the same formulas with $r\to r_t$ |

Options for $t$ (all standard):
- **Type-II ML / MAP:** maximise $\log p(\mathbf Y\mid t,\cdot) + \log\pi(t)$ jointly with $(\psi,\sigma^2,v)$.
- **Full Bayes:** MCMC on $t$. With $\pi(\sigma^2)\propto 1/\sigma^2$, the conditional
  $\sigma^2\mid t, \mathbf z_t \sim \text{Inv-Gamma}\big(n/2,\ \mathbf z_t^\top\mathbf R_t^{-1}\mathbf z_t/2\big)$ gives the paper's Gibbs sampler.
  ($\mathbf R_t^{-1}$ is meant on its range, i.e. as a pseudo-inverse, when $\mathbf R_t$ is singular.)
- **Posterior of the bias:** $\pi(z(x_0)\mid\mathbf Y) = \int \mathcal N\big(a_z(x_0,t), b_z(x_0,t)\big)\,\pi(t\mid\mathbf Y)\,dt$. Estimate it by Monte Carlo over posterior draws of $t$.

---

## 8. Where BO fits: three different GPs

| GP | index variable | models | role |
|---|---|---|---|
| (a) BO surrogate | $t$ | $t \mapsto J(t)$, an expensive objective | chooses where to evaluate next |
| (b) discrepancy GP (this document) | $x$ | $z_t(x)$, conditional on $t$ | defines the likelihood of $t$ |
| (c) emulator of $f$ (KOH, optional) | $(x,t)$ | $f$ itself, when it is too expensive to call | replaces $f$ and $\nabla_t f$ |

They compose. The natural calibration objective is the log posterior

$$
J(t) = \log\pi(t) + \log p(\mathbf Y\mid t,\hat\psi,\hat\sigma^2,\hat v)\qquad\text{(§6, orthogonal kernel inside)}.
$$

Evaluating $J(t)$ needs $f(x_i,t)$ and $\nabla_t f(x_i,t)$ at all $n$ inputs. If $f$ is expensive, $J$ is
an expensive black box in $t$, which is exactly what a BO package optimises with surrogate (a).

*Design suggestion, to discuss:* for plug-and-play use with BO packages, orthocal would
supply (b): the orthogonal kernel $r_{\psi,t}$ and the objective $J(t)$. The BO package would
supply (a) and the acquisition loop.

---

## 9. The confounding report

*Question:* before seeing data, how much of the discrepancy prior could be mistaken for a
change of each parameter? This is the parameter–bias trade-off of §3, measured per parameter.
It uses only the prior, the measure and the model gradient. Code: `ConfoundingReport` in
`two_parameter_core.py`; figure: step 6e.

Work in $\langle a,b\rangle_\mu = \int a\,b\,d\mu$, at a candidate $t$, with

$$
g_k = \partial f(\cdot,t)/\partial t_k,\qquad
\mathbf M = \big[\langle g_j,g_k\rangle_\mu\big],\qquad
\ell(z) = \big[\langle g_k,z\rangle_\mu\big]_k,\qquad
\mathbf H = \operatorname{Var}\,\ell(z)\ \text{under the prior}.
$$

**The report.** If reality changes by $z$, the best fit moves (one Gauss–Newton step) by

$$
\delta t = \mathbf M^{-1}\ell(z),\qquad \operatorname{Cov}(\delta t) = \mathbf M^{-1}\mathbf H\,\mathbf M^{-1}.
$$

The report is $\operatorname{sd}(\delta t_k)$ for each parameter, in parameter units: "a discrepancy drawn from this
prior can move the best fit of $t_k$ by about this much". The other parameters are re-fitted, so
a parameter can inherit confounding from another one through $\mathbf M$. The correlation of $\delta t$ shows
when it does.

*Why not "share of variance along $g_k$"?* With overlapping gradients it misleads. In the toy,
$g_1 = 1$ and $g_2 = x$ overlap. Masking $t_1$ drops the variance along $x$ by about 90%, but most of
that was the constant part, which a re-fit of $t_1$ absorbs anyway. What shifts $t_2$ is $z$ along the
*residual* direction $x - \bar x$, and masking $t_1$ does not touch it: $\operatorname{sd}(\delta t_2)$ stays at 0.137.

Under the mask, $\operatorname{sd}(\delta t_1)$ is not zero: $\delta t_1$ is perfectly correlated with $\delta t_2$ ($\text{corr} = -1$).
That is the ridge $\theta_1(t_2)$ of step 6d: $t_1$ has no confounding of its own, only what it inherits
from $t_2$.

**Reading step 6e.**
- Masking $t_1$ leaves $\operatorname{sd}(\delta t_2)$ untouched. What remains of $\operatorname{sd}(\delta t_1)$ is only inherited from $t_2$
  (corr $= -1$). The mask defines $t_1$ and does nothing for $t_2$.
- The user constraint $z'(0)=0$ reduces $\operatorname{sd}(\delta t_2)$ by about 1% at lengthscale 1.5 and about 16% at
  lengthscale 3. This matches step 6d: the constraint only works if the kernel carries it
  away from $x=0$.

---

## Summary

1. Calibration = GP regression with mean $f(x,\theta)$. Under KOH, $\theta$ is a mean
   hyperparameter, estimated through a kernel-dependent ($\mathbf K^{-1}$-metric) projection.
2. Defining $\theta$ as the $L_2(\mu)$ minimiser imposes $p$ linear constraints on the bias:
   $\int\nabla_\theta f\, z_\theta\, d\mu = \mathbf 0$ (the normal equations).
3. The orthogonal kernel is the base GP **conditioned** on those constraints being zero.
   That is eq. (6), and its sample paths satisfy the constraints almost surely.
4. With this kernel, the LML splits into
   $\tfrac1v\times(\text{squared slope of the empirical loss})$ + (an ordinary GP fit of the rest).
   The likelihood itself enforces the first-order condition.
5. Hyperparameter fitting is unchanged in form. The kernel now depends on $t$ and needs
   $\nabla_t f$, and its LML gradient needs $\nabla^2_t f$.
