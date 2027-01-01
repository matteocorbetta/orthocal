"""
Conditioning on orthogonality, one number at a time
===================================================

The other examples show how to USE orthocal. This one shows the math inside it, on a problem so
small that every matrix fits on the screen: 3 measurements and 1 parameter.

Conditioning a Gaussian on a measurement is familiar: X | Y. orthocal also conditions on the
orthogonality condition, which looks like an integral equal to 0. We will see that this is the
same X | Y, with one more variable in Y. For that we build the FULL covariance matrix, by hand.
orthocal never builds it, because there is a faster way to the same result.

Run with:   uv run --group examples python examples/orthogonality_conditioning/orthogonality_conditioning.py
It shows five figures, and saves them in examples/orthogonality_conditioning/figures/:

    1_covariance.png    the problem, the kernel, and the covariance matrix without orthogonality
    2_add_a.png         the same matrix with one more row and column, for a
    3_plumlee.png       what conditioning on a = 0 does to the covariance of the bias
    4_samples.png       random biases, before and after the measurements, without / with orthogonality
    5_best_t.png        the objective function J, and why orthogonality makes its peak narrow

STEP 1. THE COVARIANCE MATRIX WITHOUT ORTHOGONALITY

We measure y at 3 points x. The model f has one unknown parameter t, and it is not perfect:

    y  =  f(x, t)  +  zeta(x)  +  epsilon          (measurement = model + bias + noise)

Choose a value of t and keep it fixed. Then f is known, and we can subtract it. What remains are
the residuals r:

    r  =  y - f(x, t)  =  zeta + epsilon           (residual = bias + noise)

So there are 6 random variables: the bias at the 3 points (X, what we want to know) and the 3
residuals (Y, what we observe). Before we look at any measurement, all of them have mean 0. Their
covariances are:

    Cov(zeta, zeta) = K             the kernel: the bias is similar at points that are close
    Cov(zeta, r)    = K             r contains zeta, and the noise has nothing to do with zeta
    Cov(r, r)       = K + Sigma     bias plus noise; the noise only adds to the diagonal

Put together, they are one 6 x 6 matrix:

                 zeta      r
        zeta  [   K    |   K         ]
        r     [   K    |   K + Sigma ]

STEP 2. CONDITION ON ORTHOGONALITY

The orthogonality condition says that the bias contains nothing that a small change of t could
explain. We sum over the 3 measured points:

    a  =  sum over the points x of   zeta(x) * df(x, t)/dt   =   0

Here df/dt = 1 at every point, because raising t by 1 °C raises the model by 1 °C everywhere. So

    a  =  zeta1 + zeta2 + zeta3

a is NOT a point x where something is zero. It is a new random variable, a single number, made from
the three biases. Before we condition on it, it can be anything: its variance is not 0. Its
covariances are sums of rows that are already in the matrix. With G the vector of the df/dt:

    Cov(a, zeta)  =  G^T K          the sum of the three rows of zeta
    Var(a)        =  G^T K G        the sum of all the entries of K

This gives a 7 x 7 matrix. Now a is a variable like any other, so we can condition on it with the
usual formula for X | Y. Y is a, and its observed value is 0:

    E(zeta | a = 0)    =  0  +  Cov(zeta, a) Var(a)^-1 (0 - 0)          (observed a - mean of a)
    Cov(zeta | a = 0)  =  K  -  Cov(zeta, a) Var(a)^-1 Cov(a, zeta)

The observed value 0 is in the mean. The covariance does not contain it: it would be the same if we
had observed a = 3. The covariance says that a cannot vary, and the mean says that its value is 0.

This is the covariance of Plumlee (2017), r_theta = r - h^T H^-1 h. We compute it in both ways, and
the numbers are the same. Every row of the result sums to 0 and the mean is 0: now only biases with
zeta1 + zeta2 + zeta3 = 0 are possible. We have not used the measurements yet.

STEP 3. SAMPLES FROM THE POSTERIOR

Now we also condition on the residuals, with the same formula. Y is r, and its observed values are
the residuals of step 1:

    zeta | a = 0, r = (1, 2, 2)          the posterior of the bias, with orthogonality

To see what this distribution believes, we draw random biases from it. With mean m and covariance C,
a sample is

    m  +  U sqrt(D) z          where C = U D U^T, and z are independent standard normal numbers

Usually one takes the Cholesky factor of C instead of U sqrt(D). Here that fails: no sample may
move along zeta1 + zeta2 + zeta3, so C has an eigenvalue equal to 0. The eigenvectors do not mind.

To draw curves and not only 3 dots, we add the bias at 61 more heights to the matrix. They are
variables like the others. But a is still the sum over the 3 MEASURED points only.

STEP 4. THE BEST t

Until now t was fixed at 20 °C, a guess. Now we try many t. Each one gives other residuals r(t),
and we ask how plausible they are, BEFORE we condition on them:

    J(t)  =  log p( r(t) )              without orthogonality:  r ~ N(0, K + Sigma)
    J(t)  =  log p( r(t) | a = 0 )      with orthogonality:     r ~ N(0, r_theta + Sigma)

J is the objective function: the log marginal likelihood of the measurements (plus the log prior
of t, which we leave out: here all t count the same). The best t has the highest J.

The sum of the residuals shows what orthogonality changes. A wrong t shifts all the residuals, so
their sum is far from 0. Is that plausible? It depends on the variance of the sum:

    without orthogonality     Var(a) + noise  =  5.697 + 0.03     a large sum is normal: the bias
                                                                  can make it
    with orthogonality        0      + noise  =          0.03     only the noise can make it, so a
                                                                  large sum means that t is wrong
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import torch
from figures import Figures
from torch import Tensor

torch.set_default_dtype(torch.double)


# ---- the model to fit -----------------------------------------------------------------
class WaterTank:
    """The model: the water in a tank is well mixed, so its temperature is t at every height.

        f(x, t)  =  t          x: height, from 0 (bottom) to 1 (top).     t: temperature in °C

    The real tank is a little warmer at the top. No t can explain that, so there is a bias.
    """

    def run(self, x: Tensor, t: float) -> Tensor:
        return torch.full_like(x, t)

    def gradient(self, x: Tensor, t: float) -> Tensor:
        """df/dt: how much the model changes at each x, if t grows by 1."""
        return torch.ones_like(x)


# ---- what we expect of the bias, before the measurements --------------------------------
class BiasPrior:
    """A Gaussian process with mean 0 and the squared exponential kernel:

        k(x, x')  =  sd^2 exp( -(x - x')^2 / (2 lengthscale^2) )
    """

    sd = 1.0                # °C, the typical size of the bias
    lengthscale = 0.5       # how far we must move in x before the bias really changes

    def kernel(self, x1: Tensor, x2: Tensor) -> Tensor:
        distance = x1[:, None] - x2[None, :]                        # every pair of points
        return self.sd**2 * torch.exp(-0.5 * (distance / self.lengthscale) ** 2)


# ---- the full covariance matrix ---------------------------------------------------------
class JointGaussian:
    """Several random variables with one mean vector and one covariance matrix.

    blocks    which rows (and columns) of the matrix belong to which variable
    """

    def __init__(self, names: list[str], blocks: dict[str, slice], mean: Tensor, matrix: Tensor):
        self.names, self.blocks, self.mean, self.matrix = names, blocks, mean, matrix

    def covariance(self, one: str, other: str) -> Tensor:
        """One block of the matrix, for example Cov(zeta, r)."""
        return self.matrix[self.blocks[one], self.blocks[other]]

    def with_weighted_sum(self, name: str, of: str, weights: Tensor) -> JointGaussian:
        """Add one variable: the sum of weights * (the variables in the block `of`).

        A weighted sum of Gaussians is Gaussian, so the larger set is still a joint Gaussian. Its
        covariances are the same weighted sum, of the rows that are already in the matrix."""
        n = len(self.matrix)
        row = weights @ self.matrix[self.blocks[of]]                # Cov(sum, everything)
        variance = weights @ self.covariance(of, of) @ weights      # Var(sum)
        matrix = torch.zeros(n + 1, n + 1)
        matrix[:n, :n] = self.matrix
        matrix[n, :n] = matrix[:n, n] = row
        matrix[n, n] = variance
        mean = torch.cat([self.mean, (weights @ self.mean[self.blocks[of]])[None]])
        return JointGaussian([*self.names, name], {**self.blocks, name: slice(n, n + 1)},
                             mean, matrix)

    def given(self, name: str, value: Tensor) -> JointGaussian:
        """X | Y = value, where Y is the LAST block and X is everything before it.

            mean        =  mean X   +  Cov(X, Y) Var(Y)^-1 (value - mean Y)
            covariance  =  Cov(X)   -  Cov(X, Y) Var(Y)^-1 Cov(Y, X)
        """
        Y = self.blocks[name]
        X = slice(0, Y.start)
        gain = torch.linalg.solve(self.matrix[Y, Y], self.matrix[Y, X]).T   # Cov(X, Y) Var(Y)^-1
        return JointGaussian(
            self.names[X], {k: b for k, b in self.blocks.items() if k != name},
            self.mean[X] + gain @ (value - self.mean[Y]),
            self.matrix[X, X] - gain @ self.matrix[Y, X])

    def log_density(self, name: str, value: Tensor) -> Tensor:
        """log p(Y = value), for one block Y. We do not condition: we ask how plausible it is."""
        C, gap = self.covariance(name, name), value - self.mean[self.blocks[name]]
        return -0.5 * (gap @ torch.linalg.solve(C, gap) + torch.logdet(C)
                       + len(gap) * math.log(2 * math.pi))

    def sample(self, n: int, seed: int = 0) -> Tensor:
        """n random draws of all the variables, one per row."""
        D, U = torch.linalg.eigh(self.matrix)
        D = torch.where(D > 1e-12 * D.max(), D, 0.0)                # rounding errors are not variance
        z = torch.randn(n, len(D), generator=torch.Generator().manual_seed(seed))
        return self.mean + (z * D.sqrt()) @ U.T

    def __str__(self) -> str:
        return table(self.matrix, self.names)


class BiasAndResiduals(JointGaussian):
    """Step 1: the bias and the residuals together, built block by block."""

    def __init__(self, x: Tensor, prior: BiasPrior, noise_sd: float):
        K = prior.kernel(x, x)
        Sigma = noise_sd**2 * torch.eye(len(x))
        matrix = torch.cat([
            torch.cat([K, K], dim=1),                               # row of zeta
            torch.cat([K, K + Sigma], dim=1),                       # row of r
        ])
        names = [f"{v}{i}" for v in ("ζ", "r") for i in "₁₂₃"]
        super().__init__(names, {"ζ": slice(0, 3), "r": slice(3, 6)}, torch.zeros(6), matrix)


class BiasCurveAndResiduals(JointGaussian):
    """Step 3: the same variables, plus the bias at the points `fine`, to draw it as a curve."""

    def __init__(self, fine: Tensor, x: Tensor, prior: BiasPrior, noise_sd: float):
        points, m, n = torch.cat([fine, x]), len(fine), len(x)
        K, cross = prior.kernel(points, points), prior.kernel(points, x)
        Sigma = noise_sd**2 * torch.eye(n)
        matrix = torch.cat([
            torch.cat([K, cross], dim=1),                           # rows of the curve and of zeta
            torch.cat([cross.T, prior.kernel(x, x) + Sigma], dim=1),    # row of r
        ])
        names = [f"curve{i}" for i in range(m)] + [f"{v}{i}" for v in ("ζ", "r") for i in "₁₂₃"]
        blocks = {"curve": slice(0, m), "ζ": slice(m, m + n), "r": slice(m + n, m + 2 * n)}
        super().__init__(names, blocks, torch.zeros(m + 2 * n), matrix)


# ---- the same thing, as written in the paper ----------------------------------------------
class PlumleeKernel:
    """The covariance of an orthogonal bias, in the notation of Plumlee (2017):

        r_theta(x, x')  =  r(x, x')  -  h(x)^T H^-1 h(x')

        h(x)  =  sum over xi of           df(xi)/dt r(xi, x)                =  Cov(a, zeta(x))
        H     =  sum over xi and xi' of   df(xi)/dt r(xi, xi') df(xi')/dt   =  Var(a)

    Here r(x, x') is the kernel of BiasPrior, not the residuals. In the paper the sums are
    integrals over x. orthocal sums over the measured points xi.
    """

    def __init__(self, prior: BiasPrior, xi: Tensor, gradient: Tensor):
        self.r, self.xi, self.gradient = prior.kernel, xi, gradient
        self.H = gradient @ self.r(xi, xi) @ gradient

    def h(self, x: Tensor) -> Tensor:
        return self.gradient @ self.r(self.xi, x)

    def correction(self, x1: Tensor, x2: Tensor) -> Tensor:
        """h(x)^T H^-1 h(x'). There is one parameter, so H is a number."""
        return torch.outer(self.h(x1), self.h(x2)) / self.H

    def __call__(self, x1: Tensor, x2: Tensor) -> Tensor:
        return self.r(x1, x2) - self.correction(x1, x2)


# ---- how good is a value of t? ------------------------------------------------------------
class ObjectiveFunction:
    """J(t): how plausible the measurements are, if t is the parameter of the model.

    joint        bias and residuals before the measurements, without orthogonality
    orthogonal   whether to condition on a = 0
    """

    def __init__(self, model: WaterTank, x: Tensor, y: Tensor, joint: JointGaussian,
                 orthogonal: bool):
        self.model, self.x, self.y, self.joint = model, x, y, joint
        self.orthogonal = orthogonal

    def residuals(self, t: float) -> Tensor:
        return self.y - self.model.run(self.x, t)

    def before(self, t: float) -> JointGaussian:
        """What we believe before the measurements. In general the gradient changes with t, so a = 0
        must be imposed again at each t. In this simple model the gradient is always 1."""
        if not self.orthogonal:
            return self.joint
        G = self.model.gradient(self.x, t)
        return self.joint.with_weighted_sum("a", of="ζ", weights=G).given("a", torch.zeros(1))

    def __call__(self, t: float) -> Tensor:
        return self.before(t).log_density("r", self.residuals(t))

    def bias(self, t: float) -> JointGaussian:
        """The posterior of the bias at this t."""
        return self.before(t).given("r", self.residuals(t))


def table(matrix: Tensor, names: list[str]) -> str:
    head = "        " + "".join(f"{name:>8}" for name in names)
    rows = (f"    {name:<4}" + "".join(f"{v:8.3f}" for v in row)
            for name, row in zip(names, matrix))
    return "\n".join([head, *rows])


# ---- the example ------------------------------------------------------------------------
class OrthogonalityConditioning:
    def __init__(self):
        self.model = WaterTank()
        self.x = torch.tensor([0.0, 0.5, 1.0])                      # heights
        self.y = torch.tensor([21.0, 22.0, 22.0])                   # °C, the measurements
        self.noise_sd = 0.1                                         # °C

        self.t = 20.0                                               # °C, a first guess
        self.r = self.y - self.model.run(self.x, self.t)            # the residuals

        self.prior = BiasPrior()
        # step 1: the bias and the residuals
        self.joint = BiasAndResiduals(self.x, self.prior, self.noise_sd)
        # step 2: add a, the left side of the orthogonality condition, then condition on a = 0
        self.G = self.model.gradient(self.x, self.t)
        self.with_a = self.joint.with_weighted_sum("a", of="ζ", weights=self.G)
        self.orthogonal = self.with_a.given("a", torch.zeros(1))
        self.plumlee = PlumleeKernel(self.prior, self.x, self.G)
        # step 3: the same two lines with the bias as a curve, then condition on the residuals too
        self.fine = torch.linspace(0, 1, 61)
        self.before = BiasCurveAndResiduals(self.fine, self.x, self.prior, self.noise_sd)
        self.before_orthogonal = self.before.with_weighted_sum(
            "a", of="ζ", weights=self.G).given("a", torch.zeros(1))
        self.after = self.before.given("r", self.r)
        self.after_orthogonal = self.before_orthogonal.given("r", self.r)
        # step 4: J at many t, without and with orthogonality
        self.T = torch.linspace(18, 25, 701)
        self.objectives = {
            name: ObjectiveFunction(self.model, self.x, self.y, self.before, orthogonal)
            for name, orthogonal in (("without", False), ("with", True))}
        self.J = {name: torch.stack([J(t.item()) for t in self.T])
                  for name, J in self.objectives.items()}

    def best_t(self, name: str) -> tuple[float, float, float]:
        """The t with the highest J, and the 95% range. J is a parabola here, so the 95% range is
        where J is less than 1.96^2 / 2 = 1.92 below its maximum."""
        J = self.J[name]
        plausible = self.T[J > J.max() - 1.92]
        return self.T[J.argmax()].item(), plausible.min().item(), plausible.max().item()

    def main(self) -> None:
        print("STEP 1. The covariance matrix without orthogonality\n")
        print(f"residuals at t = {self.t:.0f} °C:  r = {self.r.tolist()}\n")
        print(self.joint)

        print("\n\nSTEP 2. Condition on orthogonality\n")
        print("the matrix with a = ζ₁ + ζ₂ + ζ₃ as one more variable:\n")
        print(self.with_a)
        K_orthogonal = self.orthogonal.covariance("ζ", "ζ")
        print("\ncovariance of the bias, given a = 0:\n")
        print(table(K_orthogonal, self.joint.names[:3]))
        largest = (K_orthogonal - self.plumlee(self.x, self.x)).abs().max()
        print(f"\nlargest difference from Plumlee's equation:  {largest:.0e}")
        row_sums = K_orthogonal @ self.G
        print(f"largest sum of a row:                        {row_sums.abs().max():.0e}")

        print("\n\nSTEP 3. Samples from the posterior\n")
        for name, posterior in (("without", self.after), ("with", self.after_orthogonal)):
            zeta = posterior.blocks["ζ"]
            mean, sd = posterior.mean[zeta], posterior.matrix.diagonal()[zeta].sqrt()
            a = posterior.sample(1000)[:, zeta] @ self.G
            print(f"bias {name} orthogonality, given r = (1, 2, 2):")
            print("    ζ₁, ζ₂, ζ₃:             " + ",  ".join(
                f"{m:.3f} ± {2 * s:.3f}" for m, s in zip(mean, sd)))
            print(f"    a, in 1000 samples:     from {a.min():.3f} to {a.max():.3f}\n")

        print("\nSTEP 4. The best t\n")
        print("the sum of the residuals, in standard deviations, and J:\n")
        print("                      without orthogonality       with orthogonality")
        print("       t     sum          sum / sd        J         sum / sd        J")
        for t in (20.0, 21.0, 21.667, 23.0):
            r_sum = self.objectives["with"].residuals(t).sum()
            line = f"  {t:6.2f} {r_sum:7.2f}"
            for J in self.objectives.values():
                sd = J.before(t).covariance("r", "r").sum().sqrt()
                line += f"   {abs(r_sum / sd):15.1f} {J(t):8.1f}"
            print(line)
        print()
        for name in self.J:
            print("best t, bias {:<7} orthogonality:  {:.2f} °C   (95%: {:.2f} to {:.2f})".format(
                name, *self.best_t(name)))
        print(f"mean of the measurements:              {self.y.mean():.2f} °C\n")
        Figures(self).save_all()
        plt.show()


if __name__ == "__main__":
    OrthogonalityConditioning().main()
