"""
Step 6 -- Two parameters: orthogonalise one, keep the other physical
====================================================================

The question: what does the mask S_perp do to the definition of the "best"
parameter?

* Pure Plumlee (S_perp = all parameters): theta minimises the loss over
  BOTH t1 and t2. Both orthogonality conditions hold at theta:
      m_1(theta) = int 1 * z dmu = 0      (no average bias)
      m_2(theta) = int x * z dmu = 0      (no bias trend along x)
  The slope theta2 is then a compromise over [0, 4]: NOT the physical slope.

* Masked (S_perp = {t1}): the slope t2 is physical, the offset t1 is a
  tuning knob. For each slope t2 the loss defines the offset:
      theta1(t2) = argmin over t1 of L(t1, t2)
  and only m_1 = 0 holds. At the physical slope t2 = zeta'(0) this gives
  the masked target (theta1(0.65), 0.65).

  Note: theta1(0.65) is NOT the offset of the tangent line, zeta(0) = 1.
  The offset is defined by the loss, not by physics.

This piece is plots only. Nothing about the prior on z yet: next pieces
build the masked orthogonal kernel, then add the user constraint z'(0) = 0.

Run with:   uv run --group examples python examples/studies/unified_formulation/step6_two_parameters.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from section32_core import (
    COLOR_KOH,
    COLOR_LOSS1,
    COLOR_LOSS2,
    COLOR_TEXT,
    FIGURE_DIR,
    GaussianProcessPrior,
    ProfileSigma2,
    Sigma2Treatment,
)
from two_parameter_core import (
    ConfoundingReport,
    ParameterMask,
    TwoParameterToy,
    orthogonality_functionals,
)

# One colour per CANDIDATE LINE in this toy (identity, used in every panel).
COLOR_THETA = COLOR_LOSS2     # aqua   -- theta: best fit over both parameters
COLOR_PHYS = COLOR_LOSS1      # orange -- the physical (tangent) line
COLOR_MASKED = COLOR_KOH      # blue   -- masked target: physical slope + loss offset


class Step6:
    """Plots that introduce the two-parameter toy and the effect of the mask."""

    def __init__(self, toy: TwoParameterToy):
        self.toy = toy
        self.lines = [   # (label, t, colour, linestyle)
            ("θ: best fit over t1 AND t2  (S⊥ = all)", toy.theta, COLOR_THETA, "-"),
            ("physical: tangent at x = 0", toy.t_physical, COLOR_PHYS, "--"),
            ("masked target: θ1(t2 = 0.65), t2 = 0.65  (S⊥ = {t1})",
             toy.theta_masked, COLOR_MASKED, "-."),
        ]

    # ------------------------------------------------------------------ panels
    def _panel_reality(self, ax) -> None:
        toy, x = self.toy, np.linspace(0, 4, 401)
        ax.plot(x, toy.reality(x), color=COLOR_TEXT, lw=2.5, label="reality ζ(x)")
        for label, t, color, ls in self.lines:
            ax.plot(x, toy.model.f(x, t), color=color, ls=ls, lw=2, label=label)
        ax.errorbar(toy.X, toy.Y, yerr=2 * toy.NOISE_SD, fmt="o", ms=6, color="black",
                    mfc="white", capsize=2, label="data Y (±2 sd), none at x = 0")
        ax.set(xlabel="x", ylabel="output", title="(a) Reality, data, and three straight lines")
        ax.legend(fontsize=8, loc="upper left")

    def _panel_bias(self, ax) -> None:
        toy, x = self.toy, np.linspace(0, 4, 401)
        ax.axhline(0, color="#999999", lw=1)
        for label, t, color, ls in self.lines:
            ax.plot(x, toy.reality(x) - toy.model.f(x, t), color=color, ls=ls, lw=2)
        ax.set(xlabel="x", ylabel="z_t(x) = ζ(x) − f(x, t)",
               title="(b) The discrepancy each line leaves behind")
        # the two orthogonality conditions, in words
        ax.text(0.02, 0.03,
                "m1 = ∫ 1·z dμ = 0   ⇔ the bias averages to zero\n"
                "m2 = ∫ x·z dμ = 0   ⇔ the bias has no linear trend\n"
                "θ: both hold.  masked: only m1.  physical: neither.",
                transform=ax.transAxes, fontsize=8, va="bottom",
                bbox=dict(facecolor="white", edgecolor="#cccccc"))

    def _panel_loss(self, ax) -> None:
        toy = self.toy
        t1 = np.linspace(0.0, 1.6, 241)
        t2 = np.linspace(0.0, 0.8, 241)
        T1, T2 = np.meshgrid(t1, t2)
        L = np.array([[toy.loss(np.array([a, b])) for a in t1] for b in t2])
        cs = ax.contour(T1, T2, L, levels=np.geomspace(L.min() * 1.5, L.max(), 12),
                        colors="#aaaaaa", linewidths=0.8)
        ax.clabel(cs, fontsize=6, fmt="%.3f")

        # the conditional best fit theta1(t2): the valley floor of L along t1
        profile = np.array([toy.loss.theta_perp(b, toy.mask) for b in t2])
        ax.plot(profile[:, 0], profile[:, 1], color=COLOR_MASKED, lw=1.5, alpha=0.6,
                label="θ1(t2): best offset for each slope (m1 = 0)")
        ax.axhline(toy.t_physical[1], color=COLOR_PHYS, lw=1, ls=":",
                   label="physical slope t2 = ζ'(0)")
        markers = ["o", "s", "D"]
        for (label, t, color, _), m in zip(self.lines, markers):
            ax.plot(*t, marker=m, ms=9, color=color, mec="white", mew=1.5, ls="none",
                    label=label.split(":")[0])
        ax.set(xlabel=self.toy.model.names[0], ylabel=self.toy.model.names[1],
               title="(c) The loss L(t1, t2) and where each target sits")
        ax.legend(fontsize=8, loc="lower left")

    # ------------------------------------------------------------------ figure
    def overview(self) -> Figure:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))
        self._panel_reality(axes[0])
        self._panel_bias(axes[1])
        self._panel_loss(axes[2])
        fig.suptitle("Step 6a - Two-parameter toy: f(x, t) = t1 + t2·x fitted to a bending "
                     "reality on [0, 4] (μ uniform)", fontsize=12)
        fig.tight_layout()
        return fig

    # ---------------------------------------------------- 6b: priors on z
    def priors(self, n_samples: int = 400, n_shown: int = 6, seed: int = 0) -> Figure:
        """Samples of z under each mask, and where they land in (ell1, ell2).

        Row 1: sample curves z(x), with the +-2 sd band of the prior.
        Row 2: every sample reduced to two numbers, its two orthogonality
               functionals (ell1(z), ell2(z)). Conditioning on a functional
               = 0 squeezes the cloud onto that axis. The three target lines
               of 6a are marked by the same two numbers of THEIR discrepancy:
               a target is possible under a prior only if its point is inside
               that prior's cloud.
        """
        toy = self.toy
        x = toy.measure.xi
        rng = np.random.default_rng(seed)
        both = orthogonality_functionals(toy.model, toy.measure, toy.theta,
                                         ParameterMask((True, True)))
        fig, axes = plt.subplots(2, 3, figsize=(18, 10), height_ratios=[1, 1.1])
        clouds = {}
        for col, (name, mask) in enumerate(toy.MASKS.items()):
            prior = GaussianProcessPrior(toy.prior_kernel(mask, toy.theta))
            Z = prior.sample(x, n_samples, rng)
            sd = np.sqrt(np.clip(np.diag(prior.covariance(x)), 0, None))
            clouds[name] = np.column_stack([ell(Z, x) for ell in both])

            ax = axes[0, col]
            ax.fill_between(x, -2 * sd, 2 * sd, color="#dddddd", label="±2 sd of the prior")
            for z in Z[:n_shown]:
                ax.plot(x, z, color="#555555", lw=1)
            ax.axhline(0, color="#999999", lw=0.8)
            ax.set(xlabel="x", ylabel="z(x)", ylim=(-1.1, 1.1), title=f"{name}\nsamples of z")
            ax.legend(fontsize=8, loc="upper right")

        lim = 1.15 * max(np.abs(np.vstack(list(clouds.values()))).max(),
                         max(np.abs(toy.loss.mismatch(t)).max() for _, t, _, _ in self.lines))
        for col, (name, cloud) in enumerate(clouds.items()):
            ax = axes[1, col]
            ax.axhline(0, color="#999999", lw=0.8)
            ax.axvline(0, color="#999999", lw=0.8)
            ax.plot(cloud[:, 0], cloud[:, 1], "o", ms=3, color="#555555", alpha=0.35,
                    label=f"{n_samples} prior samples")
            for (label, t, color, _), m in zip(self.lines, ["o", "s", "D"]):
                ax.plot(*toy.loss.mismatch(t), marker=m, ms=10, color=color, mec="white",
                        mew=1.5, ls="none", label=f"bias of {label.split(':')[0]}")
            ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal",
                   xlabel="ℓ1(z) = ∫ 1·z dμ   (average bias)",
                   ylabel="ℓ2(z) = ∫ x·z dμ   (bias trend)",
                   title=f"{name}\neach sample as (ℓ1, ℓ2)")
            ax.legend(fontsize=8, loc="upper left")
        fig.suptitle("Step 6b - The prior on z under each mask  (base kernel: squared "
                     f"exponential, σ² = {toy.base_kernel.sigma2}, lengthscale = "
                     f"{toy.base_kernel.lengthscale})", fontsize=12)
        fig.tight_layout()
        return fig

    def print_priors(self) -> None:
        toy = self.toy
        x = toy.measure.xi
        print("\n  Prior on z under each mask (on the 401-point grid of mu):")
        print(f"  {'':32s} {'#functionals':>12s} {'rank of K':>10s}   H")
        for name, mask in toy.MASKS.items():
            k = toy.prior_kernel(mask, toy.theta)
            lam = np.linalg.eigvalsh(k(x, x))
            rank_base = int(np.sum(np.linalg.eigvalsh(toy.base_kernel(x, x)) > 1e-9))
            rank = int(np.sum(lam > 1e-9))
            H = k.H() if k.functionals else np.zeros((0, 0))
            print(f"  {name:32s} {len(k.functionals):12d} {rank:5d}/{rank_base:<4d}  "
                  f"{np.array2string(H, precision=4)}")
        # linear model => the gradient, hence the kernel, does not depend on t
        mask = toy.MASKS["pure Plumlee  (S⊥ = {t1, t2})"]
        diff = np.abs(toy.prior_kernel(mask, toy.theta)(x, x)
                      - toy.prior_kernel(mask, toy.t_physical)(x, x)).max()
        print(f"  max |r_t(theta) - r_t(physical)| = {diff:.1e}   (linear model: same kernel "
              "for every t)")

    # ------------------------------------------- 6c: add the user knowledge
    def _user_priors(self):
        """(name, kernel) for the three priors compared in 6c, all built at t = theta.

        (The model is linear, so the kernel does not depend on t anyway.)
        """
        toy, user = self.toy, self.toy.USER_KNOWLEDGE
        masked = ParameterMask((True, False))
        return [
            ("masked  (S⊥ = {t1})", toy.prior_kernel(masked, toy.theta)),
            ("masked + user:  z'(0) = 0", toy.prior_kernel(masked, toy.theta, user)),
            ("K&O'H + user:  z'(0) = 0\n(Brynjarsdóttir & O'Hagan style)",
             toy.prior_kernel(None, toy.theta, user)),
        ]

    def _target_coordinates(self, t: np.ndarray) -> tuple[float, float]:
        """(ell2, z'(0)) of the discrepancy z_t = zeta - f(., t) of a target line."""
        toy, x = self.toy, self.toy.measure.xi
        z = toy.reality(x) - toy.model.f(x, t)
        return float(toy.loss.mismatch(t)[1]), float(toy.USER_KNOWLEDGE[0](z, x))

    def user_knowledge(self, n_samples: int = 400, n_shown: int = 6, seed: int = 0) -> Figure:
        """Samples of z with and without the user constraint z'(0) = 0.

        Bottom row: each sample as (ell2(z), z'(0)) = (bias trend, bias slope
        at 0). The user constraint squeezes the cloud onto z'(0) = 0, and with
        it the targets whose discrepancy has the wrong slope at 0.
        """
        toy, x = self.toy, self.toy.measure.xi
        rng = np.random.default_rng(seed)
        ell2 = orthogonality_functionals(toy.model, toy.measure, toy.theta,
                                         ParameterMask((False, True)))[0]
        slope0 = toy.USER_KNOWLEDGE[0]
        targets = [(label, self._target_coordinates(t), color)
                   for label, t, color, _ in self.lines]

        fig, axes = plt.subplots(2, 3, figsize=(18, 10), height_ratios=[1, 1.1])
        for col, (name, kernel) in enumerate(self._user_priors()):
            prior = GaussianProcessPrior(kernel)
            Z = prior.sample(x, n_samples, rng)
            sd = np.sqrt(np.clip(np.diag(prior.covariance(x)), 0, None))

            ax = axes[0, col]
            ax.fill_between(x, -2 * sd, 2 * sd, color="#dddddd", label="±2 sd of the prior")
            for z in Z[:n_shown]:
                ax.plot(x, z, color="#555555", lw=1)
            ax.axhline(0, color="#999999", lw=0.8)
            ax.set(xlabel="x", ylabel="z(x)", ylim=(-1.1, 1.1), title=f"{name}\nsamples of z")
            ax.legend(fontsize=8, loc="upper right")

            ax = axes[1, col]
            ax.axhline(0, color="#999999", lw=0.8)
            ax.axvline(0, color="#999999", lw=0.8)
            ax.plot(ell2(Z, x), slope0(Z, x), "o", ms=3, color="#555555", alpha=0.35,
                    label=f"{n_samples} prior samples")
            for (label, (a, b), color), m in zip(targets, ["o", "s", "D"]):
                ax.plot(a, b, marker=m, ms=10, color=color, mec="white", mew=1.5, ls="none",
                        label=f"bias of {label.split(':')[0]}")
            ax.set(xlim=(-2.3, 1.3), ylim=(-1.0, 1.0),
                   xlabel="ℓ2(z) = ∫ x·z dμ   (bias trend)",
                   ylabel="z'(0)   (bias slope at x = 0)",
                   title=f"{name}\neach sample as (ℓ2, z'(0))")
            ax.legend(fontsize=8, loc="upper left")
        fig.suptitle("Step 6c - Adding the user knowledge z'(0) = 0  "
                     "(\"the model's slope is exact at x = 0\")", fontsize=12)
        fig.tight_layout()
        return fig

    def print_user_knowledge(self, n_samples: int = 400, seed: int = 0) -> None:
        toy, x = self.toy, self.toy.measure.xi
        rng = np.random.default_rng(seed)
        both = orthogonality_functionals(toy.model, toy.measure, toy.theta,
                                         ParameterMask((True, True)))
        slope0 = toy.USER_KNOWLEDGE[0]
        print("\n  User knowledge z'(0) = 0, checked on prior samples:")
        print(f"  {'':34s} {'max|ℓ1|':>9s} {'sd ℓ2':>7s} {'max|z′(0)|':>11s}   H")
        for name, kernel in self._user_priors():
            Z = GaussianProcessPrior(kernel).sample(x, n_samples, rng)
            H = np.array2string(kernel.H(), precision=4).replace("\n", "")
            print(f"  {name.splitlines()[0]:34s} {np.abs(both[0](Z, x)).max():9.1e} "
                  f"{both[1](Z, x).std():7.3f} {np.abs(slope0(Z, x)).max():11.1e}   {H}")
        print("\n  Where each target's discrepancy sits:   (ℓ2, z'(0))")
        for label, t, _, _ in self.lines:
            a, b = self._target_coordinates(t)
            print(f"    {label.split(':')[0]:16s} ({a:+.3f}, {b:+.3f})")

    def run(self) -> None:
        toy = self.toy
        print("\n" + "=" * 78)
        print("STEP 6 - Two parameters: the mask S_perp")
        print("=" * 78)
        print(f"  reality  zeta(x) = {toy.reality.offset} + {toy.reality.slope0} x "
              f"/ (1 + x/{toy.reality.scale})")
        print("  model    f(x, t) = t1 + t2 x,   mu = uniform on [0, 4]\n")
        print(f"  {'':56s} {'t1':>7s} {'t2':>7s} {'L(t)':>9s}   m(t) = (m1, m2)")
        for label, t, _, _ in self.lines:
            m = toy.loss.mismatch(t)
            print(f"  {label[:56]:56s} {t[0]:7.3f} {t[1]:7.3f} {toy.loss(t):9.5f}"
                  f"   ({m[0]:+.1e}, {m[1]:+.1e})")
        FIGURE_DIR.mkdir(exist_ok=True)
        self.overview().savefig(FIGURE_DIR / "step6a_two_parameter_toy.png", dpi=130)
        self.print_priors()
        self.priors().savefig(FIGURE_DIR / "step6b_priors_by_mask.png", dpi=130)
        self.print_user_knowledge()
        self.user_knowledge().savefig(FIGURE_DIR / "step6c_user_knowledge.png", dpi=130)


class Step6Posterior:
    """6d: the posterior pi(t1, t2 | Y) under four priors, in two data settings.

    Setting A is the toy as above: data from x = 0.5, lengthscale 1.5.
    Setting B moves the first input to x = 0.1 and doubles the lengthscale,
    so the knowledge "z'(0) = 0" reaches the data.

    Why the user constraint can be weak (A): the marginal likelihood prefers
    SMALL discrepancies (Occam's razor, through the log-determinant). The
    physical slope needs a large discrepancy (about -1.7 at x = 4), the best
    fit needs a tiny one. And z'(0) = 0 only says the bias is flat AT x = 0;
    with a short lengthscale and no data there, the bias can bend before the
    first observation, so the constraint barely touches the likelihood.
    """

    T1 = np.linspace(-0.5, 2.0, 301)   # fine: the masked posteriors are thin ridges
    T2 = np.linspace(-0.4, 1.2, 101)

    def __init__(self, setups: list[tuple[str, TwoParameterToy]], treatment: Sigma2Treatment):
        self.setups = setups
        self.treatment = treatment
        self.posteriors = {
            (setup, name): toy.posterior(mask, user, treatment, self.T1, self.T2)
            for setup, toy in setups
            for name, (mask, user) in toy.posterior_priors().items()
        }

    def _panel(self, ax, toy: TwoParameterToy, post) -> None:
        T1, T2 = np.meshgrid(self.T1, self.T2)
        l95, l50 = post.hpd_levels((0.95, 0.5))
        ax.contourf(T1, T2, post.density, levels=[l95, l50, post.density.max() * 1.01],
                    colors=["#cfcfcf", "#7a7a7a"])
        ax.contour(T1, T2, post.density, levels=[l95, l50], colors="#444444", linewidths=0.8)
        ax.axhline(toy.t_physical[1], color=COLOR_PHYS, lw=1, ls=":")
        for t, color, m in [(toy.theta, COLOR_THETA, "o"), (toy.t_physical, COLOR_PHYS, "s"),
                            (toy.theta_masked, COLOR_MASKED, "D")]:
            ax.plot(*t, marker=m, ms=8, color=color, mec="white", mew=1.2, ls="none")
        ax.set(xlim=(self.T1[0], self.T1[-1]), ylim=(self.T2[0], self.T2[-1]),
               xlabel=toy.model.names[0])

        # marginal of t2, drawn on the right edge, sharing the t2 axis
        side = ax.inset_axes([1.0, 0.0, 0.22, 1.0], sharey=ax)
        g, d = post.marginal(1)
        side.fill_betweenx(g, 0, d, color="#9a9a9a")
        side.axhline(toy.theta[1], color=COLOR_THETA, lw=1.2)
        side.axhline(toy.t_physical[1], color=COLOR_PHYS, lw=1.2, ls=":")
        side.set_xticks([])
        side.tick_params(labelleft=False)
        for s in ("top", "right", "bottom"):
            side.spines[s].set_visible(False)

    def figure(self) -> Figure:
        names = list(self.setups[0][1].posterior_priors())
        fig, axes = plt.subplots(len(self.setups), len(names), figsize=(22, 10.5),
                                 squeeze=False)
        for r, (setup, toy) in enumerate(self.setups):
            for c, name in enumerate(names):
                post = self.posteriors[(setup, name)]
                self._panel(axes[r, c], toy, post)
                mean, sd, lo, hi = post.summary(1)
                axes[r, c].set_title(f"{name}\nt2 = {mean:.2f} ± {sd:.2f},  95% [{lo:.2f}, {hi:.2f}]",
                                     fontsize=10)
            axes[r, 0].set_ylabel(f"{setup}\n\n{toy.model.names[1]}")

        handles = [
            plt.Line2D([], [], marker="o", color=COLOR_THETA, ls="none", ms=8,
                       label="θ: best fit (t2 = 0.19)"),
            plt.Line2D([], [], marker="s", color=COLOR_PHYS, ls="none", ms=8,
                       label="physical tangent (t2 = 0.65)"),
            plt.Line2D([], [], marker="D", color=COLOR_MASKED, ls="none", ms=8,
                       label="masked target"),
            plt.Rectangle((0, 0), 1, 1, color="#7a7a7a", label="50% posterior region"),
            plt.Rectangle((0, 0), 1, 1, color="#cfcfcf", label="95% posterior region"),
            plt.Rectangle((0, 0), 1, 1, color="#9a9a9a", label="right strip: marginal of t2"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=9, frameon=False)
        fig.suptitle(f"Step 6d - Posterior π(t1, t2 | Y),  σ² handled by: {self.treatment.label}",
                     fontsize=12)
        fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=4.0)
        return fig

    def run(self) -> None:
        print("\n  Posterior of (t1, t2)   [σ²: " + self.treatment.label + "]")
        print(f"  {'setting':10s} {'prior':22s} {'mode (t1, t2)':>15s}   "
              f"{'t1 mean±sd':>12s}   {'t2 mean±sd':>12s}   t2 95% interval")
        for (setup, name), post in self.posteriors.items():
            m = post.mode()
            m1, s1, _, _ = post.summary(0)
            m2, s2, lo, hi = post.summary(1)
            print(f"  {setup.split(':')[0]:10s} {name:22s} ({m[0]:5.2f}, {m[1]:5.2f})   "
                  f"{m1:5.2f}±{s1:4.2f}     {m2:5.2f}±{s2:4.2f}    [{lo:.2f}, {hi:.2f}]")
        FIGURE_DIR.mkdir(exist_ok=True)
        self.figure().savefig(FIGURE_DIR / "step6d_posterior_t1_t2.png", dpi=130)


class Step6Confounding:
    """6e: the confounding report, from the prior alone (no data needed).

    For each parameter and each prior on z: how far a discrepancy drawn from
    the prior could push the best fit of that parameter, sd(delta t_k)
    (two_parameter_core.ConfoundingReport). It depends on the base kernel,
    the measure mu, the model gradient and the constraints -- NOT on the data.
    Only the lengthscale differs between settings A and B here.
    """

    COLOR_T = ("#257de0", "#f47230")   # categorical slots 1, 2: t1, t2

    def __init__(self, setups: list[tuple[str, TwoParameterToy]]):
        self.setups = setups
        self.reports = {
            (setup, name): ConfoundingReport(toy.model, toy.measure, toy.theta,
                                             toy.prior_kernel(mask, toy.theta, user))
            for setup, toy in setups
            for name, (mask, user) in toy.posterior_priors().items()
        }

    def figure(self) -> Figure:
        names = list(self.setups[0][1].posterior_priors())
        fig, axes = plt.subplots(1, len(self.setups), figsize=(16, 5), squeeze=False,
                                 sharey=True)
        pos = np.arange(len(names))
        for c, (setup, toy) in enumerate(self.setups):
            ax = axes[0, c]
            sd = np.array([self.reports[(setup, n)].shift_sd() for n in names])  # (priors, p)
            for k in range(sd.shape[1]):
                bars = ax.bar(pos + (k - 0.5) * 0.36, sd[:, k], width=0.34,
                              color=self.COLOR_T[k], label=toy.model.names[k])
                ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
            ax.set_xticks(pos, [n.replace("  ", "\n") for n in names], fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(setup, fontsize=10)
            ax.legend(fontsize=8, frameon=False)
        axes[0, 0].set_ylabel("sd(δt_k): how far the discrepancy alone\n"
                              "can move the best fit (parameter units)")
        fig.suptitle("Step 6e - Confounding report (prior only, no data)", fontsize=12)
        fig.tight_layout()
        return fig

    def run(self) -> None:
        print("\n  Confounding report (prior only): sd of the best-fit shift δt = M⁻¹ ℓ(z)")
        print(f"  {'setting':22s} {'prior':22s} {'sd δt1':>8s} {'sd δt2':>8s} {'corr':>6s}")
        for (setup, name), rep in self.reports.items():
            sd, corr = rep.shift_sd(), rep.shift_corr()[0, 1]
            print(f"  {setup:22s} {name:22s} {sd[0]:8.3f} {sd[1]:8.3f} {corr:6.2f}")
        FIGURE_DIR.mkdir(exist_ok=True)
        self.figure().savefig(FIGURE_DIR / "step6e_confounding_report.png", dpi=130)


def main() -> None:
    Step6(TwoParameterToy()).run()
    Step6Posterior(
        setups=[
            ("A: data from x = 0.5, lengthscale 1.5", TwoParameterToy()),
            ("B: data from x = 0.1, lengthscale 3", TwoParameterToy(x_first=0.1, lengthscale=3.0)),
        ],
        treatment=ProfileSigma2(),
    ).run()
    Step6Confounding(
        setups=[
            ("A: lengthscale 1.5", TwoParameterToy()),
            ("B: lengthscale 3", TwoParameterToy(lengthscale=3.0)),
        ],
    ).run()
    plt.show()


if __name__ == "__main__":
    main()
