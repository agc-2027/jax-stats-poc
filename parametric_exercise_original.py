# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Parametric fits and discrete profiling in JAX
#
# *The original, pre-framework version of `parametric_exercise.ipynb`, kept with its own benchmarks. The main
# notebook reproduces the same exercise with framework-style code (a `Model` of channels and processes from which the
# likelihood, Asimov data and toys derive) at no performance cost.*
#
# A proof of concept that reproduces CMS Combine's
# [parametric-model exercise](https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/v11.1.0/tutorial2023/parametric_exercise/)
# (H→γγ, parts 1–6: model building, fits, systematics and impacts, toys/bias studies,
# **discrete profiling** and a multi-signal, two-category model with impacts, plus the exercise's extensions:
# binned fits, Asimov scans and the saturated goodness-of-fit test) entirely in JAX,
# with the `ever*` stack:
#
# | package | provides |
# |---|---|
# | [evermore](https://github.com/pfackeldey/evermore) | parameters (`Parameter`, `NormalParameter`), priors/constraints, lnN modifiers |
# | [paramore](https://github.com/maxgalli/paramore) | parametric pdfs (`BasePDF`, `Gaussian`, `Exponential`, `SumPDF`) |
# | [everwillow](https://github.com/MoAly98/everwillow) | fits (`ew.fit`, optimistix minimisers), parameter bounds (`MinuitTransform`), `State`, uncertainties |
#
# Everything the exercise needs that is **not** in those packages is implemented in
# section 0 of this notebook, in a few hackable lines each:
#
# 1. pdfs: an analytic-integral `Exponential`, `Chebychev`, `MultiPdf` (RooMultiPdf), and `GenericPdf` (RooGenericPdf)
#    normalised **numerically** with RooFit's own integrator, differentiable and vmappable — as paramore `BasePDF`s;
# 2. an extended, *weighted* NLL (unbinned events or bin centres + counts, exactly like RooFit/Combine);
# 3. glue between evermore parameters and everwillow fits where **fixing parameters is data**
#    (a mask), so one compiled fit serves fits, scans, stat-only scans, impacts and toys, and all of them `vmap`;
# 4. profile-likelihood intervals (`singles`) and impacts, vectorised;
# 5. discrete profiling in three interchangeable ways (exact envelope, RooFit's loop, Combine's loop), chosen
#    with `DISCRETE_METHOD` in the first code cell; all of them jittable and vmappable.
#
# Every fit is a pure, jittable function; scans, toys, pdf-index envelopes and impacts are
# `jax.vmap`s of that function. Native Combine v11.1 results (produced by
# `benchmarks/bench_combine.py`) are overlaid wherever available, and the timing comparison
# against Combine, combine-jax and pyhs3 is at the bottom.
#
# One change to a package was needed: everwillow's `fit` now gives the optimiser a flat parameter vector
# (compile time was quadratic in the number of parameters); see the end of the notebook and `UPSTREAM.md`.
# Run with `pixi run lab` (data: `pixi run fetch-data`).

# %%
import itertools
import json
import os
import time
from collections import namedtuple
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp

if "JAX_ENABLE_X64" not in os.environ:
    jax.config.update("jax_enable_x64", True)

import evermore as evm
import everwillow as ew
import everwillow.statelib as sl
import hist
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import optimistix as optx
import paramore as pm
import uproot
from everwillow.parameters.transforms import MinuitTransform
from everwillow.uncertainty import hessian_matrix
from flax import nnx

hep.style.use("CMS")
# the CMS style's fonts are sized for 10 x 10 inch figures: scale them to ours
plt.rcParams.update(
    {
        "figure.figsize": (8, 6),
        "font.size": 14,
        "axes.labelsize": 16,
        "axes.titlesize": 16,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 12,
    }
)

# How parts 5 and 6 profile the discrete background-function choice (DISCRETE_PROFILING.md):
#   "exact"   - fit every combination of functions fully and take the minimum (the method's definition)
#   "roofit"  - RooFit's RooMinimizer loop: change one index at a time, full fits, until nothing improves
#   "combine" - Combine's CascadeMinimizer loop: one index at a time with POIs/nuisances frozen, then a full fit
# Re-running the whole notebook reproduces every result with the chosen method (the environment variable
# DISCRETE_METHOD overrides it, e.g. `DISCRETE_METHOD=combine pixi run execute`).
DISCRETE_METHOD = os.environ.get("DISCRETE_METHOD", "exact")
assert DISCRETE_METHOD in ("exact", "roofit", "combine"), DISCRETE_METHOD

DATA = Path("data")
REF = Path("results/combine_reference.json")
combine_ref = json.loads(REF.read_text()) if REF.exists() else {}  # native Combine outputs (optional)
print(jax.__version__, jax.devices(), f"discrete profiling: {DISCRETE_METHOD}")


def timed(fn, *args, n=5):
    """Run once to compile, then return (output, mean wall time in s) over `n` calls."""
    jax.block_until_ready(fn(*args))
    t0 = time.perf_counter()
    for _ in range(n):
        out = jax.block_until_ready(fn(*args))
    return out, (time.perf_counter() - t0) / n


# %% [markdown]
# ## 0. Building blocks
#
# ### 0.1 Data
#
# The exercise's ROOT files are read with uproot. A dataset is a dict of weighted points
# `{"x": ..., "w": ...}`: unbinned events (`w` = event weights) or a histogram (`x` = bin centres,
# `w` = counts). RooFit and Combine evaluate a continuous pdf at the bin centres of a `RooDataHist`,
# so one likelihood covers both cases.

# %%
LO, HI = 100.0, 180.0  # CMS_hgg_mass range
SIDEBANDS = ((100.0, 115.0), (135.0, 180.0))
NBINS = 320  # 0.25 GeV bins, as in the exercise's RooDataHist
XS = {"ggH": 48.58, "VBF": 3.782}  # pb
BR_GAMGAM = 2.7e-3
LUMI = 138000.0  # pb^-1


def load(fname, tree):
    with uproot.open(DATA / fname) as f:
        a = f[tree].arrays(["CMS_hgg_mass", "weight"], library="np")
    # the branches are float32: cast, or weakly-typed parameter values would silently compute in float32
    return {"x": jnp.asarray(a["CMS_hgg_mass"], dtype=float), "w": jnp.asarray(a["weight"], dtype=float)}


def to_hist(data, nbins=NBINS):
    h = hist.Hist.new.Reg(nbins, LO, HI, name="m").Weight()
    return h.fill(np.asarray(data["x"]), weight=np.asarray(data["w"]))


def binned(data, nbins=NBINS):
    h = to_hist(data, nbins)
    return {"x": jnp.asarray(h.axes[0].centers), "w": jnp.asarray(h.values())}


def unit_mean_weights(data):
    """Rescale event weights to unit mean. A weighted fit's minimum (and its SumW2 sandwich
    covariance) is invariant under w -> c w, but MC weights of O(1e-8) make the NLL O(1e-3), which
    defeats an absolute convergence tolerance."""
    return {"x": data["x"], "w": data["w"] / jnp.mean(data["w"])}


def in_sidebands(data):
    x = np.asarray(data["x"])
    keep = np.zeros_like(x, dtype=bool)
    for a, b in SIDEBANDS:
        keep |= (x >= a) & (x <= b)
    return {k: v[keep] for k, v in data.items()}


# %% [markdown]
# ### 0.2 PDFs
#
# paramore pdfs are `nnx.Pytree`s holding parameter *values*; they are built inside the
# likelihood from the current parameters, normalise themselves with `integrate()` and are
# combined with `pm.SumPDF`. We add what the exercise needs:
#
# * `Exponential`: paramore's `Exponential` (`exp(-λx)`) with the **analytic** integral
#   (paramore integrates numerically with `quadgk`). RooFit's `RooExponential(x, α)` is `λ = -α`.
#   The `α → 0` limit is handled with the safe-`where` pattern, so gradients stay finite.
# * `Chebychev`: `RooChebychev`, `1 + Σ cᵢ Tᵢ(x')` with `x'` the observable range mapped onto
#   [-1, 1], analytic integral (`∫Tₙ = (Tₙ₊₁/(n+1) − Tₙ₋₁/(n−1))/2`).
# * `MultiPdf`: `RooMultiPdf`. The active pdf is chosen by an integer `index` that is **traced
#   data**, not structure: changing it never recompiles, and `vmap` over it fits all alternatives
#   at once. Its `penalty` is Combine's correction, `0.5 × (number of floating parameters)` of the
#   active pdf, added to the NLL.
# * `GenericPdf`: `RooGenericPdf`, any expression normalised numerically (below). The exercise's power law is one.


# %%
class Exponential(pm.Exponential):
    """paramore's exp(-λx) with the analytic integral over [lower, upper]."""

    def integrate(self, lower=None, upper=None):
        lower = self.lower if lower is None else lower
        upper = self.upper if upper is None else upper
        c = -self.lambd
        small = jnp.abs(c) < 1e-9
        safe = jnp.where(small, 1.0, c)
        return jnp.where(small, upper - lower, jnp.exp(c * lower) * jnp.expm1(c * (upper - lower)) / safe)


class Chebychev(pm.BasePDF):
    """RooChebychev: 1 + sum_i c_i T_i(x'), x' in [-1, 1] over the full observable range."""

    def __init__(self, coefs, lower, upper):
        self.coefs = jnp.asarray(coefs)
        self.lower = jnp.asarray(lower)
        self.upper = jnp.asarray(upper)

    def _t(self, x):
        return (2.0 * x - (self.lower + self.upper)) / (self.upper - self.lower)

    def _chebyshev(self, t, n):
        """T_0 ... T_n at t (recurrence T_{k+1} = 2t T_k - T_{k-1})."""
        ts = [jnp.ones_like(t), t]
        for _ in range(n - 1):
            ts.append(2.0 * t * ts[-1] - ts[-2])
        return ts

    def unnormalized_prob(self, x):
        ts = self._chebyshev(self._t(x), self.coefs.shape[0])
        return 1.0 + sum(c * tk for c, tk in zip(self.coefs, ts[1:], strict=False))

    def _primitive(self, t):
        n = self.coefs.shape[0]
        ts = self._chebyshev(t, n + 1)
        prim = [t, 0.5 * t * t] + [0.5 * (ts[k + 1] / (k + 1) - ts[k - 1] / (k - 1)) for k in range(2, n + 1)]
        return prim[0] + sum(c * p for c, p in zip(self.coefs, prim[1:], strict=True))

    def integrate(self, lower=None, upper=None):
        lower = self.lower if lower is None else lower
        upper = self.upper if upper is None else upper
        half_range = 0.5 * (self.upper - self.lower)
        return half_range * (self._primitive(self._t(upper)) - self._primitive(self._t(lower)))


class MultiPdf(pm.BasePDF):
    """RooMultiPdf: the pdf selected by a (traced) integer index, plus Combine's penalty."""

    def __init__(self, pdfs, index, n_params, correction=0.5):
        self.pdfs = nnx.data(list(pdfs))
        self.index = jnp.asarray(index)
        self.n_params = jnp.asarray(n_params, dtype=float)
        self.correction = correction
        self.lower, self.upper = pdfs[0].lower, pdfs[0].upper

    def prob(self, x):
        # every alternative is evaluated and the active one is gathered: no branches, no retrace
        return jnp.stack([p.prob(x) for p in self.pdfs])[self.index]

    @property
    def penalty(self):
        return self.correction * self.n_params[self.index]


# %% [markdown]
# #### Numerical integration
#
# `GenericPdf` is `RooGenericPdf`: any `jnp` expression `formula(x, params)` (`params` are RooFit's `@1, @2, …`),
# normalised **numerically**, as RooFit normalises every pdf without an analytic integral. `romberg` is RooFit's
# default integrator, `RooIntegrator1D`, step for step (combine-jax ports the same one): trapezoid refinements
# that each halve the step, polynomial extrapolation of the last five estimates to zero step, and a stop once the
# extrapolation's error is below 10⁻⁷ (absolute or relative), after at most 20 refinements.
#
# * **jit / vmap**: the refinements are a `lax.while_loop`; each evaluates its new points in fixed chunks of 8
#   (masked), so all shapes are static whatever the number of points.
# * **AD**: a loop that stops on a data-dependent condition cannot be reverse-differentiated, so `romberg` has a
#   `custom_jvp` (as in combine-jax): forward-mode AD runs through the same loop, giving the exact derivative of
#   the estimate at the refinement where it stopped (the stopping decision is piecewise constant), and the rule
#   hands reverse mode that Jacobian; the limits get the Leibniz rule. Gradients, Hessians and their `vmap`s work
#   as for any other pdf.
#
# The exercise's power law, `RooGenericPdf("TMath::Power(@0,@1)")`, is `GenericPdf(power_law, [pow_1], ...)`.

# %%
ROMBERG_EPS = 1e-7  # RooNumIntConfig: epsAbs = epsRel
ROMBERG_STEPS = 20  # RooIntegrator1D: maxSteps
ROMBERG_CHUNK = 8  # integrand points per vectorised chunk (smooth pdfs converge after 5–7 refinements, ≤ 32 points)
ROMBERG_H = (1.0, 0.25, 0.0625, 0.015625, 0.00390625)  # relative h² of the last five refinements


def _trapezoid(f, params, a, b, level, previous):
    """RooFit's addTrapezoids: refinement 1 is one trapezoid, refinement n adds 2ⁿ⁻² midpoints to the previous."""
    n = jnp.left_shift(1, jnp.maximum(level - 2, 0))
    step = (b - a) / n

    def chunk(i, total):
        k = i * ROMBERG_CHUNK + jnp.arange(ROMBERG_CHUNK)
        x = a + (jnp.minimum(k, n - 1) + 0.5) * step  # masked points stay inside [a, b], so their AD is finite
        return total + jnp.sum(jnp.where(k < n, f(x, params), 0.0))

    midpoints = jax.lax.fori_loop(0, (n + ROMBERG_CHUNK - 1) // ROMBERG_CHUNK, chunk, jnp.zeros(()))
    return jnp.where(level == 1, 0.5 * (b - a) * (f(a, params) + f(b, params)), 0.5 * (previous + step * midpoints))


def _extrapolate(s):
    """RooFit's extrapolate: Neville's polynomial through the last five estimates at h = 0, and its last correction."""
    c, d = list(s), list(s)
    value, error = s[-1], 0.0
    for m in range(1, 5):
        for i in range(5 - m):
            den = (c[i + 1] - d[i]) / (ROMBERG_H[i] - ROMBERG_H[i + m])
            d[i], c[i] = ROMBERG_H[i + m] * den, ROMBERG_H[i] * den
        error = d[4 - m]
        value = value + error
    return value, error


def _refine(f, params, a, b, level, s):
    """Slide the window of the last five estimates by one refinement."""
    return jnp.concatenate([s[1:], _trapezoid(f, params, a, b, level, s[-1])[None]])


def _romberg_adaptive(f, params, a, b):
    """The integral, the number of refinements used and whether the extrapolation converged."""

    def step(state):
        level, s, _, _ = state
        level = level + 1
        s = _refine(f, params, a, b, level, s)
        value, error = _extrapolate(s)
        done = (level >= 5) & (jnp.abs(error) <= jnp.maximum(ROMBERG_EPS, ROMBERG_EPS * jnp.abs(value)))
        return level, s, jnp.where(done, value, s[-1]), done  # not converged: the last trapezoid sum, like RooFit

    init = (jnp.asarray(0), jnp.zeros(5), jnp.zeros(()), jnp.asarray(False))
    level, _, value, done = jax.lax.while_loop(lambda st: (st[0] < ROMBERG_STEPS) & ~st[3], step, init)
    return value, level, done


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def romberg(f, params, lower, upper):
    """∫ f(x, params) dx over [lower, upper] with RooFit's RooIntegrator1D. `f` must be a pure function of
    (x, params): values it closes over are not differentiated."""
    return _romberg_adaptive(f, params, lower, upper)[0]


@romberg.defjvp
def _romberg_jvp(f, primals, tangents):
    params, lower, upper = primals
    dparams, dlower, dupper = tangents

    def estimate(p):
        value = _romberg_adaptive(f, p, lower, upper)[0]
        return value, value

    # forward mode through the loop (one pass); only `jac @ dparams` is linear, so reverse mode works too
    jac, value = jax.jacfwd(estimate, has_aux=True)(params)
    return value, jac @ dparams + f(upper, params) * dupper - f(lower, params) * dlower


class GenericPdf(pm.BasePDF):
    """RooGenericPdf: `formula(x, params)`, any jnp expression, normalised numerically with `integrator`."""

    def __init__(self, formula, params, lower, upper, integrator=romberg):
        self.formula = formula
        self.integrator = integrator
        self.params = jnp.atleast_1d(jnp.asarray(params, dtype=float))
        self.lower = jnp.asarray(lower)
        self.upper = jnp.asarray(upper)

    def unnormalized_prob(self, x):
        return self.formula(x, self.params)

    def integrate(self, lower=None, upper=None):
        lower = self.lower if lower is None else lower
        upper = self.upper if upper is None else upper
        return self.integrator(self.formula, self.params, lower, upper)


def power_law(x, p):
    """The exercise's RooGenericPdf("TMath::Power(@0,@1)")."""
    return jnp.power(x, p[0])


# %% [markdown]
# #### Numerical integration: RooFit's numbers, and the cost
#
# `romberg` against RooFit's own integrals of the power law (`benchmarks/roofit_integrals.py`, ROOT 6.40) and the
# closed form; then gradient and Hessian of `log ∫` against the closed form; then the cost of the normalisation
# plus its gradient, once and vmapped over 1000 exponents, for `romberg`, the closed form, paramore's default
# (`BasePDF.integrate`: quadax's adaptive Gauss–Kronrod `quadgk`) and a fixed 32-node Gauss–Legendre rule
# (fast, but without an error estimate).

# %%
roofit_integrals = json.loads(Path("results/roofit_integrals.json").read_text())


def exact_power_integral(f, params, lower, upper):
    """Closed form of ∫ x^p dx (p ≠ -1), with the integrators' signature."""
    q = params[0] + 1.0
    return (upper**q - lower**q) / q


GL_X, GL_W = np.polynomial.legendre.leggauss(32)


def gauss_legendre(f, params, lower, upper):
    """Fixed 32-node Gauss–Legendre rule (no error estimate)."""
    half = 0.5 * (upper - lower)
    return half * jnp.sum(GL_W * f(lower + half * (GL_X + 1.0), params))


def quadgk(f, params, lower, upper):
    """paramore's default normalisation (quadax quadgk)."""
    return pm.BasePDF.integrate(GenericPdf(f, params, lower, upper), lower, upper)


print(f"RooFit {roofit_integrals['root']}: {roofit_integrals['integrator']}, eps {roofit_integrals['eps_rel']:g}")
print(f"{'p':>10s}  {'range':12s} {'|romberg/RooFit - 1|':>21s} {'|RooFit/exact - 1|':>19s}")
both = jax.jit(lambda p, a, b: (romberg(power_law, p, a, b), exact_power_integral(power_law, p, a, b)))
for rec in roofit_integrals["integrals"]:
    ours, exact = both(jnp.array([rec["p"]]), rec["lower"], rec["upper"])
    rng = f"[{rec['lower']:.0f}, {rec['upper']:.0f}]"
    print(
        f"{rec['p']:>10.6f}  {rng:12s} {abs(float(ours) / rec['integral'] - 1):>21.1e} {abs(rec['integral'] / float(exact) - 1):>19.1e}"
    )


def log_norm(p, integrator):
    return jnp.log(GenericPdf(power_law, p, LO, HI, integrator).integrate())


print(
    f"\n{'p':>10s}  {'Δ log∫':>8s} {'Δ d/dp':>8s} {'Δ d²/dp²':>8s}   (romberg vs closed form; derivatives of log∫ relative)"
)
for p in (-9.0, -6.491257, -3.0, -0.5):
    ours = [f(p, romberg) for f in (log_norm, jax.grad(log_norm), jax.hessian(log_norm))]
    exact = [f(p, exact_power_integral) for f in (log_norm, jax.grad(log_norm), jax.hessian(log_norm))]
    diffs = [abs(float(ours[0] - exact[0]))] + [
        abs(float(o) / float(e) - 1) for o, e in zip(ours[1:], exact[1:], strict=True)
    ]
    print(f"{p:>10.6f}  " + " ".join(f"{d:>8.0e}" for d in diffs))

print(f"\n{'normalisation + gradient':34s} {'once':>9s} {'×1000 (vmap)':>13s} {'compile':>8s}")
exponents = jnp.linspace(-7.0, -5.0, 1000)
for name, integrator in {
    "closed form": exact_power_integral,
    "romberg (RooIntegrator1D)": romberg,
    "quadax quadgk (paramore default)": quadgk,
    "Gauss–Legendre, 32 nodes": gauss_legendre,
}.items():
    once = jax.jit(jax.value_and_grad(lambda p, i=integrator: log_norm(p, i)))
    batch = jax.jit(jax.vmap(jax.value_and_grad(lambda p, i=integrator: log_norm(p, i))))
    t0 = time.perf_counter()
    jax.block_until_ready((once(-6.5), batch(exponents)))
    compile_s = time.perf_counter() - t0
    _, t_once = timed(once, -6.5, n=1000)
    _, t_batch = timed(batch, exponents, n=20)
    print(f"{name:34s} {t_once * 1e6:>6.1f} µs {t_batch * 1e3:>10.2f} ms {compile_s:>7.2f} s")

# %% [markdown]
# `romberg` gives RooFit's integrals to the last bit (≤ 2×10⁻¹⁶), including where RooFit's own estimate is off the
# exact integral, by 1.5×10⁻⁶ at the best-fit exponent (its extrapolation error estimate is optimistic there and stops
# after 5 refinements). With `GenericPdf` the power law therefore has Combine's normalisation, not the exact one,
# and its gradients and Hessians are exact derivatives of that normalisation.
#
# Cost: ≈ 1.4× the closed form per normalisation + gradient, 15× under `vmap` (tens of power evaluations instead of
# one). paramore's default `quadgk` is 20× slower than `romberg` per call and ≈ 500× under `vmap`, where its adaptive
# interval bookkeeping does not batch. Fits with the power law (parts 4–6) take 5–40% longer than with the closed
# form; the part-6 2D scan, for example, 11.3 s instead of 9.5 s.
#
# RooFit itself has an analytic power law (`RooPowerSum`); the exercise writes it as a `RooGenericPdf` formula,
# which RooFit can only integrate numerically.


# %% [markdown]
# ### 0.3 Likelihood
#
# The extended NLL of a `pm.SumPDF` with yields `νₖ`:
# $$-\log L = \sum_k \nu_k - \sum_i w_i \log \sum_k \nu_k\, p_k(x_i) \;+\; \tfrac12\sum_j\theta_j^2 .$$
# paramore's `create_extended_nll` counts events with `len(data)` (no weights) and adds `1e-8` inside
# the log, so we write the weighted version (an upstream candidate). The Gaussian constraints come from
# evermore's priors (`evm.loss.get_log_probs`), and datacard `lnN` columns are evermore modifiers whose
# asymmetric interpolation is identical to Combine's `ProcessNormalization`.


# %%
def extended_nll(pdfs, yields, data):
    """Weighted extended NLL; `data` are events or bin centres with counts as weights."""
    model = pm.SumPDF(pdfs, yields, lower=LO, upper=HI)
    nu = sum(yields)
    # a negative density (e.g. a Chebychev polynomial during a line search) is outside the model's
    # domain: clamp, which acts like RooFit's "maximum FCN" wall and lets the line search back off
    return nu - jnp.sum(data["w"] * jnp.log(jnp.maximum(nu * model.prob(data["x"]), 1e-300)))


def shape_nll(pdf, data, ranges=((LO, HI),)):
    """Weighted (non-extended) NLL of a pdf normalised over `ranges` (e.g. the sidebands)."""
    norm = sum(pdf.integrate(a, b) for a, b in ranges)
    return -jnp.sum(data["w"] * jnp.log(pdf.unnormalized_prob(data["x"]) / norm))


def constraint_nll(params):
    """-log of all parameter priors (0.5 θ² per evm.NormalParameter)."""
    return -evm.util.sum_over_leaves(evm.loss.get_log_probs(params))


def lnN(params, kappas):
    """Datacard lnN column -> composed evermore modifier; κ or (κ_down, κ_up) per nuisance."""
    mods = [
        params[n].scale_log_asymmetric(up=k[1], down=k[0]) if isinstance(k, tuple) else params[n].scale_log_symmetric(k)
        for n, k in kappas.items()
    ]
    return evm.modifier.Compose(*mods)


def scaled(modifier, value):
    """Apply a modifier to a scalar yield."""
    return modifier(jnp.atleast_1d(value))[0]


# parameter shorthands (Combine's default ranges: lnN θ ∈ [-7, 7], param nuisances keep their workspace range)
def free(value, lower, upper):
    return evm.Parameter(value, lower=lower, upper=upper)


def nuisance(lower=-7.0, upper=7.0):
    return evm.NormalParameter(0.0, lower=lower, upper=upper)


def const(value):
    return evm.Parameter(value, frozen=True)


# %% [markdown]
# ### 0.4 Fitting: evermore parameters → everwillow
#
# `Likelihood` wraps an `nll(params, data)` written against a dict of evermore parameters.
# It splits the dynamic parameters (`nnx.split`) into an everwillow `State`, derives
# `MinuitTransform` bounds from the parameter metadata and fits with `ew.fit`, using optimistix's DFP
# quasi-Newton minimiser with exact AD gradients. MIGRAD (Minuit2's `DavidonErrorUpdator`) uses DFP's update but
# switches to BFGS's whenever δᵀγ > γᵀVγ (Fletcher's rule). Pass `solver=` to use another optimistix minimiser
# (BFGS gives the same results here).
#
# **Fixing parameters is data.** everwillow's `fixed=` partitions the state, which makes the *set*
# of fixed parameters part of the compiled program. Here a condition is a pair of `State`s
# (`mask`, `value`): masked parameters are replaced by their value inside the NLL (their gradient
# is zero, so the optimiser never moves them). Hence one compiled fit serves the global fit, POI
# scans, stat-only scans (all nuisances frozen) and impacts (each nuisance in turn), and
# `jax.vmap` works over the values *and* over which parameters are fixed.

# %%
Fit = namedtuple("Fit", ["values", "nll", "success", "state"])
Fit.__doc__ = """A fit result: `values` (name -> fitted physical value), `nll`, `success` and the everwillow `state`
(for warm starts). Namedtuples are pytrees, so fits can be returned from `jit` and stacked by `vmap`."""

Condition = namedtuple("Condition", ["mask", "value"])
Condition.__doc__ = """Which parameters are fixed (`mask`, a `State` of booleans) and to what (`value`, a `State`).
Both are data (they may be traced), so the set of fixed parameters can change without recompiling."""


class Likelihood:
    """evermore parameters + an NLL -> jittable, vmappable everwillow fits."""

    def __init__(self, nll, params, *, solver=None, max_steps=2000):
        self.params = params
        graphdef, dynamic, static = nnx.split(params, evm.filter.is_dynamic_parameter, ...)
        self.init = sl.State.from_pytree(dynamic)
        self.names = [k.removesuffix(".value") for k in self.init]
        self.bounds = sl.State.from_pytree(
            {
                (n, "value"): MinuitTransform(float(params[n].lower), float(params[n].upper))
                for n in self.names
                if params[n].lower is not None
            }
        )
        self._free = sl.State.from_pytree(jax.tree.map(lambda _: False, dynamic))
        self._zero = sl.State.from_pytree(jax.tree.map(jnp.zeros_like, dynamic))
        self.solver = solver or optx.DFP(rtol=1e-6, atol=1e-6)
        self.max_steps = max_steps

        def fn(values, obs):
            data, cond = obs
            values = jax.tree.map(jnp.where, cond.mask.to_pytree(), cond.value.to_pytree(), values)
            return nll(nnx.merge(graphdef, values, static), data)

        self.fn = fn
        self.fit = jax.jit(self._fit)

    # conditions -------------------------------------------------------------------------
    def cond(self, cond=None, **fixed):
        """Condition with parameters fixed to values (values may be traced, e.g. under vmap)."""
        cond = Condition(self._free, self._zero) if cond is None else cond
        keys = {f"{n}.value": v for n, v in fixed.items()}
        return Condition(
            sl.update(cond.mask, updates=dict.fromkeys(keys, True)),
            sl.update(cond.value, updates={k: jnp.asarray(v, dtype=float) for k, v in keys.items()}),
        )

    def fix_selected(self, cond, onehot, value):
        """Condition with the parameter picked by `onehot` (booleans over `self.names`, may be traced) fixed to
        `value`: which parameter is fixed is data too, so it can be vmapped (impacts)."""
        cond = self.cond() if cond is None else cond
        keys = [f"{n}.value" for n in self.names]
        return Condition(
            sl.update(cond.mask, updates={k: cond.mask[k] | onehot[i] for i, k in enumerate(keys)}),
            sl.update(cond.value, updates={k: jnp.where(onehot[i], value, cond.value[k]) for i, k in enumerate(keys)}),
        )

    def freeze(self, names, fit, cond=None):
        """Fix `names` at their values in `fit` (e.g. stat-only: nuisances at their best fit)."""
        return self.cond(cond, **{n: fit.values[n] for n in names})

    # fits -------------------------------------------------------------------------------
    def _inside(self, state):
        """Nudge values strictly inside their bounds: a fitted value can round onto a bound
        (MinuitTransform maps the real line onto the *closed* interval), and everwillow refuses
        to unwrap a boundary value when it is used to warm-start the next fit."""
        updates = {}
        for key, t in self.bounds.items():
            # 1e-9 of the range in float64; a few float32 ulps in float32, where 1e-9 rounds onto the bound
            eps = max(1e-9, 8 * jnp.finfo(jnp.result_type(state[key])).eps) * (t.upper - t.lower)
            updates[key] = jnp.clip(state[key], t.lower + eps, t.upper - eps)
        return sl.update(state, updates=updates)

    def _fit(self, data, cond=None, init=None):
        cond = self.cond() if cond is None else cond
        res = ew.fit(
            self.fn,
            self._inside(self.init if init is None else init),
            (data, cond),
            bounds=self.bounds,
            solver=self.solver,
            max_steps=self.max_steps,
            throw=False,
        )
        state = sl.State(
            {k: jnp.where(cond.mask[k], cond.value[k], v) for k, v in res.params.items()},
            treedefmeta=res.params.treedefmeta,
        )
        return Fit({n: state[f"{n}.value"] for n in self.names}, res.nll, res.success, state)

    def scan(self, data, poi, values, cond=None, init=None):
        """Profile-likelihood scan of `poi`: one vmapped batch of conditional fits."""
        return jax.vmap(lambda v: self.fit(data, self.cond(cond, **{poi: v}), init))(values)

    # uncertainties ----------------------------------------------------------------------
    def hessian(self, data, fit, cond=None, exclude=()):
        """AD Hessian of the NLL w.r.t. the free parameters (physical space), and their names."""
        cond = self.cond() if cond is None else cond
        fixed = [n for n in self.names if n in exclude or bool(cond.mask[f"{n}.value"])]
        free = [n for n in self.names if n not in fixed]
        h = hessian_matrix(
            self.fn, fit.state, (data, cond), fixed=sl.State.from_pytree({(n, "value"): ... for n in fixed})
        )
        return free, h

    def covariance(self, data, fit, cond=None, exclude=()):
        free, h = self.hessian(data, fit, cond, exclude)
        return free, jnp.linalg.inv(h)

    def crossings(self, data, best, onehot, sigma, cond=None, iterations=5, fit=None):
        """Both crossings 2ΔNLL = 1 of the profile likelihood of the parameter picked by `onehot`, found together
        (vmap over the two sides) by iterating the parabola through the minimum and the last point, starting at
        ±`sigma`: one conditional fit per side and iteration. `fit(data, cond, init) -> Fit` defaults to `self.fit`
        (pass e.g. a discrete-profiled fit). Returns (lower, upper, fits at the crossings)."""
        fit = self.fit if fit is None else fit
        x0 = jnp.sum(jnp.where(onehot, jnp.array([best.values[n] for n in self.names]), 0.0))
        side = jnp.array([-1.0, 1.0])

        def step(s, _):
            x = x0 + side * s
            fits = jax.vmap(lambda v: fit(data, self.fix_selected(cond, onehot, v), best.state))(x)
            q = jnp.maximum(2.0 * (fits.nll - best.nll), 1e-12)
            return jnp.abs(x - x0) / jnp.sqrt(q), fits

        s, fits = jax.lax.scan(step, jnp.full(2, sigma), None, length=iterations)
        return x0 - s[0], x0 + s[1], jax.tree.map(lambda a: a[-1], fits)

    def sigmas(self, data, best, names, cond=None):
        """Hessian (AD) uncertainties of `names` at the best fit."""
        free, cov = self.covariance(data, best, cond)
        return jnp.sqrt(jnp.array([cov[free.index(n), free.index(n)] for n in names]))

    def onehot(self, name):
        return jnp.array([n == name for n in self.names])

    def singles(self, data, poi, best, cond=None, iterations=5):
        """68% CL interval of `poi` from its profile likelihood (Combine's `--algo singles`)."""
        sigma = self.sigmas(data, best, [poi], cond)[0]
        lo, hi, _ = self.crossings(data, best, self.onehot(poi), sigma, cond, iterations)
        return lo, hi

    def impacts(self, data, best, pois, names, cond=None, iterations=5, fit=None, sigmas=None):
        """Combine's impacts (`--robustFit 1`): for every parameter θ in `names`, its ±1σ profile crossings and the
        values of the POIs in the fits with θ fixed there. One vmap over the parameters (which one is fixed is data).
        `pois` is a name or a list of names; `fit` as in `crossings`; `sigmas` are the starting steps (default: the
        Hessian uncertainties). Returns θ at the crossings, shape (len(names), 2), and the POI values there (one
        such array, or a dict of them for a list of POIs)."""
        poi_list = [pois] if isinstance(pois, str) else list(pois)

        def one(onehot, sigma):
            lo, hi, fits = self.crossings(data, best, onehot, sigma, cond, iterations, fit)
            return jnp.stack([lo, hi]), {p: fits.values[p] for p in poi_list}

        onehots = jnp.stack([self.onehot(n) for n in names])
        sigmas = self.sigmas(data, best, names, cond) if sigmas is None else sigmas
        theta, values = jax.vmap(one)(onehots, sigmas)
        return theta, (values[pois] if isinstance(pois, str) else values)


def crossings(x, y, level=1.0):
    """Interval where the (interpolated) curve y(x) is below `level` (for plots and breakdowns)."""
    x, y = np.asarray(x), np.asarray(y)
    i = int(np.argmin(y))
    lo = np.interp(level, y[: i + 1][::-1], x[: i + 1][::-1])
    hi = np.interp(level, y[i:], x[i:])
    return lo, hi


def grid(lo, hi, n):
    """Combine's `--algo grid` points: bin centres of n bins in [lo, hi]."""
    return lo + (jnp.arange(n) + 0.5) * (hi - lo) / n


# %% [markdown]
# ### 0.5 Discrete profiling
#
# K categories, each with a `MultiPdf` of Nₖ background functions; the data carry one index per category.
# A *discrete-profiled fit* minimises the NLL (+ penalty) over the continuous parameters **and** the function
# choice, at a given condition (e.g. a fixed POI); a scan is a `vmap` of it over the points. The three methods
# (step by step in `DISCRETE_PROFILING.md`) share one signature and return the fit at the chosen functions, the
# chosen indices and how many fits they needed. All of them are pure jittable functions
# (`lax.while_loop` / `lax.scan` for the sweeps), so a scan or a toy study is a `vmap` over them.
#
# * `fit_discrete_exact`: every one of the ∏Nₖ combinations, full fit each (one `vmap`), minimum wins.
# * `fit_discrete_roofit` (`RooMinimizer::fitFCN`): start from all indices 0; per pass, the "orthogonal"
#   combinations around the current best (one index changed at a time, already-tried ones skipped), each a full
#   fit starting where the previous one ended; repeat while a pass improves; final full fit at the best.
# * `fit_discrete_combine` (`CascadeMinimizer`): full fit at the current indices; per pass, freeze the POIs and every
#   non-envelope parameter, fit the orthogonal candidates (envelope shape parameters only, each from the
#   pass's starting values), keep the lowest NLL + penalty, unfreeze and full fit at the winner; repeat until the
#   NLL moves by less than 10⁻³ (at most 15 passes). Because every candidate restarts from the same values, the
#   candidates of a pass are independent and are fitted in parallel (same result as Combine's loop over them).
#   RooFit's candidates chain their starting points, so its loop stays sequential.
#
# Under `vmap` the sweeps' data-dependent shortcuts (skipping tried combinations, stopping early) do not save
# compute: every lane runs as long as the slowest one.

# %%
DiscreteFit = namedtuple("DiscreteFit", ["fit", "index", "n_full", "n_partial"])
DiscreteFit.__doc__ = """A discrete-profiled fit: the `Fit` at the chosen functions, the chosen `index` per category, and
how many full fits and partial (POIs/nuisances frozen, Combine) candidate fits were run."""


def combinations(sizes):
    return jnp.array(list(itertools.product(*(range(n) for n in sizes))))


def orthogonal_offsets(sizes):
    """Offsets of the 1 + Σ(Nₖ−1) 'orthogonal' combinations: no change, then each index moved alone."""
    rows = [np.zeros(len(sizes), dtype=int)]
    for k, n in enumerate(sizes):
        for j in range(1, n):
            row = np.zeros(len(sizes), dtype=int)
            row[k] = j
            rows.append(row)
    return jnp.array(rows)


def _where(pred, a, b):
    return jax.tree.map(lambda x, y: jnp.where(pred, x, y), a, b)


def fit_discrete_exact(lik, data, sizes, envelope, cond=None, start=None):
    combos = combinations(sizes)
    init = None if start is None else start.fit.state
    fits = jax.vmap(lambda c: lik.fit(data | {"index": c}, cond, init))(combos)
    k = jnp.argmin(jnp.where(fits.success, fits.nll, jnp.inf))
    return DiscreteFit(jax.tree.map(lambda a: a[k], fits), combos[k], jnp.int32(len(combos)), jnp.int32(0))


def fit_discrete_roofit(lik, data, sizes, envelope, cond=None, start=None):
    sizes_a, offsets = jnp.array(sizes), orthogonal_offsets(sizes)
    weights = jnp.array([int(np.prod(sizes[k + 1 :])) for k in range(len(sizes))])  # combination -> flat id
    state0 = lik.init if start is None else start.fit.state

    def one_pass(c):
        def step(cc, cand):
            def run(cc):
                f = lik.fit(data | {"index": cand}, cond, cc["state"])  # starts where the previous fit ended
                better = f.nll < cc["best_nll"]
                return cc | {
                    "state": f.state,
                    "tried": cc["tried"].at[jnp.sum(cand * weights)].set(True),
                    "best_index": jnp.where(better, cand, cc["best_index"]),
                    "best_nll": jnp.where(better, f.nll, cc["best_nll"]),
                    "improved": cc["improved"] | better,
                    "n": cc["n"] + 1,
                }

            return jax.lax.cond(cc["tried"][jnp.sum(cand * weights)], lambda cc: cc, run, cc), None

        cands = (c["best_index"] + offsets) % sizes_a
        c, _ = jax.lax.scan(step, c | {"improved": jnp.array(False)}, cands)
        return c

    c = {
        "best_index": jnp.zeros(len(sizes), dtype=int),
        "best_nll": jnp.array(jnp.inf),
        "state": state0,
        "tried": jnp.zeros(int(np.prod(sizes)), dtype=bool),
        "improved": jnp.array(True),
        "n": jnp.int32(0),
    }
    c = jax.lax.while_loop(lambda c: c["improved"], one_pass, c)
    final = lik.fit(data | {"index": c["best_index"]}, cond, c["state"])
    return DiscreteFit(final, c["best_index"], c["n"] + 1, jnp.int32(0))


def fit_discrete_combine(lik, data, sizes, envelope, cond=None, start=None, tol=1e-3, max_passes=15):
    sizes_a, offsets = jnp.array(sizes), orthogonal_offsets(sizes)
    others = [n for n in lik.names if n not in envelope]  # POIs, nuisances, normalisations
    index0 = jnp.zeros(len(sizes), dtype=int) if start is None else start.index
    full = lik.fit(data | {"index": index0}, cond, None if start is None else start.fit.state)

    def one_pass(c):
        frozen = lik.freeze(others, c["fit"], cond)
        snapshot = c["fit"].state
        cands = (c["index"] + offsets) % sizes_a
        # every candidate restarts from the same snapshot, so the candidates are independent: fit them all at
        # once (vmap), then replay Combine's in-order "strictly lower than the best so far" selection
        fits = jax.vmap(lambda cand: lik.fit(data | {"index": cand}, frozen, snapshot))(cands)

        def select(best, i):
            better = fits.nll[i] < best["nll"]
            return _where(
                better, {"nll": fits.nll[i], "index": cands[i], "state": jax.tree.map(lambda a: a[i], fits.state)}, best
            ), None

        best, _ = jax.lax.scan(
            select, {"nll": c["fit"].nll, "index": c["index"], "state": snapshot}, jnp.arange(len(cands))
        )
        new = lik.fit(data | {"index": best["index"]}, cond, best["state"])  # unfreeze, full fit at the winner
        return {
            "fit": new,
            "index": best["index"],
            "delta": jnp.abs(new.nll - c["fit"].nll),
            "passes": c["passes"] + 1,
            "n_full": c["n_full"] + 1,
            "n_partial": c["n_partial"] + len(offsets),
        }

    c = {
        "fit": full,
        "index": index0,
        "delta": jnp.array(jnp.inf),
        "passes": jnp.int32(0),
        "n_full": jnp.int32(1),
        "n_partial": jnp.int32(0),
    }
    c = jax.lax.while_loop(lambda c: (c["delta"] >= tol) & (c["passes"] < max_passes), one_pass, c)
    return DiscreteFit(c["fit"], c["index"], c["n_full"], c["n_partial"])


DISCRETE_FITS = {"exact": fit_discrete_exact, "roofit": fit_discrete_roofit, "combine": fit_discrete_combine}


def fit_discrete(lik, data, sizes, envelope, cond=None, start=None, method=None):
    """Profile the background-function choice with `method` (default: DISCRETE_METHOD)."""
    return DISCRETE_FITS[method or DISCRETE_METHOD](lik, data, sizes, envelope, cond, start)


# %% [markdown]
# ### 0.6 Asimov data and toys
#
# A *model* here is a function `params -> (pdfs, yields)`; the expected counts of a binned dataset follow from it
# (pdf at the bin centres × bin width × total yield, RooFit's `generateBinned` convention). Toys follow Combine's
# default `-t N`: per toy the constrained nuisances are drawn from their priors, then every bin is Poisson
# fluctuated. Generation is a `vmap` over PRNG keys.


# %%
def with_values(params, values):
    """A copy of the parameter dict with some values replaced (for plotting/generation)."""
    return {n: (p.replace(value=jnp.asarray(values[n])) if n in values else p) for n, p in params.items()}


def asimov(model, params, nbins=NBINS):
    """Expected counts at bin centres (Combine/RooFit generateBinned convention)."""
    edges = jnp.linspace(LO, HI, nbins + 1)
    x = 0.5 * (edges[1:] + edges[:-1])
    pdfs, yields = model(params)
    return {"x": x, "w": sum(yields) * (edges[1] - edges[0]) * pm.SumPDF(pdfs, yields, lower=LO, upper=HI).prob(x)}


def generate_toys(key, model, params, n_toys, nbins=NBINS):
    """Binned toys with nuisances randomised from their (unit normal) priors."""
    constrained = [n for n, p in params.items() if isinstance(p, evm.NormalParameter)]

    def one(key):
        k1, k2 = jax.random.split(key)
        theta = jax.random.normal(k1, (len(constrained),))
        expected = asimov(model, with_values(params, dict(zip(constrained, theta, strict=True))), nbins)
        return {"x": expected["x"], "w": jax.random.poisson(k2, expected["w"]).astype(float)}

    return jax.vmap(one)(jax.random.split(key, n_toys))


# %% [markdown]
# ## Part 1: parametric model building
#
# ### Signal model
# A Gaussian with mean $m_H + \delta$ fitted to the weighted ggH MC (unbinned). With weighted
# events the minimum is that of the weighted NLL; `SumW2Error` uncertainties are the sandwich
# $H^{-1}H_2H^{-1}$, with $H_2$ the Hessian of the $w^2$-weighted NLL. Both Hessians are exact AD.

# %%
mc = load("mc_part1.root", "ggH_Tag0")

sig_params = {
    "MH": const(125.0),
    "dMH": free(0.0, -1.0, 1.0),
    "sigma": free(2.0, 1.0, 5.0),
}


def signal_shape_nll(p, data):
    pdf = pm.Gaussian(mu=p["MH"].get_value() + p["dMH"].get_value(), sigma=p["sigma"].get_value(), lower=LO, upper=HI)
    return shape_nll(pdf, data)


sig_lik = Likelihood(signal_shape_nll, sig_params)
mc_fit = unit_mean_weights(mc)
sig_fit, t = timed(sig_lik.fit, mc_fit)
names, h = sig_lik.hessian(mc_fit, sig_fit)
_, h2 = sig_lik.hessian({"x": mc_fit["x"], "w": mc_fit["w"] ** 2}, sig_fit)
cov_w2 = jnp.linalg.inv(h) @ h2 @ jnp.linalg.inv(h)
for i, n in enumerate(names):
    print(f"{n:6s} = {sig_fit.values[n]:.6f} ± {jnp.sqrt(cov_w2[i, i]):.6f}  (SumW2Error)")
print(f"fit: {t * 1e3:.1f} ms   [RooFit: dMH = 0.000849, sigma = 1.997054]")

# %%
h_mc = to_hist(mc, 160)
xs = jnp.linspace(LO, HI, 801)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
hep.histplot(h_mc, ax=ax1, histtype="errorbar", color="k", label="ggH MC")
width = (HI - LO) / 160
for mh, c in [(125.0, "r"), (120.0, "C2"), (130.0, "C0")]:
    pdf = pm.Gaussian(mu=mh + sig_fit.values["dMH"], sigma=sig_fit.values["sigma"], lower=LO, upper=HI)
    for ax in (ax1, ax2) if mh == 125.0 else (ax2,):
        ax.plot(xs, jnp.sum(mc["w"]) * width * pdf.prob(xs), color=c, label=f"model, $m_H$ = {mh:.0f} GeV")
for ax in (ax1, ax2):
    ax.set_xlabel(r"$m_{\gamma\gamma}$ [GeV]")
    ax.set_xlim(110, 140)
    ax.legend(loc="upper left")
ax1.set_ylabel("Events / 0.5 GeV")
ax2.set_title("model is parametric in $m_H$")
plt.show()

# %% [markdown]
# Our σ is 8·10⁻⁵ below RooFit's 1.997054 (about 1% of its uncertainty), and evaluated in float64 our
# minimum has the *lower* NLL. With weights of O(10⁻⁸) RooFit's NLL is O(10⁻³) and Minuit's EDM criterion stops
# early; we rescale weights to unit mean (`unit_mean_weights`), which leaves the minimum and the sandwich
# covariance unchanged.

# %% [markdown]
# ### Signal normalisation
# $N = \sigma_{ggH}\,\mathcal{B}^{\gamma\gamma}\,\epsilon\,\mathcal{L}$ with the efficiency from the MC sum of weights.

# %%
eff_ggH = float(jnp.sum(mc["w"])) / (XS["ggH"] * BR_GAMGAM)
N_ggH = XS["ggH"] * BR_GAMGAM * eff_ggH * LUMI
print(f"efficiency = {eff_ggH:.2%},  N(ggH, Tag0) = {N_ggH:.2f} events")

# %% [markdown]
# ### Background model
# A falling exponential fitted to the data **sidebands** only: the pdf is normalised over
# [100, 115] ∪ [135, 180] and only sideband events enter the (shape) likelihood.

# %%
data_unbinned = load("data_part1.root", "data_Tag0")
data_sb = in_sidebands(data_unbinned)

bkg_sb_lik = Likelihood(
    lambda p, d: shape_nll(Exponential(lambd=-p["alpha"].get_value(), lower=LO, upper=HI), d, SIDEBANDS),
    {"alpha": free(-0.05, -0.2, 0.0)},
)
bkg_sb_fit = bkg_sb_lik.fit(data_sb)
print(f"alpha = {bkg_sb_fit.values['alpha']:.6f}   [RooFit: -0.050597]")

# %%
h_data = to_hist(data_unbinned, 80)
blind = (h_data.axes[0].centers > 115) & (h_data.axes[0].centers < 135)
fig, ax = plt.subplots()
ax.errorbar(
    h_data.axes[0].centers[~blind],
    h_data.values()[~blind],
    yerr=np.sqrt(h_data.values()[~blind]),
    fmt="ko",
    label="data (sidebands)",
)
exp_sb = Exponential(lambd=-bkg_sb_fit.values["alpha"], lower=LO, upper=HI)
n_sb = len(data_sb["x"]) / sum(exp_sb.integrate(a, b) for a, b in SIDEBANDS)
ax.plot(xs, n_sb * 1.0 * exp_sb.unnormalized_prob(xs), "r", label="exponential (sideband fit)")
ax.set(xlabel=r"$m_{\gamma\gamma}$ [GeV]", ylabel="Events / GeV")
ax.legend()
plt.show()

# %% [markdown]
# ## Part 2: simple fits
#
# The S+B model: Gaussian signal with yield $r\cdot N_{ggH}$, exponential background with a
# freely floating normalisation. This is exactly `datacard_part1_with_norm.txt`; note how short
# the "datacard" is when written as Python.

# %%
params_p2 = {
    "r": free(1.0, 0.0, 20.0),
    "alpha": free(float(bkg_sb_fit.values["alpha"]), -0.2, 0.0),
    "bkg_norm": free(float(len(data_unbinned["x"])), 0.0, 3.0 * len(data_unbinned["x"])),
}
SIG = {"dMH": float(sig_fit.values["dMH"]), "sigma": float(sig_fit.values["sigma"])}


def model_p2(p):
    sig = pm.Gaussian(mu=125.0 + SIG["dMH"], sigma=SIG["sigma"], lower=LO, upper=HI)
    bkg = Exponential(lambd=-p["alpha"].get_value(), lower=LO, upper=HI)
    return [sig, bkg], [p["r"].get_value() * N_ggH, p["bkg_norm"].get_value()]


lik_p2 = Likelihood(lambda p, d: extended_nll(*model_p2(p), d), params_p2)
best_p2, t = timed(lik_p2.fit, data_unbinned)
print(
    f"r = {best_p2.values['r']:.4f}  ({t * 1e3:.1f} ms)   [Combine: {combine_ref.get('bestfit_part1', {}).get('r', ['-'])[0]}]"
)

# %% [markdown]
# ### Confidence intervals and likelihood scans
# `singles` solves 2ΔNLL(r) = 1 on both sides simultaneously; `scan` is one vmapped batch of
# conditional fits (Combine's `--algo grid --points 20`).

# %%
singles_p2 = jax.jit(lambda d, b: lik_p2.singles(d, "r", b))
(lo, hi), t = timed(singles_p2, data_unbinned, best_p2)
ref = combine_ref.get("singles_part1", {}).get("r", [np.nan] * 3)
print(
    f"r = {best_p2.values['r']:.4f} -{best_p2.values['r'] - lo:.4f} +{hi - best_p2.values['r']:.4f}  ({t * 1e3:.1f} ms)"
)
print(f"       Combine singles: [{ref[1]:.4f}, {ref[2]:.4f}],  JAX: [{lo:.4f}, {hi:.4f}]")

r_grid = grid(1.0, 2.0, 20)
scan_p2 = jax.jit(lambda d, rs, b: lik_p2.scan(d, "r", rs, init=b.state))
fits, t = timed(scan_p2, data_unbinned, r_grid, best_p2)
dnll_p2 = 2 * (fits.nll - best_p2.nll)
print(f"20-point scan: {t * 1e3:.1f} ms, all converged: {bool(fits.success.all())}")


def plot_scans(curves, poi="r", ref_keys=(), ax=None, ylim=8):
    ax = ax or plt.subplots()[1]
    for (x, y, label), color in zip(curves, ["k", "C3", "C0", "C2"], strict=False):
        ax.plot(x, y, color=color, label=f"{label}  [{crossings(x, y)[0]:.3f}, {crossings(x, y)[1]:.3f}]")
    for key, color in zip(ref_keys, ["k", "C3", "C0", "C2"], strict=False):
        if key in combine_ref:
            r = combine_ref[key]
            ax.plot(np.array(r[poi])[1:], 2 * np.array(r["deltaNLL"])[1:], "o", mfc="none", color=color, ms=8)
    ax.plot([], [], "ko", mfc="none", label="native Combine")
    ax.axhline(1, color="gray", ls="--")
    ax.axhline(4, color="gray", ls=":")
    ax.set(xlabel=poi, ylabel=r"$-2\Delta\ln L$", ylim=(0, ylim))
    ax.legend()
    return ax


plot_scans([(r_grid, dnll_p2, "unbinned, observed")], ref_keys=["scan_part1"])
plt.show()
print(
    "max |Δ(2ΔNLL)| vs Combine:",
    np.max(np.abs(np.array(dnll_p2) - 2 * np.array(combine_ref["scan_part1"]["deltaNLL"][1:]))) if combine_ref else "-",
)

# %% [markdown]
# ### Prefit and postfit S+B model


# %%
def plot_sb(model, params_list, data, labels, nb=80, ax=None):
    ax = ax or plt.subplots()[1]
    h = to_hist(data, nb)
    hep.histplot(h, ax=ax, histtype="errorbar", color="k", label="data")
    for (p, label), c in zip(zip(params_list, labels, strict=True), ["C3", "C0", "C2"], strict=False):
        pdfs, yields = model(p)
        sb = pm.SumPDF(pdfs, yields, lower=LO, upper=HI)
        ax.plot(xs, sum(yields) * (HI - LO) / nb * sb.prob(xs), color=c, label=label)
    ax.set(xlabel=r"$m_{\gamma\gamma}$ [GeV]", ylabel=f"Events / {(HI - LO) / nb:g} GeV")
    ax.legend()
    return ax


plot_sb(
    model_p2,
    [params_p2, with_values(params_p2, best_p2.values)],
    data_unbinned,
    ["prefit S+B (r = 1.00)", f"postfit S+B (r = {best_p2.values['r']:.2f})"],
)
plt.show()

# %% [markdown]
# ### Extensions: binned fit and expected (Asimov) scan
# The exercise's "unbinned vs binned" extension: the data in 320 bins (0.25 GeV) give the same result as the
# unbinned fit, since the NLL is the same function evaluated at bin centres with counts as weights. Native
# Combine runs it on the exercise's binned workspace (`datacard_part1_binned.txt`, the card of the
# goodness-of-fit extension below, written by `benchmarks/build_workspaces.py`). The Asimov dataset is the
# expected bin content at $r=1$ (no statistical fluctuations). Combine generates its own Asimov
# binning for unbinned models, so the expected curve agrees with Combine's only up to binning effects.

# %%
data_binned = binned(data_unbinned)
best_binned = lik_p2.fit(data_binned)
print(
    f"binned (320 bins): r = {best_binned.values['r']:.4f}   unbinned: r = {best_p2.values['r']:.4f}   "
    f"[Combine: binned {combine_ref.get('bestfit_part1_binned', {}).get('r', ['-'])[0]}, "
    f"unbinned {combine_ref.get('bestfit_part1', {}).get('r', ['-'])[0]}]"
)


data_asimov = asimov(model_p2, with_values(params_p2, best_p2.values | {"r": 1.0}), nbins=1600)
best_asimov = lik_p2.fit(data_asimov)
r_grid_asimov = grid(0.5, 1.5, 20)
fits = scan_p2(data_asimov, r_grid_asimov, best_asimov)
plot_scans(
    [(r_grid_asimov, 2 * (fits.nll - best_asimov.nll), "expected (Asimov, r = 1)")], ref_keys=["scan_part1_asimov"]
)
plt.show()

# %% [markdown]
# ### Extension: goodness-of-fit test (saturated)
# Combine's `GoodnessOfFit --algo saturated` on the exercise's binned datacard (`datacard_part1_binned.txt`:
# the 320-bin data plus one `lumi_13TeV` lnN nuisance, which Combine's method needs). The statistic is
# $q = 2\,[\mathrm{NLL}(\hat\theta) - \mathrm{NLL}_\mathrm{sat}]$: the saturated model predicts the observed count
# in every bin (Combine: the data histogram as a pdf, normalised to the observed total). Both carry the same
# constraint terms, which vanish for the saturated model (its nuisances sit at their prior means). The
# distribution of $q$ comes from Combine's default toys (`-t 1000`: background only, i.e. `--expectSignal 0`,
# nuisances drawn from their priors), each fitted like the data: generation and fits are one jitted program.

# %%
N_TOYS = 1000
params_gof = params_p2 | {"lumi_13TeV": nuisance()}


def model_gof(p):
    (sig, bkg), (n_sig, n_bkg) = model_p2(p)
    return [sig, bkg], [scaled(lnN(p, {"lumi_13TeV": 1.01}), n_sig), n_bkg]


lik_gof = Likelihood(lambda p, d: extended_nll(*model_gof(p), d) + constraint_nll(p), params_gof)


def saturated_nll(data, width=(HI - LO) / NBINS):
    """NLL of the saturated model of a binned dataset, in `extended_nll`'s convention (density × total at the
    bin centres): the density in a bin is its count / width."""
    n = data["w"]
    return jnp.sum(n) - jnp.sum(jnp.where(n > 0, n * jnp.log(jnp.where(n > 0, n, 1.0) / width), 0.0))


def gof_saturated(lik, data):
    """Saturated goodness-of-fit statistic: 2 (NLL at the best fit − NLL of the saturated model)."""
    best = lik.fit(data)
    return 2.0 * (best.nll - saturated_nll(data)), best.success


gof = jax.jit(lambda d: gof_saturated(lik_gof, d))


@jax.jit
def gof_toy_study(key):
    """Combine's `GoodnessOfFit -t N`: background-only toys with randomised nuisances, each fitted."""
    toys = generate_toys(key, model_gof, with_values(params_gof, {"r": 0.0}), N_TOYS)
    return jax.vmap(lambda d: gof_saturated(lik_gof, d))(toys)


(q_obs, _), t_obs = timed(gof, data_binned)
(q_toys, ok), t_toys = timed(gof_toy_study, jax.random.key(7), n=1)
q_toys = np.asarray(q_toys)[np.asarray(ok)]
p_value = float(np.mean(q_toys >= float(q_obs)))
ref_gof = combine_ref.get("gof_part2")
print(f"data: q = {float(q_obs):.3f}  ({t_obs * 1e3:.1f} ms)   [Combine: {ref_gof['data'] if ref_gof else '-'}]")
print(
    f"{N_TOYS} toys (generate + fit) in {t_toys:.2f} s, {len(q_toys)} converged: mean q = {q_toys.mean():.1f}, "
    f"p-value = {p_value:.3f}"
)

fig, ax = plt.subplots()
bins = np.linspace(np.percentile(q_toys, 0.1) - 10, np.percentile(q_toys, 99.9) + 10, 41)
ax.hist(q_toys, bins, histtype="step", lw=2, color="C0", label=f"toys (JAX): p = {p_value:.3f}")
ax.axvline(float(q_obs), color="C3", lw=2, label=f"data (JAX): q = {float(q_obs):.1f}")
if ref_gof:
    ct = np.asarray(ref_gof["toys"])
    p_c = float(np.mean(ct >= ref_gof["data"]))
    print(f"Combine: {len(ct)} toys, mean q = {ct.mean():.1f}, p-value = {p_c:.3f}")
    ax.hist(ct, bins, histtype="step", lw=2, ls="--", color="k", label=f"toys (native Combine): p = {p_c:.3f}")
    ax.axvline(ref_gof["data"], color="k", ls=":", lw=2, label=f"data (native Combine): q = {ref_gof['data']:.1f}")
ax.set(xlabel="saturated test statistic $q$", ylabel="toys")
ax.set_ylim(0, 1.45 * ax.get_ylim()[1])
ax.legend(loc="upper right")
plt.show()

# %% [markdown]
# The statistic of the data agrees with Combine's to 10⁻³ (285.176 vs 285.175) and the toy distributions agree
# (different toys): p ≈ 0.94, so the exponential background describes the binned data well. The toys' mean is ≈ 325
# rather than the 317 of a χ² with 320 − 3 degrees of freedom: with a few events per bin at high mass the
# asymptotic χ² does not hold, which is why the distribution is taken from toys. Combine needs 1.7 s for its 1000
# toys (small binned fits are fast in RooFit too); here the generation and all 1000 fits are one compiled program.

# %% [markdown]
# ## Part 3: systematic uncertainties
#
# ### Yield and shape variations from the systematic-varied MC
# JEC and photon ID change only the yield (sum-of-weights ratios). The scale and smearing
# uncertainties change the Gaussian's mean and width: we fit the signal model to the nominal and the
# four scale/smear-varied samples **in one vmapped fit** (the samples have equal size, so they stack).

# %%
mc3 = {
    k: load("mc_part3.root", "ggH_Tag0" + (f"_{k}01Sigma" if k != "nominal" else ""))
    for k in [
        "nominal",
        "JECUp",
        "JECDown",
        "photonIDUp",
        "photonIDDown",
        "scaleUp",
        "scaleDown",
        "smearUp",
        "smearDown",
    ]
}
for s in ("JEC", "photonID"):
    up, down = (float(jnp.sum(mc3[f"{s}{d}"]["w"]) / jnp.sum(mc3["nominal"]["w"])) for d in ("Up", "Down"))
    print(f"yield variation {s}: {down:.3f}/{up:.3f}")

variations = ["nominal", "scaleUp", "scaleDown", "smearUp", "smearDown"]
stacked = jax.tree.map(lambda *a: jnp.stack(a), *[unit_mean_weights(mc3[k]) for k in variations])


def gaussian_nll(p, d):
    return shape_nll(pm.Gaussian(mu=p["mean"].get_value(), sigma=p["sigma"].get_value(), lower=LO, upper=HI), d)


gauss_lik = Likelihood(gaussian_nll, {"mean": free(125.0, 124.0, 126.0), "sigma": free(2.0, 1.5, 2.5)})
var_fits, t = timed(jax.jit(jax.vmap(gauss_lik.fit)), stacked)
for i, k in enumerate(variations):
    print(f"{k:10s}: mean = {var_fits.values['mean'][i]:.3f}, sigma = {var_fits.values['sigma'][i]:.3f}")
print(f"5 fits in one vmap: {t * 1e3:.1f} ms")

# %% [markdown]
# ### The full model of `datacard_part3.txt`
# The scale (smearing) nuisance shifts the mean (width) by 0.3% (4.5%) per σ; the `lnN` lines are
# evermore modifiers on the signal yield. The table below *is* the datacard's systematics block.

# %%
LNN_P3 = {  # name: κ or (κ_down, κ_up) for ggH in Tag0
    "lumi_13TeV": 1.016,
    "CMS_hgg_trigger": 1.002,
    "CMS_hgg_presel": 1.007,
    "CMS_hgg_phoIdMva": 1.05,
    "CMS_scale_j": (0.951, 1.056),
    "CMS_res_j": 1.01,
    "BR_hgg": (0.980, 1.021),
    "QCDscale_ggH": 1.039,
    "pdf_Higgs_ggH": 1.019,
    "alphaS_ggH": 1.026,
    "UnderlyingEvent": (0.989, 1.011),
    "PartonShower": (0.971, 1.029),
}
THEORY = ["BR_hgg", "QCDscale_ggH", "pdf_Higgs_ggH", "alphaS_ggH", "UnderlyingEvent", "PartonShower"]
SHAPE_NUISANCES = ["nuisance_scale", "nuisance_smear"]

params_p3 = params_p2 | {n: nuisance() for n in LNN_P3} | {n: nuisance(-5.0, 5.0) for n in SHAPE_NUISANCES}


def signal_pdf(p, dMH, sigma, scale=0.003, smear=0.045):
    mean = (125.0 + dMH) * (1.0 + scale * p["nuisance_scale"].get_value())
    width = sigma * (1.0 + smear * p["nuisance_smear"].get_value())
    return pm.Gaussian(mu=mean, sigma=width, lower=LO, upper=HI)


def model_p3(p):
    sig = signal_pdf(p, SIG["dMH"], SIG["sigma"])
    bkg = Exponential(lambd=-p["alpha"].get_value(), lower=LO, upper=HI)
    n_sig = scaled(lnN(p, LNN_P3), p["r"].get_value() * N_ggH)
    return [sig, bkg], [n_sig, p["bkg_norm"].get_value()]


lik_p3 = Likelihood(lambda p, d: extended_nll(*model_p3(p), d) + constraint_nll(p), params_p3)
best_p3, t = timed(lik_p3.fit, data_unbinned)
print(
    f"r = {best_p3.values['r']:.4f}  ({t * 1e3:.1f} ms)   [Combine: {combine_ref.get('bestfit_part3', {}).get('r', ['-'])[0]}]"
)
for n in ["CMS_scale_j", "CMS_hgg_phoIdMva", "nuisance_scale", "nuisance_smear"]:
    print(f"  {n:18s} = {best_p3.values[n]:+.4f}   [Combine: {combine_ref.get('bestfit_part3', {}).get(n, ['-'])[0]}]")

# %% [markdown]
# **Comparison with Combine.** The lnN pulls are exactly 0: with `r` free, any pure normalisation
# nuisance is absorbed by `r` and its constraint pulls it back to 0 (Combine's ~10⁻³ values are its
# Minuit tolerance). Evaluating our NLL at Combine's full best-fit snapshot gives a value 7.5·10⁻⁵ *above*
# our minimum, so the small differences (r = 1.5604 vs 1.5585, `nuisance_smear` 0.125 vs 0.130) are
# Combine's convergence tolerance on a flat direction, not a model difference.

# %% [markdown]
# ### Uncertainty breakdown
# A stat-only scan must freeze the nuisances **at their best-fit values** (the pulls move the
# minimum). With conditions-as-data, all three scans below run on the *same* compiled function;
# only the mask changes.

# %%
NUISANCES_P3 = list(LNN_P3) + SHAPE_NUISANCES
r_grid3 = grid(0.5, 2.5, 20)
scan_p3 = jax.jit(lambda d, rs, cond, b: lik_p3.scan(d, "r", rs, cond, init=b.state))
conds = {
    "total": lik_p3.cond(),
    "freeze theory": lik_p3.freeze(THEORY, best_p3),
    "stat-only": lik_p3.freeze(NUISANCES_P3, best_p3),
}
scans_p3 = {}
for label, cond in conds.items():
    fits, t = timed(scan_p3, data_unbinned, r_grid3, cond, best_p3)
    scans_p3[label] = 2 * (fits.nll - best_p3.nll)  # frozen nuisances sit at their best fit -> same minimum
    print(f"{label:14s}: 20-point scan {t * 1e3:.1f} ms")

ref_keys_p3 = ["scan_with_syst", "scan_with_syst_freezeTheory", "scan_with_syst_statonly_correct"]
plot_scans([(r_grid3, scans_p3[k], k) for k in conds], ref_keys=ref_keys_p3)
plt.show()
for k, rk in zip(conds, ref_keys_p3, strict=True):
    if rk in combine_ref:
        diff = np.abs(np.asarray(scans_p3[k]) - 2 * np.asarray(combine_ref[rk]["deltaNLL"][1:]))
        print(f"{k:14s}: max |Δ(2ΔNLL)| vs Combine = {diff.max():.4f}")

(lt, ht), (lth, hth), (ls, hs) = (crossings(r_grid3, scans_p3[k]) for k in conds)
r0 = best_p3.values["r"]
th = (np.sqrt((ht - r0) ** 2 - (hth - r0) ** 2), np.sqrt((r0 - lt) ** 2 - (r0 - lth) ** 2))
ex = (np.sqrt((hth - r0) ** 2 - (hs - r0) ** 2), np.sqrt((r0 - lth) ** 2 - (r0 - ls) ** 2))
print(
    f"r = {r0:.3f} +{hs - r0:.3f}/-{r0 - ls:.3f} (stat) +{ex[0]:.3f}/-{ex[1]:.3f} (exp) +{th[0]:.3f}/-{th[1]:.3f} (theory)"
)

# %% [markdown]
# ### Impacts
# Combine's impact of nuisance θ: find θ's own ±1σ profile-likelihood crossings, fix θ there and
# refit; Δr is the impact. `Likelihood.impacts` finds θ's crossings with the same iteration as `singles`,
# and its final conditional fits already contain r at the crossings. Which parameter is fixed is data
# (`fix_selected`), so one `vmap` over the parameters does all of them (16 × 2 sides × 5 iterations).

# %%
impact_names = [n for n in lik_p3.names if n != "r"]
impacts = jax.jit(lambda d, b: lik_p3.impacts(d, b, "r", impact_names))
(theta, r_at), t = timed(impacts, data_unbinned, best_p3, n=2)
print(f"impacts of {len(impact_names)} parameters: {t * 1e3:.0f} ms")


def plot_impacts(ax, names, values, best, poi="r", ref=None, aliases=None):
    """Impact plot: Δpoi with θ fixed at its −1σ (blue) and +1σ (red) crossings, ranked like `plotImpacts.py` (by
    the larger |Δpoi|); native Combine's impacts (`ref`: its json `params` by name; `aliases`: our name -> Combine's)
    as markers."""
    delta = np.asarray(values) - float(best)
    order = np.argsort(-np.max(np.abs(delta), axis=1))
    ref, aliases, labelled = ref or {}, aliases or {}, False
    y = np.arange(len(order))[::-1]
    for k, i in enumerate(order):
        ax.barh(y[k], delta[i, 1], color="C3", alpha=0.6, label=r"$+1\sigma$" if k == 0 else None)
        ax.barh(y[k], delta[i, 0], color="C0", alpha=0.6, label=r"$-1\sigma$" if k == 0 else None)
        rr = ref.get(aliases.get(names[i], names[i]), {}).get(poi)
        if rr:
            ax.plot(
                [rr[2] - rr[1], rr[0] - rr[1]], [y[k], y[k]], "k|", ms=12, label=None if labelled else "native Combine"
            )
            labelled = True
    ax.set_yticks(y, [names[i] for i in order], fontsize=12)
    sub = poi.partition("_")[2]
    ax.set_xlabel(rf"$\Delta r_{{\mathrm{{{sub}}}}}$" if sub else r"$\Delta r$")
    ax.legend()
    return ax


ref_imp = {p["name"]: p for p in combine_ref.get("impacts_part3", {}).get("params", [])}
fig, ax = plt.subplots(figsize=(9, 9))
plot_impacts(ax, impact_names, r_at, r0, "r", ref_imp, {"bkg_norm": "shapeBkg_bkg_mass_Tag0__norm"})
plt.show()

# %% [markdown]
# Ranked like `plotImpacts.py` (by the larger of |Δr⁻|, |Δr⁺|), order and sizes match the exercise's plot, and
# `combineTool.py -M Impacts --robustFit 1` (black markers), which runs one Combine process per nuisance (≈ 22 s in
# total, vs well under a second here). Two differences from our native Combine 11.1 run:
#
# * Its Δr are shifted by ≈ +0.002 on both sides. The values of r at θ ± σ agree to ≈ 5×10⁻⁴; the shift is in
#   the reference r̂ they are subtracted from: Combine's initial fit stops at r̂ = 1.5585, 2.5×10⁻⁵ above the NLL
#   minimum (r̂ = 1.5604), inside MIGRAD's stopping rule (EDM < 0.002 × tolerance 0.1 × Up 0.5 = 10⁻⁴).
# * For the unconstrained `alpha` its crossing search returned a zero-width interval (θ̂ ± σ all at −0.0504), so
#   it shows no impact. The exercise's plot (made with an older Combine) has −0.0504 ± 0.0006 and Δr ≈ ±0.03, as
#   we get.

# %% [markdown]
# ## Part 4: toy generation and bias studies
#
# ### Background function choices
# Three functional forms fitted to the data sidebands: exponential, 4th-order Chebychev polynomial
# and power law. From here on the data are binned (320 bins, as in the exercise's `RooDataHist`).

# %%
BKG = {  # name: (parameter names, ranges, starting values, pdf builder)
    "exp": (["alpha"], [(-0.2, 0.0)], [-0.05], lambda v: Exponential(lambd=-v[0], lower=LO, upper=HI)),
    "poly": (
        [f"poly_{i}" for i in range(1, 5)],
        [(-4.0, 4.0)] * 4,
        [0.01] * 4,
        lambda v: Chebychev(jnp.stack(v), lower=LO, upper=HI),
    ),
    "pow": (["pow_1"], [(-10.0, -0.0001)], [-3.0], lambda v: GenericPdf(power_law, v, lower=LO, upper=HI)),
}


def bkg_pdf(p, kind, suffix=""):
    names, _, _, build = BKG[kind]
    return build([p[n + suffix].get_value() for n in names])


def bkg_params(kind, values=None, suffix=""):
    names, ranges, start, _ = BKG[kind]
    values = values or {}
    return {
        n + suffix: free(float(values.get(n + suffix, v0)), lo, hi)
        for n, (lo, hi), v0 in zip(names, ranges, start, strict=True)
    }


def sideband_fit(kind, data, suffix=""):
    lik = Likelihood(lambda p, d: shape_nll(bkg_pdf(p, kind, suffix), d, SIDEBANDS), bkg_params(kind, suffix=suffix))
    return lik.fit(data).values


sb_values = {k: sideband_fit(k, data_sb) for k in BKG}
for k, v in sb_values.items():
    print(f"{k:4s}: " + ", ".join(f"{n} = {float(x):+.6f}" for n, x in v.items()))
print("[RooFit: alpha = -0.050597, poly = (-1.399081, 0.613448, -0.182107, 0.032716), pow = -6.491257]")

fig, ax = plt.subplots()
ax.errorbar(
    h_data.axes[0].centers[~blind],
    h_data.values()[~blind],
    yerr=np.sqrt(h_data.values()[~blind]),
    fmt="ko",
    label="data",
)
for (k, v), label in zip(sb_values.items(), ["Exponential", "Chebychev (4th order)", "Power law"], strict=True):
    pdf = bkg_pdf({n: const(x) for n, x in v.items()}, k)
    norm = len(data_sb["x"]) / sum(pdf.integrate(a, b) for a, b in SIDEBANDS)
    ax.plot(xs, norm * pdf.unnormalized_prob(xs), label=label)
ax.set(xlabel=r"$m_{\gamma\gamma}$ [GeV]", ylabel="Events / GeV")
ax.legend()
plt.show()

# %% [markdown]
# ### One likelihood per background function (`datacard_part4_{exp,poly,pow}.txt`)
# The signal model and systematics are those of part 3 (part 4's cards use `CMS_scale_j 0.956/1.077`);
# the background has a free normalisation. Prefit values are the sideband fits, with the normalisation at
# the number of data events, exactly as in the exercise's workspaces.

# %%
LNN_P4 = LNN_P3 | {"CMS_scale_j": (0.956, 1.077)}
n_data = float(len(data_unbinned["x"]))


def signal_and_nuisances(lnn_table):
    return {n: nuisance() for n in lnn_table} | {n: nuisance(-5.0, 5.0) for n in SHAPE_NUISANCES}


def make_model(bkg, lnn_table):
    """S+B model of a single category with background `bkg(p) -> pdf` and norm `bkg_norm`."""

    def model(p):
        sig = signal_pdf(p, SIG["dMH"], SIG["sigma"])
        n_sig = scaled(lnN(p, lnn_table), p["r"].get_value() * N_ggH)
        return [sig, bkg(p)], [n_sig, p["bkg_norm"].get_value()]

    return model


models_p4, liks_p4 = {}, {}
for k in BKG:
    params = (
        {"r": free(1.0, 0.0, 20.0), "bkg_norm": free(n_data, 0.0, 3 * n_data)}
        | bkg_params(k, sb_values[k])
        | signal_and_nuisances(LNN_P4)
    )
    models_p4[k] = make_model(lambda p, k=k: bkg_pdf(p, k), LNN_P4)
    liks_p4[k] = Likelihood(lambda p, d, m=models_p4[k]: extended_nll(*m(p), d) + constraint_nll(p), params)

for k, lik in liks_p4.items():
    print(f"bkg = {k:4s}: r = {lik.fit(data_binned).values['r']:.4f}")

# %% [markdown]
# ### Toys
# Toys as Combine's default `-t N` (`generate_toys`, section 0.6). Fitting them is a `vmap` of the fit, and
# `singles` gives the asymmetric uncertainty of each toy for the pull $(r_{truth} - r_{fit})/\sigma_{fit}$.

# %%
truth = "exp"
toys = generate_toys(jax.random.key(123456), models_p4[truth], liks_p4[truth].params, N_TOYS)
print(f"{N_TOYS} toys: mean total count = {float(toys['w'].sum(axis=1).mean()):.1f}")


def bias_fit(lik):
    """vmapped over toys: best fit + singles interval for r."""

    def one(toy):
        best = lik.fit(toy, lik.cond(), lik.init)
        lo, hi = lik.singles(toy, "r", best, iterations=4)
        return best.values["r"], lo, hi, best.success

    return jax.jit(jax.vmap(one))


pulls = {}
for k, lik in liks_p4.items():
    (r_fit, lo, hi, ok), t = timed(bias_fit(lik), toys, n=1)
    sigma = jnp.where(1.0 - r_fit > 0, hi - r_fit, r_fit - lo)
    pulls[k] = np.asarray(((1.0 - r_fit) / sigma)[ok])
    print(
        f"truth {truth}, fit {k:4s}: {N_TOYS} toys × (fit + singles) in {t:.2f} s; "
        f"pull mean = {pulls[k].mean():+.3f} ± {pulls[k].std() / np.sqrt(len(pulls[k])):.3f}, width = {pulls[k].std():.3f}"
    )


def combine_pulls(key):
    """Pulls from Combine's `--algo singles` toy fits (3 rows per toy: best fit, -1σ, +1σ)."""
    r = np.asarray(combine_ref[key]["r"]).reshape(-1, 3)
    diff = 1.0 - r[:, 0]
    sigma = np.where(diff > 0, np.abs(r[:, 2] - r[:, 0]), np.abs(r[:, 1] - r[:, 0]))
    return (diff / sigma)[sigma > 0]


fig, ax = plt.subplots()
bins = np.linspace(-4, 4, 41)
for k, c in zip(pulls, ["C0", "C3", "C2"], strict=True):
    ax.hist(
        pulls[k],
        bins,
        histtype="step",
        color=c,
        lw=2,
        label=f"fit {k}: μ = {pulls[k].mean():+.2f}, σ = {pulls[k].std():.2f}",
    )
if "bias_truth_exp_fit_poly" in combine_ref:
    cp = combine_pulls("bias_truth_exp_fit_poly")
    ax.hist(
        cp,
        bins,
        histtype="step",
        color="k",
        ls="--",
        label=f"Combine, fit poly: μ = {cp.mean():+.2f}, σ = {cp.std():.2f}",
    )
ax.set(xlabel=r"pull $(r_{truth}-r_{fit})/\sigma_{fit}$", ylabel="toys", title=f"truth: {truth}")
ax.set_ylim(0, 1.4 * ax.get_ylim()[1])
ax.legend(loc="upper right")
plt.show()

# %% [markdown]
# The exponential and the Chebychev polynomial show no significant bias for exponential truth (|μ| < 0.14),
# the power law badly fails (μ ≈ −1.9, i.e. it should be rejected, e.g. with a goodness-of-fit test, before
# a bias study). Combine's own `truth exp, fit poly` study (dashed, different toys) agrees within its
# statistical precision. Each line here is **one** vmapped program: 1000 toys × (fit + both crossings).

# %% [markdown]
# ## Part 5: discrete profiling
#
# `MultiPdf` holds the three background functions; its index is a traced integer in the data, so the
# likelihood is compiled **once** for all choices, and the profiling method of section 0.5 selected by
# `DISCRETE_METHOD` chooses the function: at a point of a scan the envelope is
# $\min_k \left[\mathrm{NLL}_k + \tfrac12 n_{par,k}\right]$ (exactly for `"exact"`, by a sweep for the other two).

# %%
LNN_P5 = LNN_P3
N_PARAMS = [len(BKG[k][0]) for k in BKG]  # floating parameters per alternative -> penalty 0.5 × n
params_p5 = (
    {"r": free(1.0, 0.0, 20.0), "bkg_norm": free(n_data, 0.0, 3 * n_data)}
    | {n: x for k in BKG for n, x in bkg_params(k, sb_values[k]).items()}
    | signal_and_nuisances(LNN_P5)
)


def model_p5(p, index):
    multipdf = MultiPdf([bkg_pdf(p, k) for k in BKG], index, N_PARAMS)
    return make_model(lambda _: multipdf, LNN_P5)(p), multipdf.penalty


def nll_p5(p, d):
    (pdfs, yields), penalty = model_p5(p, d["index"][0])
    return extended_nll(pdfs, yields, d) + penalty + constraint_nll(p)


lik_p5 = Likelihood(nll_p5, params_p5)
SIZES5 = (len(BKG),)  # one category with 3 functions
ENVELOPE5 = [n for k in BKG for n in BKG[k][0]]  # the MultiPdf's shape parameters (not its normalisation)


@jax.jit
def fit_discrete_p5(data, cond=None, start=None):
    return fit_discrete(lik_p5, data, SIZES5, ENVELOPE5, cond, start)


best5, t = timed(fit_discrete_p5, data_binned)
best_p5 = best5.fit
print(
    f"{DISCRETE_METHOD} discrete profiling, best fit ({t * 1e3:.1f} ms, {int(best5.n_full)} full + "
    f"{int(best5.n_partial)} partial fits): function = {list(BKG)[int(best5.index[0])]}, r = {best_p5.values['r']:.4f}"
)
ref5 = combine_ref.get("bestfit_part5_envelope", {})
if ref5:
    print(f"   [Combine: function = {list(BKG)[int(ref5['pdfindex_Tag0'][0])]}, r = {ref5['r'][0]:.4f}]")

# %%
r_grid5 = grid(0.5, 2.5, 20)


@jax.jit
def envelope_scan5(data, rs, start):
    """Discrete-profiled scan of r with DISCRETE_METHOD: one vmap over the points."""
    return jax.vmap(lambda v: fit_discrete_p5(data, lik_p5.cond(r=v), start))(rs)


@jax.jit
def function_scans5(data, rs, start):
    """The same scan with the function fixed to each alternative (Combine's --freezeParameters pdfindex)."""
    return jax.vmap(lambda i: lik_p5.scan(data | {"index": jnp.array([i])}, "r", rs, init=start.fit.state))(
        jnp.arange(len(BKG))
    )


env_fits, t = timed(envelope_scan5, data_binned, r_grid5, best5)
env = 2 * (env_fits.fit.nll - best_p5.nll)
chosen = env_fits.index[:, 0]
curves = 2 * (function_scans5(data_binned, r_grid5, best5).nll - best_p5.nll)  # (function, point)
print(
    f"discrete-profiled scan ({DISCRETE_METHOD}): 20 points in {t * 1e3:.1f} ms, "
    f"{int(env_fits.n_full.sum())} full + {int(env_fits.n_partial.sum())} partial fits"
)
print("chosen function per point:", [list(BKG)[int(i)] for i in chosen])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
plot_scans(
    [(r_grid5, env, f"pdf choice floating ({DISCRETE_METHOD})"), (r_grid5, curves[0], "pdf fixed to exponential")],
    ref_keys=["scan_part5_envelope", "scan_part5_fix_exp"],
    ax=ax1,
    ylim=35,
)
for i, (k, c) in enumerate(zip(BKG, ["tab:blue", "tab:orange", "tab:red"], strict=True)):
    ax2.plot(r_grid5, curves[i], color=c, lw=2, label=f"{k} (+ penalty {0.5 * N_PARAMS[i]:g})")
ax2.plot(r_grid5, env, "k--", lw=2, label=f"envelope ({DISCRETE_METHOD})")
ax2.set(xlabel="r", ylabel=r"$-2\Delta\ln L$", ylim=(-1, 60))
ax2.legend()
plt.show()

# %% [markdown]
# **Comparison with native Combine at the low-r edge.** At r = 0.55 and 0.65 the polynomial (with its larger
# penalty) gives a lower NLL than the exponential (right panel), so the envelope should switch function there, as
# the exercise's own `part5_r_vs_pdfindex.png` shows. Native Combine v11.1 keeps the exponential at every point
# (open circles), ~1.9 higher in −2ΔlnL at r = 0.55. This is not a modelling difference:
# * Combine's scans with the index *frozen* to each function (`benchmarks/bench_combine.py`) agree with the
#   per-function curves here to 10⁻³, and their minima agree to 0.01;
# * all three methods here, including the JAX version of Combine's own algorithm, and combine-jax (another port
#   of it) find the switch.
#
# Freezing the POI and nuisances in Combine's candidate fits is *not* the reason: the frozen polynomial fit
# already beats the exponential. Native Combine's verbose log shows ROOT's `RooMinimizer` discrete loop running
# nested inside Combine's, comparing the functions without refitting them (the polynomial reported ≈ 3 above the
# exponential). The exact cause is still open; see `DISCRETE_PROFILING.md`.

# %% [markdown]
# ### Bias study with the envelope
# Fitting toys "with the index floating" is the standard bias study for discrete profiling: every toy is fitted
# with the profiling method and the chosen function is recorded. For 1000 toys this is a single `vmap` of
# `fit_discrete_p5` over the toys (starting, as Combine's `--setParameters pdfindex_Tag0=0`, from the exponential).

# %%
toys5 = generate_toys(jax.random.key(1), lambda p: model_p5(p, 0)[0], params_p5, N_TOYS)
toy_envelope = jax.jit(jax.vmap(lambda toy: fit_discrete_p5(toy)))
toy_fits, t = timed(toy_envelope, toys5, n=1)
r_env, toy_index = toy_fits.fit.values["r"], toy_fits.index[:, 0]
print(
    f"{N_TOYS} toys ({DISCRETE_METHOD}) in {t:.2f} s: {int(toy_fits.n_full.sum())} full + "
    f"{int(toy_fits.n_partial.sum())} partial fits"
)
print(
    "JAX     function chosen (exp, poly, pow):",
    np.bincount(np.asarray(toy_index), minlength=3) / N_TOYS,
    f" <r> = {float(r_env.mean()):.3f}",
)
if "bias_part5_envelope" in combine_ref:
    ci = np.asarray(combine_ref["bias_part5_envelope"]["pdfindex_Tag0"]).astype(int)
    print(
        "Combine function chosen (exp, poly, pow):",
        np.bincount(ci, minlength=3) / len(ci),
        f" <r> = {np.mean(combine_ref['bias_part5_envelope']['r']):.3f}",
    )

# %% [markdown]
# On exponential-truth toys the profiled fit picks the 4-parameter polynomial in about a third of the toys: it
# must beat the exponential by more than its extra penalty of 1.5 in NLL (3 in −2ΔlnL), which with three extra
# parameters happens with probability ≈ P(χ²₃ > 3) ≈ 0.39. Native Combine (different toys) keeps the starting
# function in 97% of them, consistent with the behaviour above. The fitted ⟨r⟩ is unbiased either way.

# %% [markdown]
# ## Part 6: multi-signal model, two categories
#
# ### Signal models
# Gaussians for ggH and VBF in Tag0 and Tag1 (the VBF-enriched category). The nominal shapes and the
# scale/smear variations need 4 × 5 = 20 fits to MC samples of equal size: **one vmapped fit**.

# %%
PROCS, CATS = ["ggH", "VBF"], ["Tag0", "Tag1"]
KEYS = [f"{p}_{c}" for p in PROCS for c in CATS]
VARS6 = ["", "_scaleUp01Sigma", "_scaleDown01Sigma", "_smearUp01Sigma", "_smearDown01Sigma"]
mc6 = {k + v: load("mc_part6.root", k + v) for k in KEYS for v in VARS6}
stacked6 = jax.tree.map(lambda *a: jnp.stack(a), *[unit_mean_weights(mc6[k + v]) for k in KEYS for v in VARS6])
# same Gaussian as in part 3, with the ranges of construct_models_part6.py (σ up to 3: Tag1 ggH is wider)
gauss_lik6 = Likelihood(gaussian_nll, {"mean": free(125.0, 124.0, 126.0), "sigma": free(2.0, 1.0, 3.0)})
fits6, t = timed(jax.jit(jax.vmap(gauss_lik6.fit)), stacked6)
mean6 = np.asarray(fits6.values["mean"]).reshape(len(KEYS), len(VARS6))
sigma6 = np.asarray(fits6.values["sigma"]).reshape(len(KEYS), len(VARS6))
print(f"20 Gaussian fits in one vmap: {t * 1e3:.1f} ms")

# the signal model itself has mean (MH + dMH)(1 + scale·η) and width σ(1 + smear·χ), dMH and σ fitted per proc×cat
sig_shape_lik = Likelihood(signal_shape_nll, sig_params | {"dMH": free(0.0, -2.0, 2.0)})
nominal = jax.tree.map(lambda *a: jnp.stack(a), *[unit_mean_weights(mc6[k]) for k in KEYS])
shape6 = jax.jit(jax.vmap(sig_shape_lik.fit))(nominal).values
SIG6 = {}
for i, k in enumerate(KEYS):
    proc = k.split("_")[0]
    SIG6[k] = {
        "dMH": float(shape6["dMH"][i]),
        "sigma": float(shape6["sigma"][i]),
        "scale": round(0.5 * (abs(mean6[i, 1] / mean6[i, 0] - 1) + abs(mean6[i, 2] / mean6[i, 0] - 1)), 4),
        "smear": round(0.5 * (abs(sigma6[i, 3] / sigma6[i, 0] - 1) + abs(sigma6[i, 4] / sigma6[i, 0] - 1)), 4),
        "N": float(jnp.sum(mc6[k]["w"])) * LUMI,  # σ·B·ε·L with ε = Σw/(σ·B)
    }
    print(
        f"{k}: dMH = {SIG6[k]['dMH']:+.6f}, sigma = {SIG6[k]['sigma']:.6f}, scale = {SIG6[k]['scale']:.4f}, "
        f"smear = {SIG6[k]['smear']:.4f}, N = {SIG6[k]['N']:.2f}"
    )

# %% [markdown]
# The scale/smear sizes agree with the exercise's `construct_models_part6.py`. For ggH in Tag1 our width
# (2.493) differs from RooFit's (2.466): at RooFit's values the NLL is 6.1 units *higher*. With MC weights of
# O(10⁻⁸) that difference is ~10⁻⁷ in RooFit's own NLL units, far below Minuit's stopping threshold (the
# same effect as in part 1, here much larger). The Combine reference model therefore uses a slightly
# different signal width in Tag1: it explains the small differences below (`r_VBF` = 0.550 here vs 0.548;
# with RooFit's signal shapes substituted this notebook gives r_ggH = 1.4830, r_VBF = 0.5473 and a
# correlation of −0.196, against Combine's 1.4822, 0.5477 and −0.199 from finite differences).

# %% [markdown]
# ### The combined model (`combineCards.py` + `multiSignalModel`)
# Two POIs, `r_ggH` and `r_VBF`, scale their process in both categories; each category has its own
# `MultiPdf` background (own index, own parameters and norm). The data carry one index per category.

# %%
LNN_P6 = {  # (category, process) -> {nuisance: κ or (κ_down, κ_up)}
    ("Tag0", "ggH"): {
        "lumi_13TeV": 1.016,
        "CMS_hgg_trigger": 1.002,
        "CMS_hgg_presel": 1.007,
        "CMS_hgg_phoIdMva": 1.05,
        "CMS_scale_j": (0.951, 1.056),
        "CMS_res_j": 1.01,
        "BR_hgg": (0.980, 1.021),
        "QCDscale_ggH": 1.039,
        "pdf_Higgs_ggH": 1.019,
        "alphaS_ggH": 1.026,
        "UnderlyingEvent": (0.989, 1.011),
        "PartonShower": (0.971, 1.029),
    },
    ("Tag0", "VBF"): {
        "lumi_13TeV": 1.016,
        "CMS_hgg_trigger": 1.022,
        "CMS_hgg_presel": 1.006,
        "CMS_hgg_phoIdMva": 1.05,
        "CMS_scale_j": (0.851, 1.144),
        "CMS_res_j": 1.03,
        "BR_hgg": (0.980, 1.021),
        "QCDscale_qqH": (0.997, 1.004),
        "pdf_Higgs_qqH": 1.021,
        "alphaS_qqH": 1.005,
        "UnderlyingEvent": (0.995, 1.008),
        "PartonShower": (0.955, 1.034),
    },
    ("Tag1", "ggH"): {
        "lumi_13TeV": 1.016,
        "CMS_hgg_trigger": 1.002,
        "CMS_hgg_presel": 1.007,
        "CMS_hgg_phoIdMva": 1.05,
        "CMS_scale_j": (0.951, 1.048),
        "CMS_res_j": 1.01,
        "BR_hgg": (0.980, 1.021),
        "QCDscale_ggH": 1.039,
        "pdf_Higgs_ggH": 1.019,
        "alphaS_ggH": 1.026,
        "UnderlyingEvent": (0.99, 1.01),
        "PartonShower": (0.963, 1.032),
    },
    ("Tag1", "VBF"): {
        "lumi_13TeV": 1.016,
        "CMS_hgg_trigger": 1.022,
        "CMS_hgg_presel": 1.006,
        "CMS_hgg_phoIdMva": 1.05,
        "CMS_scale_j": (0.842, 1.158),
        "CMS_res_j": 1.03,
        "BR_hgg": (0.980, 1.021),
        "QCDscale_qqH": (0.997, 1.004),
        "pdf_Higgs_qqH": 1.021,
        "alphaS_qqH": 1.005,
        "UnderlyingEvent": (0.98, 1.02),
        "PartonShower": (0.918, 1.086),
    },
}
data6 = {c: binned(load("data_part6.root", f"data_{c}")) for c in CATS}
data6_sb = {c: in_sidebands(load("data_part6.root", f"data_{c}")) for c in CATS}
sb6 = {c: {k: sideband_fit(k, data6_sb[c], suffix=f"_{c}") for k in BKG} for c in CATS}

params_p6 = {"r_ggH": free(1.0, 0.0, 2.0), "r_VBF": free(1.0, 0.0, 3.0)}
for c in CATS:
    n_c = float(data6[c]["w"].sum())
    params_p6[f"bkg_norm_{c}"] = free(n_c, 0.0, 3 * n_c)
    for k in BKG:
        params_p6 |= bkg_params(k, sb6[c][k], suffix=f"_{c}")
params_p6 |= {n: nuisance() for table in LNN_P6.values() for n in table} | {
    n: nuisance(-5.0, 5.0) for n in SHAPE_NUISANCES
}


def model_p6(p, c, index):
    pdfs, yields = [], []
    for proc in PROCS:
        s = SIG6[f"{proc}_{c}"]
        pdfs.append(signal_pdf(p, s["dMH"], s["sigma"], s["scale"], s["smear"]))
        yields.append(scaled(lnN(p, LNN_P6[(c, proc)]), p[f"r_{proc}"].get_value() * s["N"]))
    multipdf = MultiPdf([bkg_pdf(p, k, f"_{c}") for k in BKG], index, N_PARAMS)
    return [*pdfs, multipdf], [*yields, p[f"bkg_norm_{c}"].get_value()], multipdf.penalty


def nll_p6(p, d):
    total = constraint_nll(p)
    for i, c in enumerate(CATS):
        pdfs, yields, penalty = model_p6(p, c, d["index"][i])
        total += extended_nll(pdfs, yields, d[c]) + penalty
    return total


lik_p6 = Likelihood(nll_p6, params_p6)
SIZES6 = (len(BKG),) * len(CATS)  # 3 functions in each of the 2 categories -> 9 combinations
ENVELOPE6 = [n + f"_{c}" for c in CATS for k in BKG for n in BKG[k][0]]


@jax.jit
def fit_discrete_p6(data, cond=None, start=None):
    return fit_discrete(lik_p6, data, SIZES6, ENVELOPE6, cond, start)


best6, t = timed(fit_discrete_p6, data6)
best_p6 = best6.fit
ref6 = combine_ref.get("bestfit_part6", {})
print(
    f"{DISCRETE_METHOD} discrete profiling ({t * 1e3:.0f} ms, {int(best6.n_full)} full + {int(best6.n_partial)} partial "
    f"fits): functions = {[list(BKG)[int(i)] for i in best6.index]}, "
    f"r_ggH = {best_p6.values['r_ggH']:.4f}, r_VBF = {best_p6.values['r_VBF']:.4f}"
)
print(
    f"   [Combine: indices = {ref6.get('pdfindex_Tag0', ['-'])[0]}, {ref6.get('pdfindex_Tag1', ['-'])[0]}, "
    f"r_ggH = {ref6.get('r_ggH', ['-'])[0]}, r_VBF = {ref6.get('r_VBF', ['-'])[0]}]"
)

# %% [markdown]
# ### The three discrete-profiling methods side by side
# Same data and model, each method from its own starting point (RooFit's loop always starts from all indices 0).
# With 2 categories × 3 functions the exact envelope needs 9 full fits; the sweeps visit the 1 + 2 + 2 = 5
# "orthogonal" combinations per pass, RooFit with full fits, Combine with partial ones plus a full fit per pass.

# %%
for m in DISCRETE_FITS:
    res, t = timed(jax.jit(lambda d, m=m: fit_discrete(lik_p6, d, SIZES6, ENVELOPE6, method=m)), data6)
    print(
        f"{m:8s}: functions = {[list(BKG)[int(i)] for i in res.index]}, NLL − selected = "
        f"{float(res.fit.nll - best_p6.nll):+.1e}, {int(res.n_full)} full + {int(res.n_partial)} partial fits, "
        f"{t * 1e3:.0f} ms"
    )

# %% [markdown]
# ### Profiled 1D scans, 2D scan and correlation
# A 1D scan profiles the other POI, all nuisances and the background functions (with `DISCRETE_METHOD`):
# one vmap over the 20 points. The 2D scan uses Combine's 29 × 29 grid (`--points 800`), batched with `lax.map`.


# %%
@jax.jit
def scan6(data, points, start):
    """−2ΔlnL over `points` (dict poi -> values), discrete-profiled with DISCRETE_METHOD."""
    fits = jax.vmap(lambda pt: fit_discrete_p6(data, lik_p6.cond(**pt), start))(points)
    return 2 * (fits.fit.nll - start.fit.nll), fits


scans_p6 = {}
for poi, (lo, hi) in [("r_ggH", (0.0, 2.0)), ("r_VBF", (0.0, 3.0))]:
    pts = grid(lo, hi, 20)
    (dnll, fits), t = timed(scan6, data6, {poi: pts}, best6, n=1)
    scans_p6[poi] = (pts, dnll)
    print(f"{poi}: 20 points in {t:.2f} s ({int(fits.n_full.sum())} full + {int(fits.n_partial.sum())} partial fits)")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, poi in zip(axes, scans_p6, strict=True):
    plot_scans(
        [(*scans_p6[poi], f"profiled ({DISCRETE_METHOD})")], poi=poi, ref_keys=[f"scan_part6_{poi}"], ax=ax, ylim=10
    )
plt.show()

# %%
n2 = 29
gx, gy = grid(0.5, 2.5, n2), grid(-1.0, 2.0, n2)
mx, my = jnp.meshgrid(gx, gy, indexing="ij")
points2d = {"r_ggH": mx.ravel(), "r_VBF": my.ravel()}


@jax.jit
def scan2d(data, start):
    def point(pt):
        res = fit_discrete_p6(data, lik_p6.cond(**pt), start)
        return 2 * (res.fit.nll - start.fit.nll), res.n_full, res.n_partial

    return jax.lax.map(point, points2d, batch_size=128)


(dnll2d, n_full2d, n_partial2d), t = timed(scan2d, data6, best6, n=1)
print(
    f"2D scan ({DISCRETE_METHOD}): {n2 * n2} points, {int(n_full2d.sum())} full + {int(n_partial2d.sum())} partial "
    f"fits in {t:.1f} s"
)

fig, ax = plt.subplots(figsize=(9, 8))
z = np.asarray(dnll2d).reshape(n2, n2)
pc = ax.pcolormesh(np.asarray(gx), np.asarray(gy), z.T, vmax=20, cmap="viridis_r", shading="nearest")
ax.contour(np.asarray(gx), np.asarray(gy), z.T, levels=[2.30, 5.99], colors="w", linewidths=5, linestyles=["-", "--"])
if "scan2d_part6" in combine_ref:
    r = combine_ref["scan2d_part6"]
    zc = 2 * np.asarray(r["deltaNLL"][1:]).reshape(n2, n2)
    ax.contour(
        np.asarray(gx), np.asarray(gy), zc.T, levels=[2.30, 5.99], colors="r", linewidths=1.5, linestyles=["-", "--"]
    )
    ax.plot([], [], "r", label="native Combine")
ax.plot(best_p6.values["r_ggH"], best_p6.values["r_VBF"], "w+", ms=15, mew=3, label="best fit")
ax.plot(1, 1, "rD", label="SM")
ax.plot([], [], "w", lw=5, label=f"JAX ({DISCRETE_METHOD}): 68% / 95% CL")
fig.colorbar(pc, label=r"$-2\Delta\ln L$")
ax.set(xlabel=r"$r_{ggH}$", ylabel=r"$r_{VBF}$")
ax.legend(loc="lower right")
plt.show()

# %%
# covariance at the best fit, with the selected functions; parameters of the inactive alternatives
# do not enter the likelihood (zero rows in the Hessian) and are left out
inactive = []
for c, index in zip(CATS, best6.index, strict=True):
    for i, (names, *_) in enumerate(BKG.values()):
        if i != int(index):
            inactive += [n + f"_{c}" for n in names]
names6, cov6 = lik_p6.covariance(data6 | {"index": best6.index}, best_p6, exclude=inactive)
i, j = names6.index("r_ggH"), names6.index("r_VBF")
corr = cov6[i, j] / jnp.sqrt(cov6[i, i] * cov6[j, j])
ref_corr = combine_ref.get("correlation_part6")
ref_c = ref_corr["values"][ref_corr["labels"].index("r_ggH")][ref_corr["labels"].index("r_VBF")] if ref_corr else "-"
print(f"corr(r_ggH, r_VBF) = {float(corr):.3f}   [Combine robustHesse: {ref_c}]")

# %% [markdown]
# ### Impacts
# The part-3 procedure for both POIs at once (the exercise's `-P r_ggH -P r_VBF --robustFit 1`), with every fit
# discrete-profiled (`fit_discrete_p6` with `DISCRETE_METHOD`): fixing a parameter at ±1σ may change the chosen
# background functions. As in Combine, the parameters of the functions not chosen at the best fit do not take
# part (they do not enter the likelihood there), which leaves 21 parameters. `Likelihood.impacts` takes the
# discrete-profiled fit as its `fit` and the Hessian uncertainties of the active parameters as starting steps;
# both POIs are read from the same fits. One vmap: 21 parameters × 2 sides × 5 iterations, each fit profiling
# the 9 function combinations.

# %%
POIS6 = ["r_ggH", "r_VBF"]
impact_names6 = [n for n in names6 if n not in POIS6]  # the parameters of the covariance above (active ones)
sigmas6 = jnp.sqrt(jnp.diag(cov6))[jnp.array([names6.index(n) for n in impact_names6])]


@jax.jit
def impacts6(data, start, sigmas):
    def profiled(d, cond, init):
        return fit_discrete_p6(d, cond, start).fit

    return lik_p6.impacts(data, start.fit, POIS6, impact_names6, fit=profiled, sigmas=sigmas)


(theta6, poi_at6), t = timed(impacts6, data6, best6, sigmas6, n=1)
print(f"impacts of {len(impact_names6)} parameters on r_ggH and r_VBF ({DISCRETE_METHOD}): {t:.2f} s")

ref_imp6 = {p["name"]: p for p in combine_ref.get("impacts_part6", {}).get("params", [])}
aliases6 = {f"bkg_norm_{c}": f"shapeBkg_bkg_mass_ch{i + 1}__norm" for i, c in enumerate(CATS)}  # combineCards names
for poi in POIS6:
    delta = np.asarray(poi_at6[poi]) - float(best_p6.values[poi])
    top = np.argsort(-np.max(np.abs(delta), axis=1))[:5]
    print(
        f"{poi} top 5 (Δ at −1σ / +1σ): "
        + ", ".join(f"{impact_names6[i]} {delta[i, 0]:+.3f}/{delta[i, 1]:+.3f}" for i in top)
    )
    if ref_imp6:
        rr = [ref_imp6[aliases6.get(impact_names6[i], impact_names6[i])][poi] for i in top]
        print("   [Combine, same parameters: " + ", ".join(f"{r[0] - r[1]:+.3f}/{r[2] - r[1]:+.3f}" for r in rr) + "]")

fig, axes = plt.subplots(1, 2, figsize=(18, 11))
for ax, poi in zip(axes, POIS6, strict=True):
    plot_impacts(ax, impact_names6, poi_at6[poi], best_p6.values[poi], poi, ref_imp6, aliases6)
plt.tight_layout()
plt.show()

# %% [markdown]
# The rankings answer the exercise's question. `r_ggH` is limited by the ggH yield uncertainties (jet energy scale,
# photon ID, QCD scale) and by the background normalisation of Tag0, where most ggH events are. `r_VBF` is limited by
# the background normalisation of Tag1, the VBF-enriched category, by the jet energy scale (κ up to 0.84/1.16 for
# VBF) and by the parton shower. The theory uncertainties of one process barely move the other POI.
#
# Native Combine (markers) agrees to ≈ 0.002 on every highly ranked impact: the same offsets as in part 3 (its r̂
# stops within MIGRAD's tolerance) plus RooFit's Tag1 signal width. Its crossing search again returns a zero-width
# interval for one unconstrained background slope (`alpha_Tag1`). `combineTool.py` runs one Combine process per
# parameter (67.3 s); here the 21 parameters, both sides and all their discrete-profiled fits are one program (3.6 s).

# %% [markdown]
# ## Scaling to many devices
#
# Every batched workload above (toys, envelope toys, scans) is a `vmap` over a leading batch axis, so
# multi-device execution only needs that axis to be distributed. `benchmarks/bench_sharding.py` does it in
# two ways, with no change to the model code: SPMD (`jax.jit` with the batch axis sharded over a device
# mesh) and per-device dispatch (one jitted call per device on its chunk, run concurrently by JAX's
# asynchronous dispatch). (`jax.shard_map` does not work yet: inside it, lineax rejects the quasi-Newton operator
# because its input/output structures differ by the manual-mesh sharding annotation.)
#
# On this laptop the "devices" are host CPU devices forced with `--xla_force_host_platform_device_count`
# (Apple M4 Max, 14 cores). Wall time in seconds:
#
# | devices | 1000 toys, fit + singles (SPMD) | 1000 envelope toys (SPMD) | 2D scan, 7569 fits (per-device) |
# |---|---|---|---|
# | 1 | 2.86 | 1.71 | 10.5 |
# | 2 | 1.98 | 1.22 | 10.7 |
# | 4 | 1.50 | 1.03 | 9.9 |
# | 8 | 1.31 | 1.11 | 10.7 |
#
# Gains on one CPU are modest because XLA:CPU already spreads a single large vmapped batch over the cores
# (a one-device run uses ~4 cores), and the forced host devices share one thread pool. A vmapped
# `while_loop` also runs until its slowest lane converges, so the 2D scan (lanes far from the best fit
# converge slowly) is better served by independent per-device loops than by SPMD, where every iteration
# synchronises across shards. Real multi-device scaling needs real devices: the same script runs unchanged on
# a multi-GPU node (`pixi run -e cuda python benchmarks/bench_sharding.py`); that measurement is still to do.
#
# On one GPU (RTX 4080 SUPER) the framework notebook's chunk sweep (its section "Scaling to many devices") finds every
# split of a batch slower than the whole batch at once: the 2D scan takes 2.7 s as one batch, 4.2 s in chunks of 128.

# %% [markdown]
# ## Performance
#
# CPU measurements on one machine (Apple M4 Max, float64), all tools on 2027-01-01, one after the other. Native
# **Combine v11.1** (conda-forge, ROOT 6.40, `benchmarks/bench_combine.py`): wall time of the tutorial's command, of
# which ≈ 0.2 s is process start-up. **This notebook** (`NOTEBOOK=parametric_exercise_original pixi run bench-jax`):
# steady-state wall time of the compiled call, with the one-off compilation in parentheses (optimistix DFP,
# numerically normalised power law). The times printed by the cells above come from this notebook's own run and differ
# by run-to-run noise (5–10%).
#
# The GPU columns come from another machine: an NVIDIA GeForce RTX 4080 SUPER (16 GB; a consumer card, whose float64
# throughput is 1/64 of its float32) with an AMD Ryzen 7 7800X3D CPU, JAX 0.12.1 with CUDA 13, December 2026; steady
# state only. In float64 the notebook runs there with no change, in the CUDA environment
# (`NOTEBOOK=parametric_exercise_original pixi run -e cuda bench-jax`); float32 needs `JAX_ENABLE_X64=0`, which skips
# the notebook's float64 switch. "–" in a GPU column: rows added after the GPU runs. Bold: the fastest of this
# machine's columns (combine-jax by its fits, without the rows marked ³); compare the GPU with its own machine's CPU
# (below).
#
# | task (exercise part) | native Combine / RooFit ¹ | hep-combine | combine-jax: fits (command) ² | this notebook, CPU | GPU, float64 | GPU, float32 † |
# |---|---|---|---|---|---|---|
# | signal fit to simulation, SumW2 errors (1) ¹ | 18 ms | – | – | **3.8 ms** (0.24 s) | – | – |
# | background fit to the sidebands (1) ¹ | 0.93 ms | – | – | **0.51 ms** (104 ms) | – | – |
# | best fit, unbinned 10k events (2) | 0.42 s | 25 ms | 7.5 ms (7.15 s) | **3.1 ms** (138 ms) | 3.1 ms | 2.1 ms |
# | same, 320 bins (2) | 0.42 s | 50 ms | 3.1 ms (6.06 s) | **0.15 ms** (0.21 s) | 1.8 ms | 2.0 ms |
# | 68% interval, `--algo singles` (2) | 0.41 s | 49 ms | 44 ms (7.11 s) | **21 ms** (0.37 s) | 10 ms | 7.7 ms |
# | 20-point scan (2) | 0.43 s | 50 ms | 42 ms (7.11 s) | **23 ms** (0.26 s) | 12 ms | 1.8 ms |
# | expected (Asimov) 20-point scan (2) | 0.41 s | 26 ms | **8.9 ms** (6.59 s) | 10 ms (0.27 s) | – | – |
# | goodness of fit (saturated), data (2) | 0.42 s | – | 3.0 ms (6.59 s) | **0.17 ms** (0.24 s) | 4.6 ms | 2.6 ms |
# | goodness of fit, 1000 toys: generate + fit (2) | 1.68 s | – | 0.33 s (30.1 s) ³ | **0.68 s** (0.92 s) | 143 ms | 3.3 ms |
# | fits of the 5 signal-shape variations (3) ¹ | 79 ms | – | – | **17 ms** (179 ms) | – | – |
# | best fit with 14 nuisances (3) | 0.46 s | 25 ms | 18 ms (7.61 s) | **5.4 ms** (0.38 s) | 6.3 ms | 6.0 ms |
# | 20-point scan with systematics (3) | 0.77 s | 154 ms | 183 ms (7.61 s) | **50 ms** (0.91 s) | 28 ms | 5.3 ms |
# | stat-only scan, frozen at best fit (3) | 0.45 s | 50 ms | 43 ms (7.07 s) | **31 ms** (0.89 s) | 23 ms | 3.5 ms |
# | scan with the theory group frozen (3) | 0.61 s | 87 ms | 133 ms (7.64 s) | **51 ms** (0.82 s) | – | – |
# | impacts of 16 parameters (3) | 20.4 s | 2.29 s | **0.41 s** (9.68 s) | 0.55 s (1.55 s) | 0.23 s | 18 ms ‡ |
# | sideband fits of the 3 functions (4) ¹ | 9.2 ms | – | – | **2.7 ms** (0.36 s) | – | – |
# | fit to the data, exponential (4) | 0.43 s | 24 ms | 3.9 ms (6.63 s) | **0.34 ms** (0.62 s) | – | – |
# | fit to the data, polynomial (4) | 0.41 s | 24 ms | 3.2 ms (6.64 s) | **0.49 ms** (0.62 s) | – | – |
# | fit to the data, power law (4) | 0.42 s | 44 ms | 3.4 ms (7.09 s) | **0.50 ms** (0.71 s) | – | – |
# | generate 1000 toys (4) | 0.75 s | – | – | **77 ms** (0.80 s) | 1.0 ms | 0.77 ms |
# | fit 1000 toys + singles (4) | 10.5 s | – | 25.0 s (1969 s) ³ | **2.41 s** (1.99 s) | 0.57 s | 157 ms |
# | discrete-profiled best fit (5)* | 0.43 s | 49 ms | 3.7 ms (6.61 s) | **3.4 ms** (1.63 s) | 51 ms | 35 ms |
# | discrete-profiled 20-point scan (5) | 0.54 s | 0.50 s § | **42 ms** (8.13 s) § | 88 ms (1.48 s) | 86 ms | 37 ms |
# | 20-point scans, each function fixed: 3 scans (5) | 1.53 s | 0.23 s | **29 ms** (19.8 s) | 79 ms (1.63 s) | – | – |
# | 1000 toys, discrete profiling (5) | 6.18 s | – | 2.39 s (34.0 s) ³ | **1.69 s** (1.30 s) | 0.39 s | 50 ms |
# | fits of 20 signal samples: 4 × 5 variations (6) ¹ | 0.32 s | – | – | **118 ms** (0.24 s) | – | – |
# | signal-shape fits of the 4 samples (6) ¹ | 65 ms | – | – | **17 ms** (176 ms) | – | – |
# | sideband fits, 2 categories × 3 functions (6) ¹ | 13 ms | – | – | **3.8 ms** (0.70 s) | – | – |
# | best fit, 2 categories × 3 pdfs (6) | 0.47 s | 152 ms | **10 ms** (7.64 s) | 35 ms (3.68 s) | 0.25 s | 101 ms |
# | profiled 1D scan r_ggH (6) | 0.94 s | 2.23 s § | **140 ms** (9.63 s) § | 0.45 s (2.84 s) | 0.29 s | 111 ms |
# | profiled 1D scan r_VBF (6) | 1.04 s | 2.56 s | **110 ms** (9.63 s) | 0.44 s (2.80 s) | 0.29 s | 107 ms |
# | 2D scan, 29 × 29 points (6) | 16.3 s | 92.3 s ‖ | **4.81 s** (19.9 s) § | 11.1 s (4.98 s) | 3.55 s | 0.88 s |
# | covariance (`--robustHesse` / AD Hessian) (6) | 0.55 s | – | 71 ms (13.2 s) | **0.39 ms** (1.29 s) | 1.4 ms | 0.82 ms |
# | impacts of 21 parameters on r_ggH and r_VBF (6) | 67.3 s | 45.7 s | **0.48 s** (25.4 s) | 3.57 s (3.98 s) | 1.55 s | 0.57 s ‡ |
#
# \* Not a command of the exercise (part 5 only scans), run on the same inputs and options (`bench_combine.py`, step
# `bestfit_part5_envelope`).
#
# **hep-combine** (2.4.0, a Rust rewrite of Combine, `benchmarks/bench_hep_combine.py`): wall time of Combine's own
# command, read from Combine's workspaces. Impacts: one initial fit, then one process per parameter, as
# `combineTool.py`. **combine-jax** (`benchmarks/bench_combine_jax_cli.py`): Combine's commands through its CLI.
#
# ¹ Not Combine commands: the model-building fits of parts 1, 3, 4 and 6, done with RooFit
# (`benchmarks/bench_roofit.py`, time of the fits only). "–" there for hep-combine and combine-jax: they start from a
# finished workspace.
#
# ² combine-jax: first the time in its compiled fits, which is what compares with this notebook's column; in
# parentheses the wall time of the whole command with its compiled programs already cached on disk (start-up, native
# Combine preparing the data set, import of the ROOT model, bookkeeping). The first command, with compilation, takes
# 8–26 s. It has no toy generation of its own (native Combine's toys: "–"). Its impacts of part 6 cover 19 of the 21
# parameters: it cannot fix a background shape parameter while the function choice is profiled.
#
# ³ Fits only: the toys were generated by native Combine. For part 4 the whole command takes 33 min (without cached
# programs): it makes 25,051 fits and after each one rewrites a JSON report that holds all fits so far.
#
# § These find a lower NLL than native Combine at points far from the best fit (Combine's −2ΔlnL > 9), by up to 1.9
# (part 5), 6.4 (part 6, r_ggH) and 6.7 (2D). In the 1D scans these are the points at small r, where the polynomial
# becomes the best function and Combine's discrete search stays on the exponential. This notebook's exact envelope
# finds the same lower values, in the 2D scan within 0.09 of combine-jax's (its Tag1 signal width differs slightly
# from RooFit's, see part 6). At all other points, and in all other scans, hep-combine agrees with Combine to 0.002 in
# −2ΔlnL and combine-jax to 3·10⁻⁴.
#
# ‖ hep-combine lays 800 points out as 28 × 28 including the edges, Combine as 29 × 29 bin centres: 7% fewer points.
#
# "–" for hep-combine: on workspaces with parametric shapes it has no goodness of fit, no `--robustHesse`, and neither
# saves nor reads toys. Its own toy study (`bias-study`) does run (191 s for 1000 toys, each fitted with 4 models),
# but on this model its pulls are 6–7 wide and its 68% intervals cover the truth in 6–9% of the toys, also when it
# fits the function it generated; the cause was not investigated, so no time is given.
#
# † **float32 is not of closure quality.** The NLL is a sum over 10⁴ events of about −4·10⁴, which float32 resolves to
# ≈ 0.01–0.03: the 68% interval is [1.3381, 1.7601] instead of [1.3373, 1.7609], scans differ from Combine's by up to
# 0.18 in −2ΔlnL, and the part-6 fit stops at r_ggH = 1.4973, r_VBF = 0.5328 instead of 1.4826, 0.5501. ‡ The
# impacts, which need where the NLL rises by 0.5, are wrong. Before float32 can be used the NLL needs offsetting (each
# event's log-density relative to a reference point, as RooFit's offsetting) or float64 accumulation.
#
# **GPU vs CPU, on the GPU machine** (its Ryzen CPU in float64: `results/jax_timings_cpu_original_ryzen.json`).
# Batched work gains 1.1–8× in float64 (2D scan 3.55 s vs 17.5 s, 1000 toys 0.57 s vs 3.22 s, part-6 impacts 1.55 s vs
# 4.08 s) and another 2.6–43× in float32. Single fits are slower on the GPU (part 6: 0.25 s vs 41 ms): a lone fit is a
# `while_loop` of small kernels whose launches cost more than their arithmetic.
#
# The discrete-profiled rows above use `DISCRETE_METHOD = "exact"`. The same tasks with the three methods
# (steady-state time; full + partial fits run):
#
# | task | exact | roofit | combine | native Combine | hep-combine | combine-jax: fits |
# |---|---|---|---|---|---|---|
# | best fit (5) | 3.4 ms (3) | 2.0 ms (4) | 1.7 ms (2 + 3) | 0.43 s | 49 ms | 3.7 ms |
# | 20-point scan (5) | 88 ms (60) | 159 ms (80) | 106 ms (42 + 66) | 0.54 s | 0.50 s | 42 ms |
# | 1000 toys (5) | 1.69 s (3000) | 3.30 s (4000) | 2.77 s (2320 + 3960) | 6.18 s | – | 2.39 s |
# | best fit (6) | 35 ms (9) | 9.8 ms (6) | 6.6 ms (2 + 5) | 0.47 s | 152 ms | 10 ms |
# | 1D scans r_ggH / r_VBF (6) | 0.45 s / 0.44 s (180 / 180) | 0.59 s / 0.72 s (132 / 120) | 0.32 s / 175 ms (46 + 130 / 40 + 100) | 0.94 s / 1.04 s | 2.23 s / 2.56 s | 140 ms / 110 ms |
# | 2D scan (6) | 11.1 s (7569) | 20.5 s (5417) | 10.4 s (1882 + 5205) | 16.3 s | 92.3 s | 4.81 s |
#
# A single discrete-profiled fit is cheapest with Combine's loop (fewest and smallest fits). Batched over scan points
# or toys on a CPU, the exact envelope wins in part 5 (scan, toys) although it does 1.4–4× more full fits: its fits
# for one point all run at once, while the sweeps run several stages one after the other (Combine: candidates, then a
# full fit, then a confirming pass; RooFit: every candidate after the previous one), and a batched stage lasts as long
# as its slowest lane. In part 6 Combine's loop is faster (1D scans 1.4–2.5×, 2D scan 1.07×), its sweeps converging
# after one pass. All three choose the same functions and give the same likelihood values.
#
# **pyhs3**, every backend (`benchmarks/bench_pyhs3.py`, `pixi run -e hs3 bench-pyhs3`). pyhs3 builds the likelihood and
# compiles the NLL and its gradient with one backend per column (PyTensor C (CVM), C (fused), numba, JAX); it has no
# minimiser, so iminuit minimises the compiled function in each of those columns, with its default strategy 1: MIGRAD
# for fits (one per scan point), MINOS for the 68% interval and the impacts' ±1σ crossings, then a fit at each crossing
# as Combine's impacts. In the `pyhs3.jaxify` column pyhs3's likelihood is converted to a JAX function and minimised
# this notebook's way: jitted, optimistix BFGS, scans as one `vmap` (pyhs3 has no crossing search of its own: "–"). The
# part-2 unbinned rows run on the part-2 likelihood rebuilt from standard RooFit classes (`benchmarks/export_hs3.py`);
# all others on Combine's own workspaces, exported with the HS3 support of Combine [PR
# #1297](https://github.com/cms-analysis/HiggsAnalysis-CombinedLimit/pull/1297) (`benchmarks/export_hs3_combine.py`;
# that build, which needs ROOT 6.40, is used only for the export: every native-Combine number here is the conda-forge
# release 11.1). Every backend reproduces Combine: r = 1.5472 (unbinned) and 1.5482 (320 bins), the interval [1.3373,
# 1.7610], q = 285.175; in part 3 r = 1.5604, the impacts of this notebook (jet energy scale +0.080 / −0.083) and
# most scan points within 0.01 of Combine's (single far points up to 0.06, where MIGRAD stops early; the expected scan
# as this notebook's, whose Asimov data set it uses).
#
# | task (exercise part) | PyTensor C (CVM) | PyTensor C (fused) | numba | JAX | `pyhs3.jaxify` + optimistix BFGS + `vmap` | this notebook |
# |---|---|---|---|---|---|---|
# | signal fit to simulation, SumW2 errors (1) | 11 ms | 5.9 ms | **0.70 ms** | 5.2 ms | 2.2 ms | 3.8 ms |
# | best fit, unbinned 10k events (2) | 13 ms | 14 ms | 7.3 ms | 10 ms | 6.3 ms | **3.1 ms** |
# | 20-point scan (2) | 114 ms | 109 ms | 64 ms | 93 ms | 35 ms | **23 ms** |
# | 68% interval, MINOS / `--algo singles` (2) | 21 ms | 20 ms | **11 ms** | 15 ms | – | 21 ms |
# | best fit, 320 bins (2) | 2.7 ms | 1.9 ms | 0.56 ms | 2.0 ms | 0.20 ms | **0.15 ms** |
# | expected (Asimov) 20-point scan (2) | 31 ms | 26 ms | 12 ms | 20 ms | 19 ms | **10 ms** |
# | goodness of fit (saturated), data (2) | 2.8 ms | 1.9 ms | 0.56 ms | 2.0 ms | 0.21 ms | **0.17 ms** |
# | goodness of fit, 1000 toys: generate + fit (2) ⁴ | 38.5 s | 49.4 s | 22.7 s | 25.7 s | – | **0.68 s** |
# | fits of the 5 signal-shape variations (3) | 47 ms | 28 ms | **2.9 ms** | 22 ms | 13 ms | 17 ms |
# | best fit with 14 nuisances (3) | 141 ms | 130 ms | 65 ms | 81 ms | 21 ms | **5.4 ms** |
# | 20-point scan with systematics (3) | 4.58 s | 3.78 s | 2.38 s | 2.25 s | 168 ms | **50 ms** |
# | stat-only scan, frozen at best fit (3) | 174 ms | 153 ms | 89 ms | 102 ms | 45 ms | **31 ms** |
# | scan with the theory group frozen (3) | 2.77 s | 2.42 s | 1.37 s | 1.27 s | 146 ms | **51 ms** |
# | impacts of 16 parameters (3) | 6.08 s | 5.86 s | 2.64 s | 3.77 s | – | **0.55 s** |
# | fit to the data, exponential (4) | 41 ms | 20 ms | 3.1 ms | 15 ms | 0.36 ms | **0.34 ms** |
# | fit to the data, polynomial (4) | 58 ms | 28 ms | 4.4 ms | 21 ms | 0.69 ms | **0.49 ms** |
# | fit to the data, power law (4) | 46 ms | 22 ms | 4.7 ms | 20 ms | 0.62 ms | **0.50 ms** |
# | generate 1000 toys (4) ⁴ | 0.30 s | 0.31 s | 0.30 s | 0.30 s | – | **77 ms** |
# | fit 1000 toys + interval (4) ⁴ | 448 s | 515 s | 209 s | 242 s | – | **2.41 s** |
# | fits of 20 signal samples: 4 × 5 variations (6) | 164 ms | 113 ms | **12 ms** | 92 ms | 53 ms | 118 ms |
# | signal-shape fits of the 4 samples (6) | 30 ms | 22 ms | **2.4 ms** | 17 ms | 10 ms | 17 ms |
# | NLL + gradient, one call (2) | 268 µs | 282 µs | 155 µs | 212 µs | – | – |
# | compile, part-2 / part-3 likelihood ⁵ | 0.96 s / 0.50 s | 159 ms / 0.29 s | 0.77 s / 0.47 s | 0.41 s / 0.49 s | 0.21 s / 2.44 s | 138 ms / 0.38 s |
#
# ⁴ pyhs3 can only swap the data of a compiled likelihood for binned channels, so the toys use HS3 v0.3's
# `bincounts_extended_dist` (`binned_model` in `bench_pyhs3.py`): the same model, but integrated over each bin instead
# of taken at the bin centre as Combine does (q of the data 285.042 instead of 285.175, as expected). One fit after
# the other, interval from MINOS; all 1000 toys converged, p-value 0.949, pulls of mean -0.15 and width 1.01. "–" for
# `jaxify`: it bakes the data into the function. ⁵ With PyTensor's compilation cache filled; part 3 of the `jaxify`
# column includes the fit and two scans.
#
# Not possible in pyhs3: parts 5–6 with discrete profiling (no MultiPdf, and Combine's `RooMultiPdf` has no HS3
# export). pyhs3's fastest backend with iminuit is 2.4–12× slower per fit than this notebook, 1.2–45× on scans and
# impacts (part 3 most: every conditional fit restarts MIGRAD with 16 free parameters on 10k events) and 33–87× on
# toys; its batched path (`jaxify` + `vmap`) takes 1.1–4× this notebook's time. numba with iminuit is faster in MINOS
# for the 68% interval and in the small fits to simulated signal (5–10×).
#
# **Reading the numbers.**
# * The model is tiny (≤ 33 parameters, 10k events or 640 bins) and Combine is fast: a fit is a few ms in any
#   implementation, and a Combine command is dominated by process start-up and I/O.
# * Against native Combine the gains are in *batched* work, because a batch is one compiled program instead of a loop
#   over fits or processes: impacts 37× (part 3) and 19× (part 6), toy fits 4.3×, goodness-of-fit toys 2.5×,
#   discrete-profiled toys 3.6×, single-category scans 6–39×. The part-6 scans gain least (1D 2.1–2.4×, 2D 1.5×): 33
#   parameters and up to 9 fits per point, and on a CPU a batch of fits runs no faster than the fits one by one (one
#   fit: 1.4 ms; 7569 one by one ≈ 10.4 s; batched 11.1 s), since every batch waits for its slowest fit. RooFit's fits
#   of the model building are 2.7–5× slower than ours (the single sideband fit of part 1: 0.93 ms against 0.51 ms).
# * **hep-combine** is the fastest way to run Combine's commands on single-category models: 5–18× faster than native
#   Combine in parts 2–4, mostly because it starts in milliseconds, with the same results. With discrete profiling
#   over two categories it is slower than native Combine: 2.23 s against 0.94 s for a 1D scan, 92.3 s against 16.3 s
#   for the 2D scan. Where best fits differ (part 3: r = 1.5604, Combine 1.5585), it is at the same minimum as this
#   notebook; Combine stops within Minuit's tolerance.
# * **combine-jax** is the fastest in the discrete-profiled scans and in the impacts: 2.1–4× faster than this
#   notebook's exact envelope in part 5's scan and in part 6, 1.3× and 7× in the impacts. It does less work, not the
#   same work faster: one chain of MIGRAD fits per point, started at the best fit and stopped at Minuit's tolerance
#   (28 steps per point of the 2D scan), where the exact envelope runs 9 full fits of ≈ 170 steps. This notebook is
#   2.4–21× faster in single fits without discrete profiling and 0.9–4× in the scans and intervals of parts 2–3.
#   Around the fits, a combine-jax command takes at least 6 s.
# * One-off compilation costs 0.1–5 s per program. It is paid once per model and set of shapes (data, parameter values
#   and fixed parameters are all runtime arguments), and could be cached on disk.
# * The numerics agree with Combine to 10⁻³ in −2ΔlnL in the scans of parts 2 and 3 that profile every nuisance (the
#   expected scan to 0.14: our Asimov data set has 1600 bins, Combine's is binned differently), to 0.01 and 0.03 in
#   the two that freeze nuisances at their best-fit values (Combine stops at slightly different ones), and to 0.09 in
#   part 6, where our Tag1 signal width differs slightly from RooFit's; where best fits differ, our minimum is lower
#   (part 3) or Combine's discrete search stops early (parts 5 and 6).

# %% [markdown]
# ## What this notebook added to the `ever*` stack
#
# | piece | where it would live |
# |---|---|
# | analytic `Exponential.integrate`, `Chebychev`, `MultiPdf` (traced index + penalty) | paramore |
# | `GenericPdf` normalised with `romberg` (RooFit's `RooIntegrator1D`, jittable, `custom_jvp`) | paramore (`BasePDF.integrate`) |
# | weighted / binned extended NLL (`extended_nll`, `shape_nll`) | paramore (`create_extended_nll`) |
# | conditions as data (mask + values) for vmappable conditional fits | everwillow |
# | `singles` (both profile crossings at once), vectorised impacts | everwillow (`uncertainty`) |
# | discrete profiling: `fit_discrete_exact` (vmap), `fit_discrete_roofit` and `fit_discrete_combine` sweeps | everwillow / paramore |
# | toy generation with nuisances drawn from their priors | evermore (`sample`) / everwillow (`toys`) |
#
# **Changed in a package:** everwillow's `fit` now hands optimistix the free parameters as one flat vector.
# Before, the quasi-Newton solver carried an n×n pytree of pytrees (n² scalar leaves) and compilation time grew
# quadratically: a 20-parameter fit compiled in 12 s instead of 0.5 s, and the vmapped toy study of part 4
# (fit + singles) was still compiling after 30 minutes (2 s now). Details, test changes and further candidates are in `UPSTREAM.md`.
