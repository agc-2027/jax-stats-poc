"""Time pyhs3, for each backend, on HS3 exports of the exercise's likelihoods.

Part 2 (`main`): the part-2 likelihood rebuilt from standard RooFit classes (export_hs3.py). For every pyhs3 backend
we time the compilation of the NLL (+ gradient), one value-and-gradient call, a MIGRAD fit (iminuit, with the
analytic gradient) and a 20-point profile scan done the usual way (one conditional fit per point). The JAX
transpilation (`pyhs3.jaxify`) is also used the way this notebook uses JAX: jitted, minimised with optimistix BFGS
and vmapped over the scan.

Combine's own workspaces (`bench_parts`): exported with Combine PR #1297 (export_hs3_combine.py; results/hs3/), the
tasks of bench_jax.py that pyhs3 can run, with every backend: the 68% interval of r (MINOS), the binned best fit,
goodness of fit on the data, and in part 3 the best fit, the 20-point scans (all nuisances floating, and frozen at
the best fit) and the impacts of the 16 other parameters (MINOS crossings + a fit at each); the fits and scans also
with jaxify + optimistix + vmap. Toys (1000 for the goodness of fit and for part 4's bias study) need the data as an
input of the compiled NLL, which pyhs3 has only for binned channels: `binned_model` rewrites those exports with HS3
v0.3's `bincounts_extended_dist`. Its bins hold the integral of the model, where Combine takes the density at the bin
centre. Only for the compiled backends: jaxify bakes the data in. Not possible in pyhs3: parts 5-6 (no RooMultiPdf, and
Combine's RooMultiPdf has no HS3 export).

iminuit runs with its default strategy 1 (pyhs3's documentation suggests 0, which skips MIGRAD's numerical
second-derivative checks and is less robust).

    pixi run -e hs3 python benchmarks/bench_pyhs3.py          # everything
    pixi run -e hs3 python benchmarks/bench_pyhs3.py parts    # only Combine's workspaces (merged into the json)
    PYHS3_BACKENDS=jax MACHINE=ryzen pixi run -e hs3 bench-pyhs3       # JAX routes only, CPU (-> pyhs3_timings_cpu_ryzen.json)
    PYHS3_BACKENDS=jax MACHINE=ryzen pixi run -e hs3-cuda bench-pyhs3  # the same on the GPU (-> pyhs3_timings_gpu_ryzen.json)
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parents[1]
SPEC = HERE / "results" / "part2_hs3.json"
R_GRID = 1.0 + (np.arange(20) + 0.5) * (2.0 - 1.0) / 20
R_GRID3 = 0.5 + (np.arange(20) + 0.5) * (2.5 - 0.5) / 20  # the notebook's / Combine's part-3 grid
EXPORTS = HERE / "results" / "hs3"
R_GRID_ASIMOV = 0.5 + (np.arange(20) + 0.5) * (1.5 - 0.5) / 20  # the notebook's / Combine's expected scan
THEORY = ["BR_hgg", "QCDscale_ggH", "pdf_Higgs_ggH", "alphaS_ggH", "UnderlyingEvent", "PartonShower"]
VARS = ["", "_scaleUp01Sigma", "_scaleDown01Sigma", "_smearUp01Sigma", "_smearDown01Sigma"]
KEYS6 = [f"{p}_{c}" for p in ("ggH", "VBF") for c in ("Tag0", "Tag1")]
SIM_FITS = {  # the model-building fits to simulation (export_hs3_tutorial.py), each sample its own model
    "signal_fit_part1": ["tutorial/signal_fit_part1"],
    "signal_variations_part3": [f"tutorial/signal_variations_part3{v or '_nominal'}" for v in VARS],
    "signal_variations_part6": [f"tutorial/signal_variations_part6_{k}{v}" for k in KEYS6 for v in VARS],
    "signal_shapes_part6": [f"tutorial/signal_shapes_part6_{k}" for k in KEYS6],
}
BACKENDS = {
    "c (CVM)": {"backend": "c"},
    "c (fused)": {"backend": "c", "fuse": True},
    "numba": {"backend": "c", "mode": "NUMBA"},
    "jax": {"backend": "jax"},
}
if os.environ.get("PYHS3_BACKENDS"):  # e.g. "jax": only those compiled backends (jaxify + optimistix always runs)
    BACKENDS = {k: v for k, v in BACKENDS.items() if k in os.environ["PYHS3_BACKENDS"].split(",")}


N_TOYS = 1000


def timeit(fn, repeat=20):
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def migrad(nll, x0, fixed=None):
    from iminuit import Minuit

    m = Minuit(nll.value, x0, grad=nll.grad, name=nll.parameter_names)
    m.errordef = Minuit.LIKELIHOOD
    m.strategy = 1  # iminuit's default
    for name, (lo, hi) in zip(nll.parameter_names, nll.bounds, strict=True):
        m.limits[name] = (lo, hi)
    for name, value in (fixed or {}).items():
        m.values[name] = value
        m.fixed[name] = True
    m.migrad()
    return m


def part2_model(ws):
    """The part-2 model: the document's one analysis (ROOT 6.42 names it ModelConfig_data_obs, 6.40 model_data_obs)."""
    (analysis,) = [a.name for a in ws.analyses]
    return ws.model(analysis=analysis, parameter_set="default_values", progress=False)


def bench_backend(ws, label, **options):
    import pyhs3

    t0 = time.perf_counter()
    model = part2_model(ws)
    nll = model.compile_nll(**options)
    x0 = np.asarray(nll.initial, dtype=float)
    nll.value_and_grad(x0)
    compile_s = time.perf_counter() - t0
    # distinct points: CompiledNLL memoises the last evaluation
    points = iter(x0 * (1 + 1e-6 * np.arange(1, 1001))[:, None] ** 0 + 1e-6 * np.arange(1000)[:, None])
    call = timeit(lambda: nll.value_and_grad(next(points)), repeat=200)
    m = migrad(nll, x0)
    fit_s = timeit(lambda: migrad(nll, x0), repeat=10)
    best = np.array(m.values)
    scan = lambda: [migrad(nll, best, fixed={"r": float(v)}).fval for v in R_GRID]  # noqa: E731
    scan_values = scan()
    scan_s = timeit(scan, repeat=3)
    r = dict(zip(nll.parameter_names, best, strict=True))["r"]
    print(
        f"{label:14s} compile {compile_s:7.2f} s  value+grad {call * 1e6:8.1f} µs  migrad {fit_s * 1e3:8.1f} ms  "
        f"scan20 {scan_s * 1e3:8.1f} ms  r = {r:.4f}",
        flush=True,
    )
    del pyhs3
    return {
        "compile": compile_s,
        "value_and_grad": call,
        "fit": fit_s,
        "scan20": scan_s,
        "r": r,
        "scan_2dnll": [2 * (v - m.fval) for v in scan_values],
    }


def bench_jaxify(ws):
    """HS3 -> PyTensor -> JAX, then the notebook's way of fitting: jit + optimistix + vmap."""
    import jax
    import jax.numpy as jnp
    import optimistix as optx
    import pyhs3

    jax.config.update("jax_enable_x64", True)
    t0 = time.perf_counter()
    model = part2_model(ws)
    graph = pyhs3.jaxify(-model.log_prob)
    data = {k: jnp.asarray(v) for k, v in model.data.items()}
    names = list(model.free_params)
    x0 = jnp.array([float(model.free_params[n]) for n in names])
    lo = jnp.array([-0.2, 0.0, 0.0])  # alpha, bkg_norm, r domains (bounded via a Minuit-style sin transform)
    hi = jnp.array([0.0, 30000.0, 20.0])
    order = {n: i for i, n in enumerate(names)}
    lo = jnp.array([{"alpha": -0.2, "bkg_norm": 0.0, "r": 0.0}[n] for n in names])
    hi = jnp.array([{"alpha": 0.0, "bkg_norm": 30000.0, "r": 20.0}[n] for n in names])

    def nll(x):
        return graph(**data, **dict(zip(names, x, strict=True)))[0]

    def fit(fix_mask, fix_value):
        to_x = lambda u: lo + (hi - lo) * 0.5 * (jnp.sin(u) + 1)  # noqa: E731
        u0 = jnp.arcsin(2 * (x0 - lo) / (hi - lo) - 1)
        f = lambda u, _: nll(jnp.where(fix_mask, fix_value, to_x(u)))  # noqa: E731
        sol = optx.minimise(f, optx.BFGS(rtol=1e-6, atol=1e-6), u0, max_steps=2000, throw=False)
        return f(sol.value, None)

    no_fix = jnp.zeros(len(names), bool)
    best_fit = jax.jit(lambda: fit(no_fix, x0))
    best_fit()
    compile_s = time.perf_counter() - t0
    fit_s = timeit(lambda: jax.block_until_ready(best_fit()), repeat=20)
    mask = no_fix.at[order["r"]].set(True)
    scan = jax.jit(jax.vmap(lambda v: fit(mask, x0.at[order["r"]].set(v))))
    grid = jnp.asarray(R_GRID)
    values = scan(grid)
    scan_s = timeit(lambda: jax.block_until_ready(scan(grid)), repeat=5)
    best = float(best_fit())
    print(
        f"{'jaxify+optx':14s} compile {compile_s:7.2f} s  fit {fit_s * 1e3:8.1f} ms  vmapped scan20 {scan_s * 1e3:8.1f} ms",
        flush=True,
    )
    return {
        "compile": compile_s,
        "fit": fit_s,
        "scan20": scan_s,
        "scan_2dnll": (2 * (np.asarray(values) - best)).tolist(),
    }


def measure(fn, budget=1.0, max_calls=10):
    """Run `fn` once (warm-up, result returned), then time it: once for a task slower than `budget` seconds, otherwise
    the median of up to `max_calls` calls within the budget (as bench_jax.py)."""
    result = fn()
    times = []
    while len(times) < max_calls and sum(times) < budget:
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), result


def load(part):
    import pyhs3

    spec = json.loads((EXPORTS / f"{part}.json").read_text())
    ws = pyhs3.Workspace(**spec)
    return spec, ws.model(analysis="model_s_data_obs", parameter_set="default_values", progress=False)


def constraints(spec):
    """The nuisance parameters with a Gaussian constraint (Combine names the term `<nuisance>_Pdf`)."""
    return [d["x"] for d in spec["distributions"] if d["type"] == "gaussian_dist" and d["name"].endswith("_Pdf")]


def saturated(spec, nll_value):
    """Goodness of fit q = 2 (NLL_fit - NLL_saturated) on bin-centre data (Combine's saturated test). pyhs3's NLL
    carries 1/2 ln 2pi per Gaussian constraint, which the saturated model's (and Combine's) NLL does not."""
    (d,) = spec["data"]
    n = np.asarray(d["weights"])
    ax = d["axes"][0]
    width = (ax["max"] - ax["min"]) / len(n)
    sat = n.sum() - np.sum(np.where(n > 0, n * np.log(np.where(n > 0, n, 1.0) / width), 0.0))
    return 2.0 * (nll_value - 0.5 * math.log(2 * math.pi) * len(constraints(spec)) - sat)


def binned_model(part):
    """Combine's export `part` (320 bins, written as weighted bin centres) as a Poisson count per bin: the extended
    mixture becomes the yield times its normalised density, integrated over each bin."""
    import pyhs3

    spec = json.loads((EXPORTS / f"{part}.json").read_text())
    (mixture,) = [d for d in spec["distributions"] if d["name"] == "pdf_binTag0_nuis"]
    (data,) = spec["data"]
    (axis,) = data["axes"]
    axis["nbins"] = len(data["weights"])
    spec["data"] = [{"name": data["name"], "type": "binned", "axes": [axis], "contents": data["weights"]}]
    spec["functions"].append({"name": "total_yield", "type": "sum", "summands": mixture["coefficients"]})
    counts = {"name": "counts", "type": "bincounts_extended_dist", "rate": "total_yield", "dist": mixture["name"]}
    spec["distributions"].append(counts | {"axes": [axis]})
    (likelihood,) = [x for x in spec["likelihoods"] if x["name"] == "model_s_data_obs"]
    likelihood["distributions"] = ["counts"]
    spec["likelihoods"], spec["analyses"] = (
        [x for x in spec[key] if x["name"] == "model_s_data_obs"] for key in ("likelihoods", "analyses")
    )
    ws = pyhs3.Workspace(**spec)
    return spec, ws.model(analysis="model_s_data_obs", parameter_set="default_values", progress=False)


def generate(spec, model, r, n_toys=N_TOYS):
    """Combine's default toys (`-t N`): per toy every constrained nuisance is drawn from its constraint, then every bin
    is Poisson-fluctuated around the expectation."""
    rng = np.random.default_rng(123456)
    names = constraints(spec)
    toys = []
    for theta in rng.standard_normal((n_toys, len(names))):
        point = {**model.free_params, "r": r, **dict(zip(names, theta, strict=True))}
        toys.append(rng.poisson(model.expected_data(**point)["counts"]).astype(float))
    return toys


def on_data(nll, counts):
    """`nll` (compiled with data_inputs) on one toy, as `migrad` takes it."""
    data = {"counts": counts}
    return SimpleNamespace(
        value=lambda x: nll.value(x, data=data),
        grad=lambda x: nll.grad(x, data=data),
        parameter_names=nll.parameter_names,
        bounds=nll.bounds,
    )


def toys_backend(options):
    """Goodness of fit with toys, toy generation and part 4's bias study, one toy after the other, timed once."""
    from scipy.special import gammaln

    out = {}

    def compiled(part):
        t0 = time.perf_counter()
        spec, model = binned_model(part)
        nll = model.compile_nll(data_inputs=True, **options)
        x0 = np.asarray(nll.initial, dtype=float)
        nll.value_and_grad(x0)
        model.expected_data(**model.free_params)  # its first call compiles
        out.setdefault("compile", {})[part] = time.perf_counter() - t0
        return spec, model, nll, x0

    # part 2: saturated goodness of fit, 1000 toys at Combine's default r = 0: generate + fit
    spec, model, nll, x0 = compiled("part2_binned")
    constant = 0.5 * math.log(2 * math.pi) * len(constraints(spec))  # as in `saturated`

    def statistic(n):
        sat = np.sum(n - np.where(n > 0, n * np.log(np.where(n > 0, n, 1.0)), 0.0) + gammaln(n + 1))
        return 2.0 * (migrad(on_data(nll, n), x0).fval - constant - sat)

    observed = statistic(np.asarray(model.observed_data["counts"]))
    t0 = time.perf_counter()
    q = np.array([statistic(n) for n in generate(spec, model, r=0.0)])
    out["gof_part2_toys_1000"] = {
        "steady": time.perf_counter() - t0,
        "q_data": observed,
        "q_mean": float(np.nanmean(q)),
        "failed": int(np.sum(~np.isfinite(q))),
        "p_value": float(np.mean(q >= observed)),
    }

    # part 4: 1000 toys of the exponential model at r = 1, fitted with the polynomial: best fit + MINOS interval of r
    spec, model, _, _ = compiled("part4_exp")
    t0 = time.perf_counter()
    toys = generate(spec, model, r=1.0)
    out["toys_generate_1000"] = {"steady": time.perf_counter() - t0}
    _, _, nll, x0 = compiled("part4_poly")
    pulls, failed = [], 0
    t0 = time.perf_counter()
    for n in toys:
        m = migrad(on_data(nll, n), x0)
        try:
            m.minos("r")
            valid = m.merrors["r"].is_valid
        except RuntimeError:  # iminuit refuses MINOS when MIGRAD found no valid minimum
            valid = False
        if not valid:
            failed += 1
            continue
        r, error = m.values["r"], m.merrors["r"]
        pulls.append((1.0 - r) / (error.upper if r < 1.0 else -error.lower))
    out["bias_fit_poly_1000_singles"] = {
        "steady": time.perf_counter() - t0,
        "pull_mean": float(np.mean(pulls)),
        "pull_std": float(np.std(pulls)),
        "failed": failed,
    }
    return out


def parts_backend(label, options):
    """The tasks on Combine's exported workspaces with one compiled backend + iminuit."""
    out = {}

    def compiled(part):
        t0 = time.perf_counter()
        spec, model = load(part)
        nll = model.compile_nll(**options)
        x0 = np.asarray(nll.initial, dtype=float)
        nll.value_and_grad(x0)
        out.setdefault("compile", {})[part] = time.perf_counter() - t0
        return spec, nll, x0

    # part 2, unbinned: 68% interval of r (MIGRAD + MINOS from the best fit; Combine's --algo singles)
    spec, nll, x0 = compiled("part2")
    best = np.array(migrad(nll, x0).values)

    def singles():
        m = migrad(nll, best)
        m.minos("r")
        return m.values["r"] + m.merrors["r"].lower, m.values["r"] + m.merrors["r"].upper

    t, interval = measure(singles)
    out["singles_part1"] = {"steady": t, "interval": interval}

    # part 2, 320 bins (the goodness-of-fit card, with lumi_13TeV): best fit, and goodness of fit on the data
    spec, nll, x0 = compiled("part2_binned")
    t, m = measure(lambda: migrad(nll, x0))
    out["bestfit_part1_binned"] = {"steady": t, "r": m.values["r"]}
    t, q = measure(lambda: saturated(spec, migrad(nll, x0).fval))
    out["gof_part2_data"] = {"steady": t, "q": q}

    # part 3: best fit, scans (all nuisances floating / frozen at the best fit), impacts
    spec, nll, x0 = compiled("part3")
    t, m = measure(lambda: migrad(nll, x0))
    out["bestfit_part3"] = {"steady": t, "r": m.values["r"]}
    best, fbest = np.array(m.values), m.fval
    values = dict(zip(nll.parameter_names, best, strict=True))
    frozen = {n: values[n] for n in constraints(spec)}
    theory = {n: values[n] for n in THEORY}
    for task, fixed in {"scan_part3": {}, "scan_part3_statonly": frozen, "scan_part3_freezetheory": theory}.items():
        t, fvals = measure(lambda fixed=fixed: [migrad(nll, best, {**fixed, "r": float(v)}).fval for v in R_GRID3])
        out[task] = {"steady": t, "scan_2dnll": [2 * (f - fbest) for f in fvals]}
    names = [n for n in nll.parameter_names if n != "r"]

    def impacts():
        # one fit from the start values, then MINOS on it: MIGRAD restarted at its own minimum stops at once with a
        # meaningless covariance, from which MINOS fails
        result = {}
        m = migrad(nll, x0)
        m.minos(*names)
        invalid = [n for n in names if not m.merrors[n].is_valid]
        if invalid:
            print(f"{label}: invalid MINOS intervals: {invalid}", flush=True)
        for n in names:
            lo, hi = m.values[n] + m.merrors[n].lower, m.values[n] + m.merrors[n].upper
            result[n] = [migrad(nll, best, {n: lo}).values["r"], migrad(nll, best, {n: hi}).values["r"]]
        return result

    t, r_at = measure(impacts)
    out["impacts_part3"] = {"steady": t, "parameters": len(names), "r_at_crossings": r_at}

    # part 4: each background function fitted to the data
    for fn in ("exp", "poly", "pow"):
        _, nll4, x4 = compiled(f"part4_{fn}")
        t, m4 = measure(lambda nll4=nll4, x4=x4: migrad(nll4, x4))
        out[f"bestfit_part4_{fn}"] = {"steady": t, "r": m4.values["r"]}

    # part 2: the expected (Asimov) scan
    _, nlla, xa = compiled("tutorial/part2_asimov")
    ma = migrad(nlla, xa)
    besta, fa = np.array(ma.values), ma.fval
    t, fvals = measure(lambda: [migrad(nlla, besta, {"r": float(v)}).fval for v in R_GRID_ASIMOV])
    out["scan_part1_asimov"] = {"steady": t, "scan_2dnll": [2 * (f - fa) for f in fvals]}

    # model building: the fits to simulation, one compiled model per sample (part 1 with HESSE, as fitTo's errors)
    for task, files in SIM_FITS.items():
        total, means = 0.0, []
        for f in files:
            _, nlls, xs = compiled(f)
            t, ms = measure(lambda nlls=nlls, xs=xs, task=task: _sim_fit(nlls, xs, task == "signal_fit_part1"))
            total += t
            means.append(ms.values["mean"])
        out[task] = {"steady": total, "fits": len(files), "mean": means}
    print(
        f"{label:10s} compile {' / '.join(f'{out["compile"][k]:.1f}' for k in ('part2', 'part2_binned', 'part3'))} s | singles "
        f"{out['singles_part1']['steady'] * 1e3:.1f} ms | binned fit {out['bestfit_part1_binned']['steady'] * 1e3:.1f} ms"
        f" | gof {out['gof_part2_data']['steady'] * 1e3:.1f} ms (q = {q:.3f}) | p3 fit "
        f"{out['bestfit_part3']['steady'] * 1e3:.1f} ms (r = {values['r']:.4f}) | scans "
        f"{out['scan_part3']['steady'] * 1e3:.0f} / {out['scan_part3_statonly']['steady'] * 1e3:.0f} ms | impacts "
        f"{out['impacts_part3']['steady']:.2f} s | freeze-theory scan {out['scan_part3_freezetheory']['steady'] * 1e3:.0f} ms"
        f" | part 4 exp / poly / pow "
        + " / ".join(f"{out[f'bestfit_part4_{fn}']['steady'] * 1e3:.1f}" for fn in ("exp", "poly", "pow"))
        + " ms"
        f" | Asimov scan {out['scan_part1_asimov']['steady'] * 1e3:.0f} ms | fits to simulation "
        + " / ".join(f"{out[k]['steady'] * 1e3:.0f}" for k in SIM_FITS)
        + " ms",
        flush=True,
    )
    return out


def _sim_fit(nll, x0, hesse):
    m = migrad(nll, x0)
    if hesse:
        m.hesse()
    return m


def parts_jaxify():
    """The fits and scans on Combine's exported workspaces with pyhs3.jaxify: jit + optimistix BFGS + vmap."""
    import jax
    import jax.numpy as jnp
    import optimistix as optx
    import pyhs3

    jax.config.update("jax_enable_x64", True)
    out = {"compile": {}}

    def setup(part):
        spec, model = load(part)
        graph = pyhs3.jaxify(-model.log_prob)
        data = {k: jnp.asarray(v) for k, v in model.data.items()}
        names = list(model.free_params)
        (analysis,) = [a for a in spec["analyses"] if a["name"] == "model_s_data_obs"]
        domains = {d["name"]: d for d in spec["domains"]}
        bounds = {x["name"]: (x["min"], x["max"]) for d in analysis["domains"] for x in domains[d]["axes"]}
        lo = jnp.array([bounds[n][0] for n in names])
        hi = jnp.array([bounds[n][1] for n in names])
        x0 = jnp.array([float(model.free_params[n]) for n in names])

        def fit(mask, value, start):
            to_x = lambda u: lo + (hi - lo) * 0.5 * (jnp.sin(u) + 1)  # noqa: E731
            f = lambda u, _: graph(**data, **dict(zip(names, jnp.where(mask, value, to_x(u)), strict=True)))[0]  # noqa: E731
            u0 = jnp.arcsin(jnp.clip(2 * (start - lo) / (hi - lo) - 1, -1, 1))
            sol = optx.minimise(f, optx.BFGS(rtol=1e-6, atol=1e-6), u0, max_steps=2000, throw=False)
            return f(sol.value, None), jnp.where(mask, value, to_x(sol.value))

        return spec, names, x0, fit

    def timed_compile(part, fn, *args):
        t0 = time.perf_counter()
        result = jax.block_until_ready(fn(*args))
        out["compile"][part] = out["compile"].get(part, 0.0) + time.perf_counter() - t0
        return result

    spec, names, x0, fit = setup("part2_binned")
    no_fix = jnp.zeros(len(names), bool)
    best_fit = jax.jit(lambda: fit(no_fix, x0, x0))
    nll_best, x_best = timed_compile("part2_binned", best_fit)
    t, _ = measure(lambda: jax.block_until_ready(best_fit()))
    out["bestfit_part1_binned"] = {"steady": t, "r": float(x_best[names.index("r")])}
    t, q = measure(lambda: saturated(spec, float(jax.block_until_ready(best_fit())[0])))
    out["gof_part2_data"] = {"steady": t, "q": q}

    spec, names, x0, fit = setup("part3")
    no_fix = jnp.zeros(len(names), bool)
    best_fit = jax.jit(lambda: fit(no_fix, x0, x0))
    nll_best, x_best = timed_compile("part3", best_fit)
    t, _ = measure(lambda: jax.block_until_ready(best_fit()))
    ir = names.index("r")
    out["bestfit_part3"] = {"steady": t, "r": float(x_best[ir])}
    grid = jnp.asarray(R_GRID3)
    frozen = no_fix.at[jnp.array([names.index(n) for n in constraints(spec)])].set(True)
    theory = no_fix.at[jnp.array([names.index(n) for n in THEORY])].set(True)
    for task, mask in {"scan_part3": no_fix, "scan_part3_statonly": frozen, "scan_part3_freezetheory": theory}.items():
        mask = mask.at[ir].set(True)
        scan = jax.jit(jax.vmap(lambda v, mask=mask: fit(mask, x_best.at[ir].set(v), x_best)[0]))
        timed_compile("part3", scan, grid)
        t, values = measure(lambda scan=scan: jax.block_until_ready(scan(grid)))
        out[task] = {"steady": t, "scan_2dnll": (2 * (np.asarray(values) - float(nll_best))).tolist()}

    def fitted(part):
        """setup + the compiled best fit; returns its timing and result"""
        _, names_, x0_, fit_ = setup(part)
        nofix = jnp.zeros(len(names_), bool)
        bf = jax.jit(lambda: fit_(nofix, x0_, x0_))
        res = timed_compile(part, bf)
        t_, _ = measure(lambda: jax.block_until_ready(bf()))
        return t_, res, names_, fit_

    for fn in ("exp", "poly", "pow"):
        t, (_, xb), n4, _ = fitted(f"part4_{fn}")
        out[f"bestfit_part4_{fn}"] = {"steady": t, "r": float(xb[n4.index("r")])}
    _, (nlla, xa), na, fita = fitted("tutorial/part2_asimov")
    ira, ga = na.index("r"), jnp.asarray(R_GRID_ASIMOV)
    maska = jnp.zeros(len(na), bool).at[ira].set(True)
    scana = jax.jit(jax.vmap(lambda v: fita(maska, xa.at[ira].set(v), xa)[0]))
    timed_compile("tutorial/part2_asimov", scana, ga)
    t, values = measure(lambda: jax.block_until_ready(scana(ga)))
    out["scan_part1_asimov"] = {"steady": t, "scan_2dnll": (2 * (np.asarray(values) - float(nlla))).tolist()}
    for task, files in SIM_FITS.items():
        total, means = 0.0, []
        for f in files:
            t, (_, xs), ns, _ = fitted(f)
            total += t
            means.append(float(xs[ns.index("mean")]))
        out[task] = {"steady": total, "fits": len(files), "mean": means}
    print(
        f"{'jaxify+optx':10s} compile {out['compile']['part2_binned']:.1f} / {out['compile']['part3']:.1f} s | binned fit "
        f"{out['bestfit_part1_binned']['steady'] * 1e3:.1f} ms | gof {out['gof_part2_data']['steady'] * 1e3:.1f} ms "
        f"(q = {out['gof_part2_data']['q']:.3f}) | p3 fit {out['bestfit_part3']['steady'] * 1e3:.1f} ms "
        f"(r = {out['bestfit_part3']['r']:.4f}) | vmapped scans {out['scan_part3']['steady'] * 1e3:.0f} / "
        f"{out['scan_part3_statonly']['steady'] * 1e3:.0f} / {out['scan_part3_freezetheory']['steady'] * 1e3:.0f} ms"
        f" | part 4 exp / poly / pow "
        + " / ".join(f"{out[f'bestfit_part4_{fn}']['steady'] * 1e3:.1f}" for fn in ("exp", "poly", "pow"))
        + " ms"
        f" | Asimov scan {out['scan_part1_asimov']['steady'] * 1e3:.0f} ms | fits to simulation "
        + " / ".join(f"{out[k]['steady'] * 1e3:.0f}" for k in SIM_FITS)
        + " ms",
        flush=True,
    )
    return out


def bench_parts():
    out = {}
    for label, options in BACKENDS.items():
        try:
            out[label] = parts_backend(label, options)
        except Exception as e:
            print(f"{label}: failed: {type(e).__name__}: {e}"[:300], flush=True)
            out[label] = {"error": f"{type(e).__name__}: {e}"[:300]}
            continue
        try:
            toys = toys_backend(options)
        except Exception as e:  # keep the other tasks
            print(f"{label}: toys failed: {type(e).__name__}: {e}"[:300], flush=True)
            out[label]["toys_error"] = f"{type(e).__name__}: {e}"[:300]
            continue
        out[label]["compile"] |= {f"{k} (binned, data as input)": v for k, v in toys.pop("compile").items()}
        out[label] |= toys
        print(f"{label:10s} " + " | ".join(f"{k} {v['steady']:.3g} s" for k, v in toys.items()), flush=True)
    out["jaxify+optimistix"] = parts_jaxify()
    return out


def main() -> None:
    import jax
    import pyhs3

    machine = os.environ.get("MACHINE")
    name = f"pyhs3_timings_{jax.default_backend()}_{machine}.json" if machine else "pyhs3_timings.json"
    path = HERE / "results" / name
    if sys.argv[1:] == ["parts"]:  # only Combine's workspaces; keep the part-2 results
        out = json.loads(path.read_text())
        out["combine_exports"] = bench_parts()
        path.write_text(json.dumps(out, indent=2))
        return

    spec = json.loads(SPEC.read_text())
    ws = pyhs3.Workspace(**spec)
    out = {"pyhs3": pyhs3.__version__, "_devices": [str(d) for d in jax.devices()], "iminuit_strategy": 1}
    for label, options in BACKENDS.items():
        try:
            out[label] = bench_backend(ws, label, **options)
        except Exception as e:
            print(f"{label}: failed: {type(e).__name__}: {e}"[:300], flush=True)
            out[label] = {"error": f"{type(e).__name__}: {e}"[:300]}
    out["jaxify+optimistix"] = bench_jaxify(ws)
    out["combine_exports"] = bench_parts()
    path.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
