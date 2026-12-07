"""Time pyhs3 on the HS3 export of the part-2 likelihood (see export_hs3.py), for each backend.

For every PyTensor backend we time the compilation of the NLL (+ gradient), one value-and-gradient
call, a MIGRAD fit (iminuit, with the analytic gradient) and a 20-point profile scan done the
usual way (one conditional fit per point). The JAX transpilation (`pyhs3.jaxify`) is also used the
way this notebook uses JAX: jitted, minimised with optimistix BFGS and vmapped over the scan.

    pixi run -e hs3 python benchmarks/bench_pyhs3.py
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
SPEC = HERE / "results" / "part2_hs3.json"
R_GRID = 1.0 + (np.arange(20) + 0.5) * (2.0 - 1.0) / 20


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
    for name, (lo, hi) in zip(nll.parameter_names, nll.bounds, strict=True):
        m.limits[name] = (lo, hi)
    for name, value in (fixed or {}).items():
        m.values[name] = value
        m.fixed[name] = True
    m.migrad()
    return m


def bench_backend(ws, label, **options):
    import pyhs3

    t0 = time.perf_counter()
    model = ws.model(ws.analyses["model_data_obs"], parameter_set="default_values", progress=False)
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
    model = ws.model(ws.analyses["model_data_obs"], parameter_set="default_values", progress=False)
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


def main() -> None:
    import pyhs3

    spec = json.loads(SPEC.read_text())
    # ROOT 6.40 writes generic functions as type "generic"; pyhs3 only accepts "generic_function"
    for f in spec.get("functions", []):
        if f["type"] == "generic":
            f["type"] = "generic_function"
    ws = pyhs3.Workspace(**spec)
    out = {"pyhs3": pyhs3.__version__}
    for label, options in {
        "c (CVM)": {"backend": "c"},
        "c (fused)": {"backend": "c", "fuse": True},
        "numba": {"backend": "c", "mode": "NUMBA"},
        "jax": {"backend": "jax"},
    }.items():
        try:
            out[label] = bench_backend(ws, label, **options)
        except Exception as e:
            print(f"{label}: failed: {type(e).__name__}: {e}"[:300], flush=True)
            out[label] = {"error": f"{type(e).__name__}: {e}"[:300]}
    out["jaxify+optimistix"] = bench_jaxify(ws)
    (HERE / "results" / "pyhs3_timings.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
