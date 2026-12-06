"""Time the JAX implementation of the exercise, task by task (same tasks as bench_combine.py).

The notebook source is executed once (plots disabled) so the benchmark uses exactly the notebook's
models; each task is then timed as compile (first call) + steady state (median of repeated calls).

    pixi run bench-jax                              # CPU, DISCRETE_METHOD=exact (the notebook default)
    DISCRETE_METHOD=combine pixi run bench-jax      # discrete tasks with Combine's loop (also: roofit)
    pixi run -e cuda bench-jax    # NVIDIA GPU
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
os.chdir(HERE)
plt.show = lambda *a, **k: plt.close("all")


def run_notebook() -> dict:
    g: dict = {"__name__": "notebook"}
    exec(compile((HERE / "parametric_exercise.py").read_text(), "parametric_exercise.py", "exec"), g)
    return g


# tasks whose result depends on DISCRETE_METHOD (stored as "<task>@<method>")
DISCRETE_TASKS = {"envelope_bestfit_part5", "scan_part5_envelope", "bias_part5_envelope_1000", "envelope_bestfit_part6",
                  "scan_part6_r_ggH", "scan_part6_r_VBF", "scan2d_part6", "hessian_part6", "impacts_part6"}


def bench(fn, *args, repeat=5):
    """Compile time (a fresh lower + compile, the notebook has already warmed the jit caches)
    and the median steady-state wall time of the compiled call."""
    import jax

    jax.clear_caches()  # the notebook run has already compiled everything
    t0 = time.perf_counter()
    fn.lower(*args).compile()
    compile_s = time.perf_counter() - t0
    jax.block_until_ready(fn(*args))
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append(time.perf_counter() - t0)
    return {"compile": compile_s, "steady": statistics.median(times), "repeat": repeat}


def main() -> None:
    t0 = time.perf_counter()
    g = run_notebook()
    notebook_seconds = time.perf_counter() - t0
    import jax
    import jax.numpy as jnp

    tasks = {
        "bestfit_part1": (g["lik_p2"].fit, g["data_unbinned"]),
        "bestfit_part1_binned": (g["lik_p2"].fit, g["data_binned"]),
        "singles_part1": (g["singles_p2"], g["data_unbinned"], g["best_p2"]),
        "scan_part1": (g["scan_p2"], g["data_unbinned"], g["r_grid"], g["best_p2"]),
        "gof_part2_data": (g["gof"], g["data_binned"]),
        "gof_part2_toys_1000": (g["gof_toy_study"], jax.random.key(7)),
        "bestfit_part3": (g["lik_p3"].fit, g["data_unbinned"]),
        "scan_part3": (g["scan_p3"], g["data_unbinned"], g["r_grid3"], g["conds"]["total"], g["best_p3"]),
        "scan_part3_statonly": (g["scan_p3"], g["data_unbinned"], g["r_grid3"], g["conds"]["stat-only"], g["best_p3"]),
        "impacts_part3": (g["impacts"], g["data_unbinned"], g["best_p3"]),
        "toys_generate_1000": (
            jax.jit(lambda k: g["generate_toys"](k, g["models_p4"]["exp"], g["liks_p4"]["exp"].params, 1000)),
            jax.random.key(0),
        ),
        "bias_fit_poly_1000_singles": (g["bias_fit"](g["liks_p4"]["poly"]), g["toys"]),
        "envelope_bestfit_part5": (g["fit_discrete_p5"], g["data_binned"]),
        "scan_part5_envelope": (g["envelope_scan5"], g["data_binned"], g["r_grid5"], g["best5"]),
        "bias_part5_envelope_1000": (g["toy_envelope"], g["toys5"]),
        "envelope_bestfit_part6": (g["fit_discrete_p6"], g["data6"]),
        "scan_part6_r_ggH": (g["scan6"], g["data6"], {"r_ggH": g["grid"](0.0, 2.0, 20)}, g["best6"]),
        "scan_part6_r_VBF": (g["scan6"], g["data6"], {"r_VBF": g["grid"](0.0, 3.0, 20)}, g["best6"]),
        "scan2d_part6": (g["scan2d"], g["data6"], g["best6"]),
        "hessian_part6": (
            jax.jit(lambda d, b: g["lik_p6"].hessian(d | {"index": g["best6"].index}, b)[1]),
            g["data6"],
            g["best_p6"],
        ),
        "impacts_part6": (g["impacts6"], g["data6"], g["best6"], g["sigmas6"]),
    }
    only = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else None
    out = {
        "_machine": {"platform": platform.platform(), "devices": [str(d) for d in jax.devices()], "jax": jax.__version__},
        "_notebook_seconds": notebook_seconds,
    }
    for name, (fn, *args) in tasks.items():
        if only and name not in only:
            continue
        repeat = 3 if any(s in name for s in ("1000", "2d", "impacts")) else 10
        key = f"{name}@{g['DISCRETE_METHOD']}" if name in DISCRETE_TASKS else name
        out[key] = bench(fn, *args, repeat=repeat)
        name = key
        print(f"{name:30s} compile {out[name]['compile']:8.2f} s   steady {out[name]['steady'] * 1e3:10.2f} ms", flush=True)
    backend = jax.default_backend()
    path = HERE / "results" / f"jax_timings_{backend}.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(previous | out, indent=2))
    print(f"wrote {path}")
    del jnp


if __name__ == "__main__":
    main()
