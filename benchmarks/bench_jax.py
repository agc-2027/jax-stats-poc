"""Time the JAX implementation of the exercise, task by task (same tasks as bench_combine.py).

The notebook source is executed once (plots disabled) so the benchmark uses exactly the notebook's models; each
task is then timed as compile time (a fresh lower + compile) and steady-state time of the compiled executable (one
call for a task over a second, otherwise the median of up to 10 calls). For the framework notebook the three
discrete-profiling methods and the 2D-scan breakdown (why_2d_scan.py) run in the same process.

    pixi run bench-jax                                          # framework notebook, CPU (~6 min)
    NOTEBOOK=parametric_exercise_original pixi run bench-jax    # the pre-framework notebook (-> *_original.json)
    pixi run -e cuda bench-jax                                  # NVIDIA GPU
    JAX_ENABLE_X64=0 pixi run -e cuda bench-jax                 # NVIDIA GPU, float32 (-> *_fp32.json)
    MACHINE=ryzen pixi run bench-jax                            # tag the results file (-> *_ryzen.json)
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
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
os.chdir(HERE)
plt.show = lambda *a, **k: plt.close("all")

NOTEBOOK = os.environ.get("NOTEBOOK", "parametric_exercise")
SUFFIX = NOTEBOOK.removeprefix("parametric_exercise")  # "" or "_original"
METHODS = ("exact", "roofit", "combine")


def run_notebook() -> dict:
    g: dict = {"__name__": "notebook"}
    exec(compile((HERE / f"{NOTEBOOK}.py").read_text(), f"{NOTEBOOK}.py", "exec"), g)
    return g


def bench(fn, *args, budget=1.0, max_calls=10):
    """Compile time (a fresh lower + compile) and steady-state time of the compiled executable: a task slower than
    `budget` seconds is timed once, a faster one by the median of up to `max_calls` calls within the budget."""
    import jax

    jax.clear_caches()  # the notebook run has already compiled everything
    t0 = time.perf_counter()
    compiled = fn.lower(*args).compile()
    compile_s = time.perf_counter() - t0
    times = []
    while len(times) < max_calls and (not times or sum(times) < budget):
        t0 = time.perf_counter()
        jax.block_until_ready(compiled(*args))
        times.append(time.perf_counter() - t0)
    steady = times[0] if len(times) == 1 else statistics.median(times[1:])  # the first call warms up
    return {"compile": compile_s, "steady": steady, "calls": len(times)}


def tasks_original(g):
    """The tasks of parametric_exercise_original.py (its DISCRETE_METHOD for the discrete-profiled ones)."""
    import jax

    m = g["DISCRETE_METHOD"]
    return {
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
        f"envelope_bestfit_part5@{m}": (g["fit_discrete_p5"], g["data_binned"]),
        f"scan_part5_envelope@{m}": (g["envelope_scan5"], g["data_binned"], g["r_grid5"], g["best5"]),
        f"bias_part5_envelope_1000@{m}": (g["toy_envelope"], g["toys5"]),
        f"envelope_bestfit_part6@{m}": (g["fit_discrete_p6"], g["data6"]),
        f"scan_part6_r_ggH@{m}": (g["scan6"], g["data6"], {"r_ggH": g["grid"](0.0, 2.0, 20)}, g["best6"]),
        f"scan_part6_r_VBF@{m}": (g["scan6"], g["data6"], {"r_VBF": g["grid"](0.0, 3.0, 20)}, g["best6"]),
        f"scan2d_part6@{m}": (g["scan2d"], g["data6"], g["best6"]),
        f"hessian_part6@{m}": (
            jax.jit(lambda d, b: g["lik_p6"].hessian(d | {"index": g["best6"].index}, b)[1]),
            g["data6"],
            g["best_p6"],
        ),
        f"impacts_part6@{m}": (g["impacts6"], g["data6"], g["best6"], g["sigmas6"]),
    }


def tasks_framework(g):
    """The tasks of parametric_exercise.py; the discrete-profiled ones for every method (each method's likelihood is
    built from the notebook's models, starting its scans from its own best fit)."""
    import jax

    model4 = g["models_p4"]["exp"]
    lik6, best6 = g["lik_p6"], g["best6"]
    inactive6 = lik6.inactive(best6)  # needs the concrete fit: outside the jitted function
    tasks = {
        "bestfit_part1": (g["lik_p2"].fit, g["data_p2"]),
        "bestfit_part1_binned": (g["lik_p2"].fit, g["data_p2_binned"]),
        "singles_part1": (g["singles_p2"], g["data_p2"], g["best_p2"]),
        "scan_part1": (g["scan_p2"], g["data_p2"], g["r_grid"], g["best_p2"]),
        "gof_part2_data": (g["gof"], g["data_p2_binned"]),
        "gof_part2_toys_1000": (g["gof_toy_study"], jax.random.key(7)),
        "bestfit_part3": (g["lik_p3"].fit, g["data_p2"]),
        "scan_part3": (g["scan_p3"], g["data_p2"], g["r_grid3"], g["conds"]["total"], g["best_p3"]),
        "scan_part3_statonly": (g["scan_p3"], g["data_p2"], g["r_grid3"], g["conds"]["stat-only"], g["best_p3"]),
        "impacts_part3": (g["impacts"], g["data_p2"], g["best_p3"]),
        "toys_generate_1000": (jax.jit(lambda k: model4.toys(k, model4.params, 1000)), jax.random.key(0)),
        "bias_fit_poly_1000_singles": (g["bias_fit"](g["liks_p4"]["poly"]), g["toys"]),
        "hessian_part6@exact": (jax.jit(lambda d, b: lik6.hessian(d, b, exclude=inactive6)[1]), g["data6"], best6),
        "impacts_part6@exact": (g["impacts6"], g["data6"], best6, g["sigmas6"]),
    }
    for m in METHODS:
        lik5, lik6m = g["model_p5"].likelihood(method=m), g["model_p6"].likelihood(method=m)
        start5, start6 = lik5.fit(g["data_p5"]), lik6m.fit(g["data6"])
        scan5 = jax.jit(lambda d, rs, s, lik=lik5: lik.scan(d, {"r": rs}, init=s))
        scan6 = jax.jit(lambda d, pts, s, lik=lik6m: lik.scan(d, pts, init=s))
        scan2d = jax.jit(lambda d, s, lik=lik6m: lik.scan(d, g["points2d"], init=s, batch_size=128))
        tasks |= {
            f"envelope_bestfit_part5@{m}": (lik5.fit, g["data_p5"]),
            f"scan_part5_envelope@{m}": (scan5, g["data_p5"], g["r_grid5"], start5),
            f"bias_part5_envelope_1000@{m}": (jax.jit(jax.vmap(lambda t, lik=lik5: lik.fit(t))), g["toys5"]),
            f"envelope_bestfit_part6@{m}": (lik6m.fit, g["data6"]),
            f"scan_part6_r_ggH@{m}": (scan6, g["data6"], {"r_ggH": g["grid"](0.0, 2.0, 20)}, start6),
            f"scan_part6_r_VBF@{m}": (scan6, g["data6"], {"r_VBF": g["grid"](0.0, 3.0, 20)}, start6),
            f"scan2d_part6@{m}": (scan2d, g["data6"], start6),
        }
    return tasks


def main() -> None:
    t0 = time.perf_counter()
    g = run_notebook()
    notebook_seconds = time.perf_counter() - t0
    import jax

    tasks = (tasks_original if SUFFIX else tasks_framework)(g)
    only = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else None
    out = {
        "_machine": {
            "platform": platform.platform(),
            "devices": [str(d) for d in jax.devices()],
            "jax": jax.__version__,
        },
        "_notebook_seconds": notebook_seconds,
    }
    for name, (fn, *args) in tasks.items():
        if only and name.split("@")[0] not in only:
            continue
        out[name] = bench(fn, *args)
        print(
            f"{name:34s} compile {out[name]['compile']:7.2f} s   steady {out[name]['steady'] * 1e3:10.2f} ms "
            f"({out[name]['calls']} calls)",
            flush=True,
        )
    precision = "" if jax.config.read("jax_enable_x64") else "_fp32"
    machine = f"_{os.environ['MACHINE']}" if os.environ.get("MACHINE") else ""
    path = HERE / "results" / f"jax_timings_{jax.default_backend()}{precision}{SUFFIX}{machine}.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(previous | out, indent=2))
    print(f"wrote {path}")
    if not SUFFIX and not only:
        import why_2d_scan

        why_2d_scan.breakdown(g, out["scan2d_part6@exact"]["steady"])


if __name__ == "__main__":
    main()
