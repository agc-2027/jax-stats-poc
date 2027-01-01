"""Time combine-jax's compiled fits on the exercise's Combine workspaces (parts 2 to 5: best fits and scans).

combine-jax imports a compiled Combine workspace (ROOT, via its CLI) into a neutral
JSON/NPZ model and fits it ROOT-free. The fits are driven here through its Python API
with exactly the options of `combine_jax.tensor.workflow.run_model` (the `combine-jax
fit/scan` code path): one jitted fit function, one call per scan point, conditional
points warm-started from the global fit. `bench_combine_jax_cli.py` times the whole
command line, on every step it supports.

Imports are kept in combine/cjax/<combine-jax commit>/, so a new version imports again.

    pixi run -e combine bench-combine-jax
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
WORK = HERE / "combine"
SHIM = HERE / "benchmarks" / "cjax_shim"

MODELS = {
    # name: (workspace, extra import args, scan range)
    "part1": ("datacard_part1_with_norm.root", [], (1.0, 2.0)),
    "part1_binned": ("datacard_part1_binned.root", [], (1.0, 2.0)),  # extension: the data in 320 bins
    "part3": ("datacard_part3.root", [], (0.5, 2.5)),
    "part4_exp": ("datacard_part4_exp.root", [], (0.5, 2.5)),  # the fit of each background function to the data
    "part4_poly": ("datacard_part4_poly.root", [], (0.5, 2.5)),
    "part4_pow": ("datacard_part4_pow.root", [], (0.5, 2.5)),
    "part5": ("datacard_part5.root", ["--discrete", "profile"], (0.5, 2.5)),
}


def import_model(name: str) -> tuple[Path, float]:
    ws, extra, _ = MODELS[name]
    commit = subprocess.run(
        ["git", "-C", str(HERE / "external" / "combine-jax"), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    out = WORK / "cjax" / commit / name
    if out.exists():
        return out, float("nan")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "combine-jax",
        "import",
        ws,
        "--data",
        "data_obs",
        "--dataset-kind",
        "observed",
        "--poi",
        "r",
        "--freeze",
        "MH",
        "--mass",
        "125",
        "-o",
        str(out),
        *extra,
    ]
    env = os.environ | {"PYTHONPATH": str(SHIM)}
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=WORK, env=env, check=True, capture_output=True)
    return out, time.perf_counter() - t0


def bench_model(path: Path, scan_range, npoints=20, repeat=5) -> dict:
    import jax
    import numpy as np
    from combine_jax.tensor.bundle import TensorBundle
    from combine_jax.tensor.fitting import make_fit_function
    from combine_jax.tensor.model import make_model_function
    from combine_jax.tensor.parameter_info import COORDINATE_FIELDS, fit_coordinates, model_parameter_info

    jax.config.update("jax_enable_x64", True)
    model = TensorBundle.load(path)
    info = model_parameter_info(model)
    names = info.metadata["names"]
    options = {
        "return_matrices": False,
        "inverse_update_block_size": 128,
        "max_iterations": 10000,
        "stopping_criterion": "edm",
        "edm_tolerance": 1e-4,
        "edm_validation": "directional",
        "gradient_tolerance": 1e-7,
    }
    profiled = bool(model.metadata.get("discrete_profile"))
    if profiled:
        from combine_jax.tensor.discrete_fit import make_discrete_fit_function

        function = make_discrete_fit_function(
            model, _full_function=make_model_function(model, binned_gradient="structural"), **options
        )
        union = model.arrays["discrete_profile__parameter_union"].copy()
    else:
        function = make_fit_function(
            make_model_function(model, binned_gradient="structural"),
            covariance=False,
            edm_curvature_function=make_model_function(model, binned_gradient="structural_sequential"),
            **options,
        )
    arrays = jax.device_put({n: a for n, a in model.arrays.items() if not n.startswith("parameter_info__")})
    point = info.arrays["initial"].copy()
    fixed = {"MH": float(point[names.index("MH")])} if "MH" in names else {}
    compiled = {}

    def inputs(start, fix):
        c = fit_coordinates(info, initial=start, fixed=fix)
        out = [jax.device_put({n: c[n] for n in COORDINATE_FIELDS})]
        if profiled:
            short = fit_coordinates(
                info, initial=start, fixed={**{n: float(start[i]) for i, n in enumerate(names) if not union[i]}, **fix}
            )
            out.append(jax.device_put({n: short[n] for n in COORDINATE_FIELDS}))
        return [*out, arrays]

    def fit(start, fix):
        args = inputs(start, fix)
        key = tuple(len(x["free_indices"]) for x in args[:-1])
        if key not in compiled:
            compiled[key] = jax.jit(function).lower(*args).compile()
        return jax.device_get(jax.block_until_ready(compiled[key](*args)))

    t0 = time.perf_counter()
    best = fit(point, fixed)
    first_global = time.perf_counter() - t0
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        best = fit(point, fixed)
        times.append(time.perf_counter() - t0)
    lo, hi = scan_range
    values = lo + (np.arange(npoints) + 0.5) * (hi - lo) / npoints
    t0 = time.perf_counter()
    scan = [fit(best["values"], {**fixed, "r": float(v)}) for v in values]
    first_scan = time.perf_counter() - t0
    t0 = time.perf_counter()
    scan = [fit(best["values"], {**fixed, "r": float(v)}) for v in values]
    steady_scan = time.perf_counter() - t0
    r_best = float(best["values"][names.index("r")])
    return {
        "r": r_best,
        "status": int(best["status"]),
        "scan_2dnll": [float(2 * (s["value"] - best["value"])) for s in scan],
        "scan_status": [int(s["status"]) for s in scan],
        "bestfit": {"first_call": first_global, "steady": statistics.median(times)},
        "scan20": {"first_call": first_scan, "steady": steady_scan},
    }


def main() -> None:
    import jax

    machine = os.environ.get("MACHINE")  # e.g. MACHINE=ryzen -> combine_jax_timings_{cpu,gpu}_ryzen.json
    name = f"combine_jax_timings_{jax.default_backend()}_{machine}.json" if machine else "combine_jax_timings.json"
    results = HERE / "results" / name
    out = json.loads(results.read_text()) if results.exists() else {}
    for name in sys.argv[1].split(",") if len(sys.argv) > 1 else MODELS:
        path, t_import = import_model(name)
        res = bench_model(path, MODELS[name][2])
        res["import_seconds"] = t_import
        out[name] = res
        print(
            f"{name}: r = {res['r']:.4f} status {res['status']}  bestfit {res['bestfit']['steady'] * 1e3:.1f} ms "
            f"(first {res['bestfit']['first_call']:.2f} s)  scan20 {res['scan20']['steady'] * 1e3:.1f} ms "
            f"(first {res['scan20']['first_call']:.2f} s)",
            flush=True,
        )
    results.write_text(json.dumps(out, indent=2))
    print(f"wrote {results}")


if __name__ == "__main__":
    main()
