"""Multi-device scaling of the batched workloads (toys, envelope toys, 2D scan); an occasional study, not part of
the routine benchmark (each device count is a process that runs the notebook first).

The batch (toys or scan points) is split over a 1D device mesh: SPMD (`jit` with the batch axis sharded) for the
toys, per-device dispatch (one jitted call per device on its chunk, independent while-loops) for the 2D scan. On a
laptop the devices are forced host CPU devices; on a GPU node the same code runs over the visible GPUs.

    pixi run bench-sharding 8                               # 8 host-CPU devices (~3 min)
    pixi run -e cuda python benchmarks/bench_sharding.py    # all visible GPUs

With CHUNKS set, one device instead: every batch split into k chunks of N/k items (`lax.map` with
`batch_size`), run one after the other; each chunk is one vmapped batch, which waits for its slowest fit:

    CHUNKS=1,2,4,8,16 pixi run -e cuda python benchmarks/bench_sharding.py   # -> results/splitting_gpu[_fp32].json
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

N = int(sys.argv[1]) if len(sys.argv) > 1 else 0
if N:
    os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + f" --xla_force_host_platform_device_count={N}"

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
os.chdir(HERE)
plt.show = lambda *a, **k: plt.close("all")


# NOTEBOOK=parametric_exercise_original runs the pre-framework notebook (results get its suffix)
NOTEBOOK = os.environ.get("NOTEBOOK", "parametric_exercise")
SUFFIX = NOTEBOOK.removeprefix("parametric_exercise")


def main() -> None:
    g: dict = {"__name__": "notebook"}
    exec(compile((HERE / f"{NOTEBOOK}.py").read_text(), f"{NOTEBOOK}.py", "exec"), g)
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = jax.devices()
    n = len(devices)
    mesh = jax.make_mesh((n,), ("batch",))

    def spmd(fn):
        """jit with the batch axis sharded over the mesh (XLA SPMD partitioning)."""
        return jax.jit(fn, in_shardings=NamedSharding(mesh, P("batch")), out_shardings=NamedSharding(mesh, P("batch")))

    def per_device(fn):
        """One jitted call per device on its chunk; async dispatch runs them concurrently and every
        device iterates its own fits independently (no cross-device synchronisation)."""
        f = jax.jit(fn)

        def run(batch):
            chunks = [jax.tree.map(lambda a, i=i: a[i::n], batch) for i in range(n)]
            return [f(jax.device_put(c, d)) for c, d in zip(chunks, devices, strict=True)]

        return run

    def pad(tree, size):
        """Pad the leading (batch) axis to a multiple of the device count."""
        return jax.tree.map(lambda a: jnp.concatenate([a, jnp.repeat(a[-1:], size - a.shape[0], axis=0)]), tree)

    lik4, lik5, lik6 = g["liks_p4"]["poly"], g["lik_p5"], g["lik_p6"]

    def bias_one(toy):
        best = lik4.fit(toy)
        lo, hi = lik4.singles(toy, "r", best, iterations=4)
        return jnp.stack([best.values["r"], lo, hi])

    if SUFFIX:  # the pre-framework notebook: discrete-profiled fits are separate functions

        def envelope_one(toy):
            res = g["fit_discrete_p5"](toy)
            return jnp.stack([res.fit.values["r"], res.index[0].astype(float)])

        def point2d(pt):
            return g["fit_discrete_p6"](g["data6"], lik6.cond(**pt), g["best6"]).fit.nll

    else:  # framework: the likelihood's fit profiles the envelopes

        def envelope_one(toy):
            res = lik5.fit(toy)
            return jnp.stack([res.values["r"], res.index[0].astype(float)])

        def point2d(pt):
            return lik6.fit(g["data6"], lik6.cond(**pt), g["best6"]).nll

    precision = "" if jax.config.read("jax_enable_x64") else "_fp32"
    if os.environ.get("CHUNKS"):
        workloads = {
            "bias_fit_poly_1000_singles": (bias_one, g["toys"]),
            "bias_part5_envelope_1000": (envelope_one, g["toys5"]),
            "scan2d_part6": (point2d, g["points2d"]),
        }
        out = {"device": str(devices[0])}
        for name, (one, batch) in workloads.items():
            size = jax.tree.leaves(batch)[0].shape[0]
            for k in (int(c) for c in os.environ["CHUNKS"].split(",")):
                chunk = -(-size // k)
                f = jax.jit(lambda b, one=one, chunk=chunk: jax.lax.map(one, b, batch_size=chunk))
                t0 = time.perf_counter()
                jax.block_until_ready(f(batch))  # compiles
                first = time.perf_counter() - t0
                t0 = time.perf_counter()
                jax.block_until_ready(f(batch))
                steady = time.perf_counter() - t0
                out[f"{name}/{k}"] = {"chunks": k, "batch_size": chunk, "first_call": first, "steady": steady}
                print(
                    f"{name:28s} {k:3d} chunks of {chunk:5d}  steady {steady:7.2f} s  (first {first:.1f} s)", flush=True
                )
        path = HERE / "results" / f"splitting_{jax.default_backend()}{precision}{SUFFIX}.json"
        path.write_text(json.dumps(out, indent=2))
        return

    # the strategy the notebook's table reports for each workload (SPMD for toys, per-device dispatch for the 2D scan)
    tasks = {
        "bias_fit_poly_1000_singles": (jax.vmap(bias_one), g["toys"], spmd),
        "bias_part5_envelope_1000": (jax.vmap(envelope_one), g["toys5"], spmd),
        "scan2d_part6": (lambda pts: jax.lax.map(point2d, pts, batch_size=128), g["points2d"], per_device),
    }
    out = {"devices": [str(d) for d in devices], "n_devices": n}
    for name, (fn, batch, wrap) in tasks.items():
        size = jax.tree.leaves(batch)[0].shape[0]
        padded = pad(batch, -(-size // n) * n)
        f, strategy = wrap(fn), wrap.__name__
        t0 = time.perf_counter()
        jax.block_until_ready(f(padded))  # compiles
        first = time.perf_counter() - t0
        t0 = time.perf_counter()
        jax.block_until_ready(f(padded))
        steady = time.perf_counter() - t0
        out[f"{name}/{strategy}"] = {"first_call": first, "steady": steady}
        print(f"{n} devices  {name:28s} {strategy:10s} steady {steady:7.2f} s  (first {first:.1f} s)", flush=True)
    path = HERE / "results" / f"sharding_{jax.default_backend()}_{n}{SUFFIX}.json"
    path.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
