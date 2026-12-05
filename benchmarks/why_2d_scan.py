"""Break down the cost of the part-6 2D scan (exact discrete profiling): one fit, fits batched, a single
function combination, and the spread of optimiser steps per fit (STATUS.md, "Why the 2D scan ...").

    pixi run python benchmarks/why_2d_scan.py
"""

import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
os.chdir(HERE)
plt.show = lambda *a, **k: plt.close("all")


def timeit(f, *args, n=3):
    import jax
    import numpy as np

    jax.block_until_ready(f(*args))
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*args))
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def main():
    g = {"__name__": "notebook"}
    exec(compile((HERE / "parametric_exercise.py").read_text(), "parametric_exercise.py", "exec"), g)
    import everwillow as ew
    import jax
    import jax.numpy as jnp
    import numpy as np

    lik, data6, best6, pts = g["lik_p6"], g["data6"], g["best6"], g["points2d"]
    combos = g["combinations"](g["SIZES6"])
    d0, s0 = data6 | {"index": best6.index}, best6.fit.state

    one = jax.jit(lambda d, x, y, s: lik.fit(d, lik.cond(r_ggH=x, r_VBF=y), s).nll)
    t_one = timeit(one, d0, 1.2, 0.8, s0, n=20)
    print(f"one fit, unbatched: {t_one * 1e3:.2f} ms -> {len(combos) * 841} one after another = {t_one * len(combos) * 841:.1f} s")

    def steps(index, x, y):
        res = ew.fit(lik.fn, lik._inside(s0), (data6 | {"index": index}, lik.cond(r_ggH=x, r_VBF=y)),
                     bounds=lik.bounds, solver=lik.solver, max_steps=lik.max_steps, throw=False)
        return res.solver_result.stats["num_steps"]

    st = np.asarray(jax.jit(jax.vmap(lambda i: jax.vmap(lambda x, y: steps(i, x, y))(pts["r_ggH"], pts["r_VBF"])))(combos))
    work = sum(st[:, b:b + 128].max() * st[:, b:b + 128].size for b in range(0, 841, 128))
    print(f"optimiser steps per fit: {st.min()}-{st.max()} (mean {st.mean():.0f}); "
          f"executed lane-steps / useful steps in batches of 128 points = {work / st.sum():.2f}")

    scan1 = jax.jit(lambda d, s: jax.lax.map(lambda pt: lik.fit(d, lik.cond(**pt), s).nll, pts, batch_size=128))
    print(f"2D scan with one function combination (841 fits): {timeit(scan1, d0, s0, n=2):.2f} s")
    print(f"2D scan, exact envelope ({len(combos) * 841} fits): {timeit(g['scan2d'], data6, best6, n=2):.2f} s")
    del jnp


if __name__ == "__main__":
    main()
