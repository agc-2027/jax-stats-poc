"""Break down the cost of the part-6 2D scan (exact discrete profiling): one fit, fits batched, a single
function combination, and the spread of optimiser steps per fit (STATUS.md, "Why the 2D scan ...").
bench_jax.py runs `breakdown` after its tasks; on its own (executes the notebook first):

    pixi run python benchmarks/why_2d_scan.py
"""

import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
os.chdir(HERE)
plt.show = lambda *a, **k: plt.close("all")
NOTEBOOK = os.environ.get("NOTEBOOK", "parametric_exercise")  # or parametric_exercise_original


def timeit(f, *args, n=1):
    """Median wall time of `n` calls after a warm-up call."""
    import jax
    import numpy as np

    jax.block_until_ready(f(*args))
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*args))
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def breakdown(g, t_exact=None):
    """Print the breakdown for the notebook globals `g`; `t_exact`: the exact 2D scan's time, if already measured."""
    import everwillow as ew
    import jax
    import numpy as np

    lik, data6, best6, pts = g["lik_p6"], g["data6"], g["best6"], g["points2d"]
    if NOTEBOOK.endswith("_original"):
        combos, s0 = g["combinations"](g["SIZES6"]), best6.fit.state
    else:
        combos, s0 = g["combinations"](lik.sizes), best6.state
    d0 = data6 | {"index": best6.index}

    one = jax.jit(lambda d, x, y, s: lik.fit(d, lik.cond(r_ggH=x, r_VBF=y), s).nll)
    t_one = timeit(one, d0, 1.2, 0.8, s0, n=20)
    print(
        f"one fit, unbatched: {t_one * 1e3:.2f} ms -> {len(combos) * 841} one after another = {t_one * len(combos) * 841:.1f} s"
    )

    def steps(index, x, y):
        res = ew.fit(
            lik.fn,
            lik._inside(s0),
            (data6 | {"index": index}, lik.cond(r_ggH=x, r_VBF=y)),
            bounds=lik.bounds,
            solver=lik.solver,
            max_steps=lik.max_steps,
            throw=False,
        )
        return res.solver_result.stats["num_steps"]

    st = np.asarray(
        jax.jit(jax.vmap(lambda i: jax.vmap(lambda x, y: steps(i, x, y))(pts["r_ggH"], pts["r_VBF"])))(combos)
    )
    work = sum(st[:, b : b + 128].max() * st[:, b : b + 128].size for b in range(0, 841, 128))
    print(
        f"optimiser steps per fit: {st.min()}-{st.max()} (mean {st.mean():.0f}); "
        f"executed lane-steps / useful steps in batches of 128 points = {work / st.sum():.2f}"
    )

    scan1 = jax.jit(lambda d, s: jax.lax.map(lambda pt: lik.fit(d, lik.cond(**pt), s).nll, pts, batch_size=128))
    print(f"2D scan with one function combination (841 fits): {timeit(scan1, d0, s0):.2f} s")
    t_exact = timeit(g["scan2d"], data6, best6) if t_exact is None else t_exact
    print(f"2D scan, exact envelope ({len(combos) * 841} fits): {t_exact:.2f} s")


if __name__ == "__main__":
    g = {"__name__": "notebook"}
    exec(compile((HERE / f"{NOTEBOOK}.py").read_text(), f"{NOTEBOOK}.py", "exec"), g)
    breakdown(g)
