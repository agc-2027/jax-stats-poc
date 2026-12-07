"""combine-jax assumes Linux CPU-affinity APIs; provide trivial ones on macOS (benchmarks only)."""

import os

if not hasattr(os, "sched_getaffinity"):
    os.sched_getaffinity = lambda pid: set(range(os.cpu_count() or 1))
    os.sched_setaffinity = lambda pid, cpus: None
