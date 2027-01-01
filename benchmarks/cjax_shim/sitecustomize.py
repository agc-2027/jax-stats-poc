"""combine-jax's stages assume Linux; provide what they read on macOS (benchmarks only, no effect on Linux).

* CPU affinity (os.sched_*): all CPUs, no pinning;
* /proc/self/status and /proc/cpuinfo: the resident memory and CPU name its reports record;
* resource.getrusage: ru_maxrss in kB as on Linux. macOS gives bytes, which combine-jax's memory guard would read as
  1024 times the memory and stop every fit;
* resource.setrlimit: its stages raise the stack to the hard limit, which macOS refuses; the default is kept.
"""

import os
import sys

if sys.platform == "darwin":
    import platform
    import resource
    from pathlib import Path
    from types import SimpleNamespace

    os.sched_getaffinity = lambda pid: set(range(os.cpu_count() or 1))
    os.sched_setaffinity = lambda pid, cpus: None

    _getrusage, _setrlimit, _read_text = resource.getrusage, resource.setrlimit, Path.read_text

    def setrlimit(kind, limits):
        try:
            _setrlimit(kind, limits)
        except ValueError:
            if kind != resource.RLIMIT_STACK:
                raise

    def getrusage(who):
        usage = _getrusage(who)
        fields = {name: getattr(usage, name) for name in dir(usage) if name.startswith("ru_")}
        return SimpleNamespace(**fields | {"ru_maxrss": usage.ru_maxrss // 1024})

    def read_text(self, *args, **kwargs):
        if str(self) == "/proc/self/status":  # peak, not current: macOS has no cheap equivalent of VmRSS
            return f"VmRSS:\t{getrusage(resource.RUSAGE_SELF).ru_maxrss} kB\n"
        if str(self) == "/proc/cpuinfo":
            return f"model name\t: {platform.processor() or platform.machine()}\n"
        return _read_text(self, *args, **kwargs)

    resource.getrusage, resource.setrlimit, Path.read_text = getrusage, setrlimit, read_text
