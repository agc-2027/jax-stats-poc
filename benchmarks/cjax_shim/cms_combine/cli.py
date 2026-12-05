import os
import sys
from pathlib import Path


def runtime_environment():
    prefix = Path(os.environ.get("CONDA_PREFIX", sys.prefix))
    lib = Path(__file__).resolve().parent / "_lib"
    lib.mkdir(exist_ok=True)
    for ext in (".so", ".dylib"):
        src = prefix / "lib" / f"libHiggsAnalysisCombinedLimit{ext}"
        if src.exists():
            link = lib / "libHiggsAnalysisCombinedLimit.so"
            if link.is_symlink() and link.resolve() != src.resolve():
                link.unlink()  # stale (the environment moved)
            if not link.exists():
                link.symlink_to(src)
            break
    return {"ROOT_INCLUDE_PATH": str(prefix / "include"), "LD_LIBRARY_PATH": f"{lib}:{prefix / 'lib'}"}
