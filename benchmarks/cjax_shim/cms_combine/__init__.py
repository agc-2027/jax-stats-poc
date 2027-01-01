"""Stand-in for the `cms_combine` module of the pip `higgs-combine-tool` package (benchmarks only).

combine-jax takes native Combine from that Linux-only wheel. Here it is the conda-forge `cms-combine` 11.1.0 of the
`combine` environment, the same build every native-Combine number comes from; its library (a .dylib on macOS) is
linked under the name combine-jax looks for.

combine-jax accepts only 11.1.0.post1: v11.1.0 plus the createHistogram fix (cms-analysis/HiggsAnalysis-CombinedLimit
#1345) and PyROOT fixes to text2workspace.py / combineTool.py. The shim reports that version although conda-forge's
11.1.0 may lack the fix. The fix changes only the pre-fit Asimov of variable-width binnings and template-morphing
caches; the exercise has neither (analytic pdfs, uniform bins). Do not use the shim for template cards.
"""

import os
import sys
from pathlib import Path

__version__ = "11.1.0.post1"

_NAME = "libHiggsAnalysisCombinedLimit"
LIB = Path(__file__).resolve().parent / "lib"


def link_library() -> Path:
    """lib/libHiggsAnalysisCombinedLimit.so -> the library of the active pixi environment; returns its prefix."""
    prefix = Path(os.environ.get("CONDA_PREFIX", sys.prefix))
    source = next((p for ext in (".so", ".dylib") if (p := prefix / "lib" / (_NAME + ext)).exists()), None)
    link = LIB / (_NAME + ".so")
    if source and not (link.is_symlink() and link.resolve() == source.resolve()):
        LIB.mkdir(exist_ok=True)
        link.unlink(missing_ok=True)  # another environment's
        link.symlink_to(source)
    return prefix


link_library()
