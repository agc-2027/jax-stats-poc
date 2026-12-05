"""Fetch the inputs of Combine's parametric-fit tutorial into ``data/``.

The files live in the Combine repository under
``data/tutorials/parametric_exercise``. A local checkout is used when
``COMBINE_SRC`` points to one (default ``../HiggsAnalysis/CombinedLimit``),
otherwise the files are downloaded from GitHub.
"""

from __future__ import annotations

import os
import shutil
import urllib.request
from pathlib import Path

FILES = [
    "data_part1.root",
    "mc_part1.root",
    "mc_part3.root",
    "data_part6.root",
    "mc_part6.root",
]
SUBDIR = Path("data/tutorials/parametric_exercise")
URL = "https://raw.githubusercontent.com/cms-analysis/HiggsAnalysis-CombinedLimit/main/" + str(SUBDIR)


def main() -> None:
    here = Path(__file__).resolve().parents[1]
    out = here / "data"
    out.mkdir(exist_ok=True)
    src = Path(os.environ.get("COMBINE_SRC", here.parent / "HiggsAnalysis" / "CombinedLimit")) / SUBDIR
    for name in FILES:
        target = out / name
        if target.exists():
            continue
        if (src / name).exists():
            shutil.copy2(src / name, target)
            print(f"copied {name} from {src}")
        else:
            urllib.request.urlretrieve(f"{URL}/{name}", target)
            print(f"downloaded {name}")


if __name__ == "__main__":
    main()
