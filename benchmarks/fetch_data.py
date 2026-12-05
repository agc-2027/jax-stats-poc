"""Fetch the inputs of Combine's parametric-fit tutorial into ``data/``.

The ROOT files (inputs of the notebook) and the datacards (used by the native-Combine benchmarks) are downloaded
from the Combine repository at a pinned tag. Set ``COMBINE_SRC`` to a local CombinedLimit checkout to copy them
from there instead. Files already present are kept.
"""

import os
import shutil
import urllib.request
from pathlib import Path

TAG = "v11.1.0"
SUBDIR = "data/tutorials/parametric_exercise"
URL = f"https://raw.githubusercontent.com/cms-analysis/HiggsAnalysis-CombinedLimit/{TAG}/{SUBDIR}"
ROOT_FILES = ["data_part1.root", "mc_part1.root", "mc_part3.root", "data_part6.root", "mc_part6.root"]
DATACARDS = [
    "datacard_part1.txt",
    "datacard_part1_with_norm.txt",
    "datacard_part3.txt",
    "datacard_part4_exp.txt",
    "datacard_part4_poly.txt",
    "datacard_part4_pow.txt",
    "datacard_part5.txt",
    "datacard_part6_Tag0.txt",
    "datacard_part6_Tag1.txt",
]


def main():
    out = Path(__file__).resolve().parents[1] / "data"
    out.mkdir(exist_ok=True)
    local = Path(os.environ["COMBINE_SRC"]) / SUBDIR if "COMBINE_SRC" in os.environ else None
    for name in ROOT_FILES + DATACARDS:
        target = out / name
        if target.exists():
            continue
        if local is not None:
            shutil.copy2(local / name, target)
            print(f"copied {name} from {local}")
        else:
            urllib.request.urlretrieve(f"{URL}/{name}", target)
            print(f"downloaded {name} (Combine {TAG})")


if __name__ == "__main__":
    main()
