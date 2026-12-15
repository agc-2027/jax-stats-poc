"""HS3 inputs for the tutorial steps pyhs3 can run beyond Combine's exported workspaces (results/hs3/tutorial/):

* the model-building fits to simulation: a Gaussian on the weighted events (unit-mean weights, as the notebook), one
  file per sample: part 1 (`signal_fit_part1`), part 3's nominal and scale/smear variations
  (`signal_variations_part3_*`), part 6's 20 variations (`signal_variations_part6_*`) and 4 nominal samples
  (`signal_shapes_part6_*`), with the notebook's parameter ranges;
* the expected (Asimov) dataset of part 2 (the notebook's, 1600 bins at r = 1) in Combine's part-2 export
  (`part2_asimov.json`).

Not expressible in HS3: the sideband fits (a likelihood normalised over two sub-ranges).

    pixi run python benchmarks/export_hs3_tutorial.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path

import numpy as np
import uproot

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "data"
OUT = HERE / "results" / "hs3" / "tutorial"
VARS = ["", "_scaleUp01Sigma", "_scaleDown01Sigma", "_smearUp01Sigma", "_smearDown01Sigma"]


def load(fname, tree):
    with uproot.open(DATA / fname) as f:
        a = f[tree].arrays(["CMS_hgg_mass", "weight"], library="np")
    w = a["weight"].astype(float)
    return a["CMS_hgg_mass"].astype(float), w / w.mean()


def gaussian_spec(x, w, mean_range, sigma_range):
    """A non-extended Gaussian fit of weighted events over 100-180 GeV."""
    return {
        "metadata": {"hs3_version": "0.2"},
        "distributions": [
            {"name": "signal", "type": "gaussian_dist", "x": "CMS_hgg_mass", "mean": "mean", "sigma": "sigma"}
        ],
        "data": [
            {
                "name": "mc",
                "type": "unbinned",
                "axes": [{"name": "CMS_hgg_mass", "min": 100.0, "max": 180.0}],
                "entries": [[float(v)] for v in x],
                "weights": [float(v) for v in w],
            }
        ],
        "likelihoods": [{"name": "lik", "distributions": ["signal"], "data": ["mc"]}],
        "domains": [
            {
                "name": "pars",
                "type": "product_domain",
                "axes": [
                    {"name": "mean", "min": mean_range[0], "max": mean_range[1]},
                    {"name": "sigma", "min": sigma_range[0], "max": sigma_range[1]},
                ],
            }
        ],
        "parameter_points": [
            {
                "name": "default_values",
                "parameters": [{"name": "mean", "value": 125.0}, {"name": "sigma", "value": 2.0}],
            }
        ],
        "analyses": [
            {"name": "model_s_data_obs", "likelihood": "lik", "domains": ["pars"], "parameters_of_interest": ["mean"]}
        ],
    }


def asimov_part2():
    """The notebook's part-2 Asimov dataset, as weighted bin centres in Combine's part-2 export."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.show = lambda *a, **k: plt.close("all")
    os.chdir(HERE)
    src = (HERE / "parametric_exercise.py").read_text()
    src = src[: src.index("# %% [markdown]\n# ## Part 3")]
    g = {"__name__": "notebook"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src, "parametric_exercise.py", "exec"), g)
    d = g["data_asimov"]["Tag0"]
    spec = json.loads((HERE / "results" / "hs3" / "part2.json").read_text())
    (data,) = spec["data"]
    data["entries"] = [[float(v)] for v in np.asarray(d["x"])]
    data["weights"] = [float(v) for v in np.asarray(d["w"])]
    return spec


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    specs = {"signal_fit_part1": gaussian_spec(*load("mc_part1.root", "ggH_Tag0"), (124.0, 126.0), (1.0, 5.0))}
    for v in VARS:
        specs[f"signal_variations_part3{v or '_nominal'}"] = gaussian_spec(
            *load("mc_part3.root", "ggH_Tag0" + v), (124.0, 126.0), (1.5, 2.5)
        )
    for key in [f"{p}_{c}" for p in ("ggH", "VBF") for c in ("Tag0", "Tag1")]:
        for v in VARS:
            specs[f"signal_variations_part6_{key}{v}"] = gaussian_spec(
                *load("mc_part6.root", key + v), (124.0, 126.0), (1.0, 3.0)
            )
        specs[f"signal_shapes_part6_{key}"] = gaussian_spec(*load("mc_part6.root", key), (123.0, 127.0), (1.0, 5.0))
    specs["part2_asimov"] = asimov_part2()
    for name, spec in specs.items():
        (OUT / f"{name}.json").write_text(json.dumps(spec))
    print(f"wrote {len(specs)} files to {OUT}")


if __name__ == "__main__":
    main()
