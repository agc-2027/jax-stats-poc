"""HS3 v0.2 -> v0.3 for the documents ROOT 6.40 writes; pyhs3 >= 0.6 reads only HS3 v0.3.

ROOT 6.42 writes v0.3 itself (`export_hs3.py`), but Combine PR #1297 builds against ROOT 6.40, so its exports
(`export_hs3_combine.py`) are upgraded here. For these documents the versions differ in five places:

* `metadata.hs3_version`;
* generic functions are of type "generic" (pyhs3 0.5 wanted "generic_function");
* domain axes carry only `name`, `min` and `max`, and an unbounded side leaves its bound out instead of `null`;
* unbinned data axes carry no binning (`nbins` would make them binned axes);
* constraint terms are listed in the likelihood's `aux_distributions`. ROOT 6.40 makes them factors of the channel's
  `product_dist`, which v0.3 evaluates once per data entry, so a constraint would enter N_events times.

Upgrade existing exports in place:

    python benchmarks/hs3_v03.py results/hs3/*.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def _bounds(axis: dict) -> dict:
    out = {"name": axis["name"]}
    for key in ("min", "max"):
        value = axis.get(key)
        if value is not None and math.isfinite(value):
            out[key] = value
    return out


def upgrade(spec: dict) -> dict:
    spec.setdefault("metadata", {})["hs3_version"] = "0.3"
    for f in spec.get("functions", []):
        if f["type"] == "generic_function":
            f["type"] = "generic"
    for d in spec.get("domains", []):
        d["axes"] = [_bounds(ax) for ax in d["axes"]]
    for d in spec.get("data", []):
        if d["type"] == "unbinned":
            d["axes"] = [_bounds(ax) for ax in d["axes"]]
    _constraints_to_aux(spec)
    return spec


def _constraints_to_aux(spec: dict) -> None:
    observables = {ax["name"] for d in spec.get("data", []) for ax in d.get("axes", [])}
    dists = {d["name"]: d for d in spec.get("distributions", [])}

    def is_constraint(name: str) -> bool:  # a Gaussian of a parameter, not of an observable
        d = dists.get(name)
        return d is not None and d["type"] == "gaussian_dist" and d["x"] not in observables

    # decide per product first: two likelihoods may share one
    moved = {
        name: [f for f in d["factors"] if is_constraint(f)] for name, d in dists.items() if d["type"] == "product_dist"
    }
    for name, constraints in moved.items():
        dists[name]["factors"] = [f for f in dists[name]["factors"] if f not in constraints]
    for lk in spec.get("likelihoods", []):
        aux = list(lk.get("aux_distributions") or [])
        for top in lk["distributions"]:
            aux += [c for c in moved.get(top, []) if c not in aux]
        if aux:
            lk["aux_distributions"] = aux


if __name__ == "__main__":
    for name in sys.argv[1:]:
        path = Path(name)
        path.write_text(json.dumps(upgrade(json.loads(path.read_text()))))
        print(f"upgraded {path} to HS3 v0.3")
