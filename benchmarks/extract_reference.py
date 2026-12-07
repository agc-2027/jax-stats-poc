"""Collect native Combine outputs from ``combine/`` into ``results/combine_reference.json``.

Only uproot is needed (runs in the default environment). The notebook overlays
these numbers on its own results; it never needs ROOT.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import uproot

HERE = Path(__file__).resolve().parents[1]
WORK = HERE / "combine"


def tree(name: str, branches: list[str]) -> dict[str, list[float]] | None:
    path = WORK / f"higgsCombine.{name}.root"
    if not path.exists():
        return None
    t = uproot.open(path)["limit"]
    names = set(t.keys())
    keep = [b for b in branches if b in names]
    return {b: np.asarray(t[b].array(library="np"), dtype=float).tolist() for b in keep}


def main() -> None:
    ref: dict = {}
    ref["bestfit_part1"] = tree("bestfit.MultiDimFit.mH125", ["r", "deltaNLL"])
    ref["singles_part1"] = tree("singles.MultiDimFit.mH125", ["r", "quantileExpected"])
    ref["scan_part1"] = tree("scan.MultiDimFit.mH125", ["r", "deltaNLL"])
    ref["bestfit_part1_binned"] = tree("bestfit.binned.MultiDimFit.mH125", ["r", "deltaNLL"])
    gof_data, gof_toys = (
        tree("goodnessOfFit_data.GoodnessOfFit.mH125", ["limit"]),
        tree("goodnessOfFit_toys.GoodnessOfFit.mH125.123456", ["limit"]),
    )
    if gof_data and gof_toys:
        ref["gof_part2"] = {"data": gof_data["limit"][0], "toys": gof_toys["limit"]}
    ref["scan_part1_asimov"] = tree("scan.asimov.MultiDimFit.mH125", ["r", "deltaNLL"])
    ref["bestfit_part3"] = tree(
        "bestfit.with_syst.MultiDimFit.mH125",
        ["r", "CMS_scale_j", "CMS_hgg_phoIdMva", "nuisance_scale", "nuisance_smear"],
    )
    for name in ("scan.with_syst", "scan.with_syst.statonly_correct", "scan.with_syst.freezeTheory"):
        ref[name.replace(".", "_")] = tree(f"{name}.MultiDimFit.mH125", ["r", "deltaNLL"])
    for part in ("part3", "part6"):
        imp = WORK / f"impacts_{part}.json"
        if imp.exists():
            ref[f"impacts_{part}"] = json.loads(imp.read_text())
    ref["bestfit_part5_envelope"] = tree("bestfit.part5.MultiDimFit.mH125", ["r", "deltaNLL", "pdfindex_Tag0"])
    ref["scan_part5_envelope"] = tree("scan.multidimfit.MultiDimFit.mH125", ["r", "deltaNLL", "pdfindex_Tag0"])
    ref["scan_part5_fix_exp"] = tree("scan.multidimfit.fix_exp.MultiDimFit.mH125", ["r", "deltaNLL", "pdfindex_Tag0"])
    for i in range(3):
        ref[f"scan_part5_idx{i}"] = tree(f"scan.part5.idx{i}.MultiDimFit.mH125", ["r", "deltaNLL", "nll", "nll0"])
    ref["scan_part5_envelope_nll"] = tree(
        "scan.part5.envelope_nll.MultiDimFit.mH125", ["r", "deltaNLL", "nll", "nll0", "pdfindex_Tag0"]
    )
    ref["bias_part5_envelope"] = tree("bias_part5_envelope.MultiDimFit.mH125.123456", ["r", "pdfindex_Tag0", "iToy"])
    ref["bias_truth_exp_fit_poly"] = tree(
        "bias_truth_exp_fit_poly.MultiDimFit.mH125.123456", ["r", "quantileExpected", "iToy"]
    )
    ref["bestfit_part6"] = tree(
        "bestfit.part6.MultiDimFit.mH125", ["r_ggH", "r_VBF", "deltaNLL", "pdfindex_Tag0", "pdfindex_Tag1"]
    )
    for poi in ("ggH", "VBF"):
        ref[f"scan_part6_r_{poi}"] = tree(
            f"scan.part6_multiSignalModel_{poi}.MultiDimFit.mH125",
            ["r_ggH", "r_VBF", "deltaNLL", "pdfindex_Tag0", "pdfindex_Tag1"],
        )
    ref["scan2d_part6"] = tree("scan2D.part6_multiSignalModel.MultiDimFit.mH125", ["r_ggH", "r_VBF", "deltaNLL"])
    hesse = WORK / "robustHesse.robustHesse.part6_multiSignalModel.root"
    if hesse.exists():
        h = uproot.open(hesse)["h_correlation"]
        labels = list(h.axis(0).labels())
        ref["correlation_part6"] = {"labels": labels, "values": h.values().tolist()}
    out = HERE / "results" / "combine_reference.json"
    out.write_text(json.dumps({k: v for k, v in ref.items() if v is not None}))
    print(f"wrote {out} with {sorted(k for k, v in ref.items() if v is not None)}")


if __name__ == "__main__":
    main()
