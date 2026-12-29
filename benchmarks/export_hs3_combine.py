"""Export the exercise's own Combine workspaces to HS3 with the HS3 support of Combine PR #1297.

https://github.com/cms-analysis/HiggsAnalysis-CombinedLimit/pull/1297 (draft, 2026-10) adds HS3 serialisers for
Combine's classes, among them ProcessNormalization. This script runs text2workspace.py of that build on the
exercise's datacards (in combine/, from build_workspaces.py), exports every workspace with RooJSONFactoryWSTool and
patches what pyhs3 needs:

* type names: CMS::ProcessNormalization -> CMS::process_normalization (pyhs3's key);
* the asymmetric lnN kappas: the PR's exporter writes the names ["first", "second", ...] (RooAbsCollection::add
  flattens the pairs), so the values are read from the workspace object;
* free parameters: Combine's ModelConfig lists only constrained nuisances and finds the free ones (background shape
  and yield) at run time; HS3 requires every floating parameter in an analysis domain, so they are added;
* binned data: HS3 does not define a continuous pdf on binned data (bin centres or bin integrals?), so pyhs3 refuses
  it; Combine evaluates the pdf at the bin centres, so binned data are written as weighted entries there;
* HS3 v0.3: ROOT 6.40 writes v0.2 and pyhs3 >= 0.6 reads only v0.3, so the result is upgraded (`hs3_v03.py`).

Parts 5 and 6 cannot be exported: Combine's RooMultiPdf has no serialiser ("no export keys available").

The PR needs ROOT >= 6.40 (it does not compile with the ROOT 6.34 its branch pins). Build, with the layout of
https://github.com/maxgalli/combine-pixi-setup (a clone ending in HiggsAnalysis/CombinedLimit):

    gh pr checkout 1297                      # in the clone
    # pixi.toml: root = "6.40.*", python = "3.13.*", libboost-devel = ">=1.86" (instead of boost-cpp),
    # tbb = "*", and [target.osx-arm64.dependencies] clangxx_osx-arm64 = "20.*"
    pixi run install
    pixi run --manifest-path <clone>/pixi.toml python benchmarks/export_hs3_combine.py

Writes results/hs3/<part>.json.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import hs3_v03
import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gSystem.Load("libHiggsAnalysisCombinedLimit")

HERE = Path(__file__).resolve().parents[1]
WORK = HERE / "combine"
OUT = HERE / "results" / "hs3"
P6 = "-P HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel --PO 'map=.*/ggH:r_ggH[1,0,2]' --PO 'map=.*/VBF:r_VBF[1,0,3]'"
CARDS = {
    "part2": "datacard_part1_with_norm.txt",
    "part2_binned": "datacard_part1_binned.txt",  # the goodness-of-fit card: 320 bins + lumi_13TeV
    "part3": "datacard_part3.txt",
    "part4_exp": "datacard_part4_exp.txt",
    "part4_poly": "datacard_part4_poly.txt",  # exports (chebychev_dist), but pyhs3 has no Chebychev
    "part4_pow": "datacard_part4_pow.txt",
    "part5": "datacard_part5.txt",  # RooMultiPdf: not exportable
    "part6": f"datacard_part6_combined.txt {P6}",  # RooMultiPdf: not exportable
}


def patch(spec, w):
    for f in spec["functions"]:
        if f["type"] == "CMS::ProcessNormalization":
            f["type"] = "CMS::process_normalization"
            f["logAsymmKappa"] = [[p.first, p.second] for p in w.function(f["name"]).logAsymmKappa()]
            f.pop("expression", None)
    mc = w.obj("ModelConfig")
    skip = {v.GetName() for s in (mc.GetObservables(), mc.GetGlobalObservables()) if s for v in s}
    domains = {d["name"]: d for d in spec["domains"]}
    for a in spec["analyses"]:
        listed = {x["name"] for name in a["domains"] for x in domains[name]["axes"]}
        free = [v for v in w.allVars() if not v.isConstant() and v.GetName() not in listed | skip]
        name = a["name"] + "_nuisance_parameters"
        if name not in a["domains"]:  # a model without constrained nuisances has none
            domains[name] = {"name": name, "type": "product_domain", "axes": []}
            spec["domains"].append(domains[name])
            a["domains"].append(name)
        domains[name]["axes"] += [{"name": v.GetName(), "min": v.getMin(), "max": v.getMax()} for v in free]
    for d in spec["data"]:
        if d["type"] == "binned" and len(d["axes"]) == 1:
            (ax,) = d["axes"]
            width = (ax["max"] - ax["min"]) / ax["nbins"]
            d["type"] = "unbinned"
            d["entries"] = [[ax["min"] + (i + 0.5) * width] for i in range(ax["nbins"])]
            d["weights"] = [float(c) for c in d.pop("contents")]
    hs3_v03.upgrade(spec)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for part, card in CARDS.items():
            ws_file = Path(tmp) / f"{part}.root"
            subprocess.run(
                f"text2workspace.py {card} -m 125 -o {ws_file}", shell=True, cwd=WORK, check=True, capture_output=True
            )
            w = ROOT.TFile(str(ws_file)).Get("w")
            if any(pdf.ClassName() == "RooMultiPdf" for pdf in w.allPdfs()):
                print(f"{part:13s} not exportable: RooMultiPdf has no HS3 serialiser")
                continue
            json_file = Path(tmp) / f"{part}.json"
            ROOT.RooJSONFactoryWSTool(w).exportJSON(str(json_file))
            spec = json.loads(json_file.read_text())
            patch(spec, w)
            (OUT / f"{part}.json").write_text(json.dumps(spec))
            types = sorted({d["type"] for d in spec["distributions"]} | {f["type"] for f in spec["functions"]})
            print(f"{part:13s} -> results/hs3/{part}.json  {types}")


if __name__ == "__main__":
    main()
