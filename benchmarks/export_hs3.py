"""Export the part-2 likelihood (unbinned S+B) to HS3 JSON with ROOT's RooJSONFactoryWSTool.

Combine's compiled workspaces cannot be exported completely: ROOT has no HS3 serialisation
for Combine classes such as ProcessNormalization ("no export keys available"). The part-2
model needs none of them, so it is rebuilt here from standard RooFit classes (same pdfs, yields,
parameter ranges and data) and exported, in HS3 v0.3 (ROOT 6.42; pyhs3 >= 0.6 reads only v0.3). Run in the
`root` environment:

    pixi run -e root export-hs3
"""

from __future__ import annotations

import json
from pathlib import Path

import ROOT

HERE = Path(__file__).resolve().parents[1]
ROOT.gROOT.SetBatch(True)

# signal shape and yield of the exercise (part 1 fits; N = xs * BR * eff * lumi)
DMH, SIGMA, N_SIG = 0.0008485664765296441, 1.996969189962153, 181.0091000000002


def main() -> None:
    f = ROOT.TFile(str(HERE / "data" / "data_part1.root"))
    mass = ROOT.RooRealVar("CMS_hgg_mass", "CMS_hgg_mass", 125, 100, 180)
    weight = ROOT.RooRealVar("weight", "weight", 0, 0, 1)
    data = ROOT.RooDataSet(
        "data_obs",
        "data_obs",
        ROOT.RooArgSet(mass, weight),
        ROOT.RooFit.Import(f.Get("data_Tag0")),
        ROOT.RooFit.WeightVar("weight"),
    )
    mean = ROOT.RooRealVar("mean", "mean", 125.0 + DMH)
    sigma = ROOT.RooRealVar("sigma", "sigma", SIGMA)
    mean.setConstant(True)
    sigma.setConstant(True)
    sig = ROOT.RooGaussian("sig", "sig", mass, mean, sigma)
    alpha = ROOT.RooRealVar("alpha", "alpha", -0.050599, -0.2, 0.0)
    bkg = ROOT.RooExponential("bkg", "bkg", mass, alpha)
    r = ROOT.RooRealVar("r", "r", 1.0, 0.0, 20.0)
    n0 = ROOT.RooRealVar("n_sig_sm", "n_sig_sm", N_SIG)
    n0.setConstant(True)
    nsig = ROOT.RooProduct("nsig", "nsig", ROOT.RooArgList(r, n0))
    nbkg = ROOT.RooRealVar("bkg_norm", "bkg_norm", 10000.0, 0.0, 30000.0)
    model = ROOT.RooAddPdf("model", "model", ROOT.RooArgList(sig, bkg), ROOT.RooArgList(nsig, nbkg))

    w = ROOT.RooWorkspace("w")
    getattr(w, "import")(model)
    getattr(w, "import")(data)
    mc = ROOT.RooStats.ModelConfig("ModelConfig", w)
    mc.SetPdf(w.pdf("model"))
    mc.SetParametersOfInterest(ROOT.RooArgSet(w.var("r")))
    mc.SetObservables(ROOT.RooArgSet(w.var("CMS_hgg_mass")))
    mc.SetNuisanceParameters(ROOT.RooArgSet(w.var("alpha"), w.var("bkg_norm")))
    getattr(w, "import")(mc)

    # RooFit's own best fit as the reference
    res = w.pdf("model").fitTo(
        w.data("data_obs"), ROOT.RooFit.Save(), ROOT.RooFit.PrintLevel(-1), ROOT.RooFit.Extended(True)
    )
    print(f"RooFit: r = {w.var('r').getVal():.5f}, alpha = {w.var('alpha').getVal():.6f}, status {res.status()}")
    for v, x in [("r", 1.0), ("alpha", -0.050599), ("bkg_norm", 10000.0)]:
        w.var(v).setVal(x)

    out = HERE / "results" / "part2_hs3.json"
    ROOT.RooJSONFactoryWSTool(w).exportJSON(str(out))
    spec = json.loads(out.read_text())
    print(f"wrote {out}: {[d['type'] for d in spec['distributions']]}")


if __name__ == "__main__":
    main()
