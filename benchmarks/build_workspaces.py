"""Build the RooFit workspaces of Combine's parametric-fit tutorial (parts 1-6).

This is an uncommented transcription of the tutorial scripts
(``construct_models_part1.py``, ``systematics.py``,
``construct_models_bias_study_part4.py``, ``construct_models_multipdf_part5.py``
and ``construct_models_part6.py``) so that native Combine (and combine-jax) can
be run on exactly the inputs the exercise uses. Writes the workspaces and copies the
datacards (fetched into ``data/`` by ``fetch_data.py``) into ``combine/``, including the exercise's part-1
"unbinned vs binned" extension (``workspace_bkg_binned.root``: the data in 320 bins) and the datacard its
goodness-of-fit extension asks for (``datacard_part1_binned.txt``, written here; the exercise ships no such card):

    pixi run -e combine build-workspaces
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.RooMsgService.instance().setGlobalKillBelow(ROOT.RooFit.WARNING)

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "data"
WORK = HERE / "combine"  # native-Combine working directory (gitignored)

XS = {"ggH": 48.58, "VBF": 3.782}
BR = 2.7e-3


def save(fname, objects):
    f_out = ROOT.TFile(fname, "RECREATE")
    w = ROOT.RooWorkspace(objects[0], objects[0])
    for obj in objects[1:]:
        if isinstance(obj, ROOT.RooAbsData):
            getattr(w, "import")(obj)
        else:
            getattr(w, "import")(obj, ROOT.RooFit.RecycleConflictNodes())
    w.Write()
    f_out.Close()


def mass_and_weight():
    mass = ROOT.RooRealVar("CMS_hgg_mass", "CMS_hgg_mass", 125, 100, 180)
    weight = ROOT.RooRealVar("weight", "weight", 0, 0, 1)
    return mass, weight


def dataset(fname, tree, mass, weight, name=None):
    f = ROOT.TFile(str(DATA / fname))
    t = f.Get(tree)
    ROOT.SetOwnership(f, False)
    name = name or tree
    # (the TTree constructor used by the tutorial was removed in ROOT 6.40)
    return ROOT.RooDataSet(
        name, name, ROOT.RooArgSet(mass, weight), ROOT.RooFit.Import(t), ROOT.RooFit.WeightVar("weight")
    )


def part1():
    mass, weight = mass_and_weight()
    mc = dataset("mc_part1.root", "ggH_Tag0", mass, weight)
    MH = ROOT.RooRealVar("MH", "MH", 125, 120, 130)
    MH.setConstant(True)
    sigma = ROOT.RooRealVar("sigma_ggH_Tag0", "sigma_ggH_Tag0", 2, 1, 5)
    dMH = ROOT.RooRealVar("dMH_ggH_Tag0", "dMH_ggH_Tag0", 0, -1, 1)
    mean = ROOT.RooFormulaVar("mean_ggH_Tag0", "mean_ggH_Tag0", "(@0+@1)", ROOT.RooArgList(MH, dMH))
    model = ROOT.RooGaussian("model_ggH_Tag0", "model_ggH_Tag0", mass, mean, sigma)
    model.fitTo(mc, ROOT.RooFit.SumW2Error(True), ROOT.RooFit.PrintLevel(-1))
    print(f"[part1] signal fit: dMH={dMH.getVal():.6f} sigma={sigma.getVal():.6f}")
    MH.setVal(125)
    dMH.setConstant(True)
    sigma.setConstant(True)
    eff = mc.sumEntries() / (XS["ggH"] * BR)
    xs = ROOT.RooRealVar("xs_ggH", "xs_ggH", XS["ggH"])
    br = ROOT.RooRealVar("BR_gamgam", "BR_gamgam", BR)
    e = ROOT.RooRealVar("eff_ggH_Tag0", "eff_ggH_Tag0", eff)
    for v in (xs, br, e):
        v.setConstant(True)
    norm_sig = ROOT.RooProduct("model_ggH_Tag0_norm", "", ROOT.RooArgList(xs, br, e))
    save("workspace_sig_with_norm.root", ["workspace_sig", model, norm_sig])

    data = dataset("data_part1.root", "data_Tag0", mass, weight)
    mass.setRange("loSB", 100, 115)
    mass.setRange("hiSB", 135, 180)
    alpha = ROOT.RooRealVar("alpha", "alpha", -0.05, -0.2, 0)
    model_bkg = ROOT.RooExponential("model_bkg_Tag0", "model_bkg_Tag0", mass, alpha)
    model_bkg.fitTo(data, ROOT.RooFit.Range("loSB,hiSB"), ROOT.RooFit.PrintLevel(-1))
    print(f"[part1] sideband fit: alpha={alpha.getVal():.6f}")
    norm = ROOT.RooRealVar("model_bkg_Tag0_norm", "", data.numEntries(), 0, 3 * data.numEntries())
    alpha.setConstant(False)
    save("workspace_bkg.root", ["workspace_bkg", data, norm, model_bkg])
    print(f"[part1] eff={eff:.6f} N_sig={XS['ggH'] * BR * eff * 138000:.4f}")
    # the exercise's "unbinned vs binned" extension: the same data in 320 bins of 0.25 GeV
    mass.setBins(320)
    data_hist = ROOT.RooDataHist("data_hist_Tag0", "data_hist_Tag0", mass, data)
    save("workspace_bkg_binned.root", ["workspace_bkg", data_hist, norm, model_bkg])


def binned_datacard():
    """The exercise's goodness-of-fit extension: datacard_part1_with_norm.txt picking up the binned workspace and its
    RooDataHist, with one lnN nuisance appended (GoodnessOfFit needs at least one)."""
    card = Path("datacard_part1_with_norm.txt").read_text()
    card = card.replace("workspace_bkg.root ", "workspace_bkg_binned.root ").replace(
        "workspace_bkg:data_Tag0", "workspace_bkg:data_hist_Tag0"
    )
    card = card.rstrip("\n") + "\nlumi_13TeV      lnN          1.01         -\n"
    Path("datacard_part1_binned.txt").write_text(
        "# the exercise's part-2 goodness-of-fit datacard (320 bins + lumi_13TeV)\n" + card
    )


def part3():
    mass, weight = mass_and_weight()
    mc = dataset("mc_part3.root", "ggH_Tag0", mass, weight)
    MH = ROOT.RooRealVar("MH", "MH", 125, 120, 130)
    MH.setConstant(True)
    dMH = ROOT.RooRealVar("dMH_ggH_Tag0", "dMH_ggH_Tag0", 0, -5, 5)
    eta = ROOT.RooRealVar("nuisance_scale", "nuisance_scale", 0, -5, 5)
    eta.setConstant(True)
    mean = ROOT.RooFormulaVar("mean_ggH_Tag0", "mean_ggH_Tag0", "(@0+@1)*(1+0.003*@2)", ROOT.RooArgList(MH, dMH, eta))
    sigma = ROOT.RooRealVar("sigma_ggH_Tag0_nominal", "sigma_ggH_Tag0_nominal", 2, 1, 5)
    chi = ROOT.RooRealVar("nuisance_smear", "nuisance_smear", 0, -5, 5)
    chi.setConstant(True)
    sigma_f = ROOT.RooFormulaVar("sigma_ggH_Tag0", "sigma_ggH_Tag0", "@0*(1+0.045*@1)", ROOT.RooArgList(sigma, chi))
    model = ROOT.RooGaussian("model_ggH_Tag0", "model_ggH_Tag0", mass, mean, sigma_f)
    model.fitTo(mc, ROOT.RooFit.SumW2Error(True), ROOT.RooFit.PrintLevel(-1))
    print(f"[part3] signal fit: dMH={dMH.getVal():.6f} sigma={sigma.getVal():.6f}")
    xs = ROOT.RooRealVar("xs_ggH", "xs_ggH", XS["ggH"])
    br = ROOT.RooRealVar("BR_gamgam", "BR_gamgam", BR)
    e = ROOT.RooRealVar("eff_ggH_Tag0", "eff_ggH_Tag0", mc.sumEntries() / (XS["ggH"] * BR))
    for v in (xs, br, e, dMH, sigma):
        v.setConstant(True)
    norm_sig = ROOT.RooProduct("model_ggH_Tag0_norm", "", ROOT.RooArgList(xs, br, e))
    save("workspace_sig_with_syst.root", ["workspace_sig", model, norm_sig])


def bkg_functions(mass, data, suffix="Tag0", names=None, minuit2=True):
    """Exponential, 4th-order Chebychev and power law, fitted to the sidebands."""
    names = names or {
        "exp": "model_exp_bkg_Tag0",
        "poly": "model_poly_bkg_Tag0",
        "pow": "model_pow_bkg_Tag0",
    }
    keep = []
    mass.setRange("loSB", 100, 115)
    mass.setRange("hiSB", 135, 180)
    opts = [ROOT.RooFit.Range("loSB,hiSB"), ROOT.RooFit.SumW2Error(True), ROOT.RooFit.PrintLevel(-1)]
    if minuit2:
        opts.append(ROOT.RooFit.Minimizer("Minuit2", "minimize"))
    alpha = ROOT.RooRealVar(f"alpha{suffix}", f"alpha{suffix}", -0.05, -0.2, 0)
    exp = ROOT.RooExponential(names["exp"], names["exp"], mass, alpha)
    exp.fitTo(data, *opts)
    polys = [ROOT.RooRealVar(f"poly_{i}{suffix}", f"poly_{i}{suffix}", 0.01, -4, 4) for i in range(1, 5)]
    poly = ROOT.RooChebychev(names["poly"], names["poly"], mass, ROOT.RooArgList(*polys))
    poly.fitTo(data, *opts)
    pow_1 = ROOT.RooRealVar(f"pow_1{suffix}", f"pow_1{suffix}", -3, -10, -0.0001)
    pow_ = ROOT.RooGenericPdf(names["pow"], "TMath::Power(@0,@1)", ROOT.RooArgList(mass, pow_1))
    pow_.fitTo(data, *opts)
    keep += [alpha, *polys, pow_1]
    print(
        f"[bkg {suffix}] alpha={alpha.getVal():.6f} poly={[round(p.getVal(), 6) for p in polys]} pow={pow_1.getVal():.6f}"
    )
    return {"exp": exp, "poly": poly, "pow": pow_}, keep


def part4_5():
    mass, weight = mass_and_weight()
    data = dataset("data_part1.root", "data_Tag0", mass, weight)
    pdfs, keep = bkg_functions(mass, data, suffix="")
    n = data.numEntries()
    mass.setBins(320)
    data_hist = ROOT.RooDataHist("data_hist_Tag0", "data_hist_Tag0", mass, data)
    for key, pdf in pdfs.items():
        norm = ROOT.RooRealVar(f"model_{key}_bkg_Tag0_norm", "", n, 0, 3 * n)
        save(f"workspace_bkg_{key}.root", ["workspace_bkg", data_hist, norm, pdf])
    cat = ROOT.RooCategory("pdfindex_Tag0", "pdfindex_Tag0")
    multipdf = ROOT.RooMultiPdf(
        "multipdf_Tag0", "multipdf_Tag0", cat, ROOT.RooArgList(pdfs["exp"], pdfs["poly"], pdfs["pow"])
    )
    norm = ROOT.RooRealVar("multipdf_Tag0_norm", "", n, 0, 3 * n)
    save("workspace_bkg_multipdf.root", ["workspace_bkg", data_hist, cat, norm, multipdf])
    return keep


def part6():
    mass, weight = mass_and_weight()
    procs, cats = ["ggH", "VBF"], ["Tag0", "Tag1"]
    mc = {}
    for proc in procs:
        for cat in cats:
            key = f"{proc}_{cat}"
            mc[key] = dataset("mc_part6.root", key, mass, weight)
            for syst in ["scale", "smear"]:
                for d in ["Up", "Down"]:
                    k = f"{key}_{syst}{d}01Sigma"
                    mc[k] = dataset("mc_part6.root", k, mass, weight)
    mean = ROOT.RooRealVar("mean", "mean", 125, 124, 126)
    sigma = ROOT.RooRealVar("sigma", "sigma", 2, 1, 3)
    gaus = ROOT.RooGaussian("model", "model", mass, mean, sigma)
    mean_v, sigma_v = {}, {}
    for key in list(mc):
        gaus.fitTo(mc[key], ROOT.RooFit.SumW2Error(True), ROOT.RooFit.PrintLevel(-1))
        gaus.fitTo(mc[key], ROOT.RooFit.SumW2Error(True), ROOT.RooFit.PrintLevel(-1))
        mean_v[key], sigma_v[key] = mean.getVal(), sigma.getVal()
    scale_var, smear_var = {}, {}
    for proc in procs:
        for cat in cats:
            key = f"{proc}_{cat}"
            scale_var[key] = 0.5 * (
                abs(mean_v[f"{key}_scaleUp01Sigma"] / mean_v[key] - 1)
                + abs(mean_v[f"{key}_scaleDown01Sigma"] / mean_v[key] - 1)
            )
            smear_var[key] = 0.5 * (
                abs(sigma_v[f"{key}_smearUp01Sigma"] / sigma_v[key] - 1)
                + abs(sigma_v[f"{key}_smearDown01Sigma"] / sigma_v[key] - 1)
            )
    MH = ROOT.RooRealVar("MH", "MH", 125, 120, 130)
    MH.setConstant(True)
    eta = ROOT.RooRealVar("nuisance_scale", "nuisance_scale", 0, -5, 5)
    eta.setConstant(True)
    chi = ROOT.RooRealVar("nuisance_smear", "nuisance_smear", 0, -5, 5)
    chi.setConstant(True)
    xs = {p: ROOT.RooRealVar(f"xs_{p}", f"xs_{p}", XS[p]) for p in procs}
    br = ROOT.RooRealVar("BR_gamgam", "BR_gamgam", BR)
    br.setConstant(True)
    objs, keep = ["workspace_sig"], []
    for proc in procs:
        xs[proc].setConstant(True)
        for cat in cats:
            key = f"{proc}_{cat}"
            dMH = ROOT.RooRealVar(f"dMH_{key}", f"dMH_{key}", 0, -2, 2)
            mean_f = ROOT.RooFormulaVar(
                f"mean_{key}", f"mean_{key}", f"(@0+@1)*(1+{scale_var[key]:.4f}*@2)", ROOT.RooArgList(MH, dMH, eta)
            )
            sig = ROOT.RooRealVar(f"sigma_{key}_nominal", f"sigma_{key}_nominal", 2, 1, 5)
            sig_f = ROOT.RooFormulaVar(
                f"sigma_{key}", f"sigma_{key}", f"@0*(1+{smear_var[key]:.4f}*@1)", ROOT.RooArgList(sig, chi)
            )
            model = ROOT.RooGaussian(f"model_{key}", f"model_{key}", mass, mean_f, sig_f)
            model.fitTo(mc[key], ROOT.RooFit.SumW2Error(True), ROOT.RooFit.PrintLevel(-1))
            print(
                f"[part6] {key}: dMH={dMH.getVal():.6f} sigma={sig.getVal():.6f} "
                f"scale={scale_var[key]:.4f} smear={smear_var[key]:.4f}"
            )
            dMH.setConstant(True)
            sig.setConstant(True)
            e = ROOT.RooRealVar(f"eff_{key}", f"eff_{key}", mc[key].sumEntries() / (XS[proc] * BR))
            e.setConstant(True)
            norm = ROOT.RooProduct(f"model_{key}_norm", "", ROOT.RooArgList(xs[proc], br, e))
            objs += [model, norm]
            keep += [dMH, mean_f, sig, sig_f, e]
    save("workspace_sig_part6.root", objs)

    objs = ["workspace_bkg"]
    data_hist = {}
    for cat in cats:
        data = dataset("data_part6.root", f"data_{cat}", mass, weight)
        names = {k: f"model_bkg_{k}_{cat}" for k in ("exp", "poly", "pow")}
        pdfs, k = bkg_functions(mass, data, suffix=f"_{cat}", names=names)
        keep += k
        index = ROOT.RooCategory(f"pdfindex_{cat}", f"pdfindex_{cat}")
        multipdf = ROOT.RooMultiPdf(
            f"multipdf_{cat}", f"multipdf_{cat}", index, ROOT.RooArgList(pdfs["exp"], pdfs["poly"], pdfs["pow"])
        )
        n = data.numEntries()
        norm = ROOT.RooRealVar(f"multipdf_{cat}_norm", "", n, 0, 3 * n)
        mass.setBins(320)
        data_hist[cat] = ROOT.RooDataHist(f"data_hist_{cat}", f"data_hist_{cat}", mass, data)
        objs += [data_hist[cat], index, norm, multipdf]
        keep += [pdfs, index, multipdf, norm]
    save("workspace_bkg_part6.root", objs)


if __name__ == "__main__":
    import sys

    WORK.mkdir(exist_ok=True)
    os.chdir(WORK)
    if (
        all(Path(f).exists() for f in ("workspace_bkg_part6.root", "workspace_bkg_binned.root"))
        and "--force" not in sys.argv
    ):
        print(f"workspaces exist in {WORK} (use --force to rebuild); datacards refreshed")
    else:
        part1()
        part3()
        keep = part4_5()
        part6()
    for card in DATA.glob("datacard_part*.txt"):
        shutil.copy2(card, card.name)
    binned_datacard()
