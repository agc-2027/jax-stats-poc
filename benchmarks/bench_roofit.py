"""Time RooFit's `fitTo` for the tutorial's model-building fits, which it does in RooFit rather than with a Combine
command: the signal fit to simulation (SumW2 errors) and the background fit to the sidebands (part 1), the fits of the
signal-shape variations (part 3), the sideband fits of the three background functions (part 4), and the per-category
signal fits and sideband fits (part 6). The models and options are build_workspaces.py's; one fit per dataset (the
tutorial refits each part-6 sample once more). Each task: one warm-up, then the median of 5 runs, parameters reset to
their starting values before every run.

    pixi run -e combine python benchmarks/bench_roofit.py        # -> results/roofit_timings[_$MACHINE].json
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import ROOT

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "benchmarks"))
from build_workspaces import bkg_functions, dataset, mass_and_weight  # noqa: E402

ROOT.gROOT.SetBatch(True)
ROOT.RooMsgService.instance().setGlobalKillBelow(ROOT.RooFit.ERROR)
SW2 = (ROOT.RooFit.SumW2Error(True), ROOT.RooFit.PrintLevel(-1))


def timed(fits, params):
    """`fits`: callables, each one fitTo; `params`: the RooRealVars to reset before every run."""
    start = [(p, p.getVal()) for p in params]

    def run():
        for p, v in start:
            p.setVal(v)
        t0 = time.perf_counter()
        for f in fits:
            f()
        return time.perf_counter() - t0

    run()
    return {"steady": statistics.median(run() for _ in range(5)), "fits": len(fits)}


def gaussian(mass, name, mean_range, sigma_range, mh=None):
    """A Gaussian; with `mh`, mean = MH + dMH as the tutorial's signal models."""
    sigma = ROOT.RooRealVar(f"sigma_{name}", "", 2, *sigma_range)
    if mh is None:
        mean = ROOT.RooRealVar(f"mean_{name}", "", 125, *mean_range)
        free = [mean, sigma]
    else:
        dmh = ROOT.RooRealVar(f"dMH_{name}", "", 0, *mean_range)
        mean = ROOT.RooFormulaVar(f"mean_{name}", "", "(@0+@1)", ROOT.RooArgList(mh, dmh))
        free = [dmh, sigma]
    pdf = ROOT.RooGaussian(f"g_{name}", "", mass, mean, sigma)
    return pdf, free, [mean, sigma, *free]


def main() -> None:
    out = {"_machine": {"platform": platform.platform(), "root": ROOT.gROOT.GetVersion()}}
    keep = []
    mass, weight = mass_and_weight()
    mh = ROOT.RooRealVar("MH", "MH", 125, 120, 130)
    mh.setConstant(True)

    # part 1: signal fit to simulation (SumW2) and background fit to the sidebands
    mc1 = dataset("mc_part1.root", "ggH_Tag0", mass, weight)
    pdf, free, k = gaussian(mass, "p1", (-1, 1), (1, 5), mh)
    keep += [pdf, k]
    out["signal_fit_part1"] = timed([lambda: pdf.fitTo(mc1, *SW2)], free)
    data1 = dataset("data_part1.root", "data_Tag0", mass, weight)
    mass.setRange("loSB", 100, 115)
    mass.setRange("hiSB", 135, 180)
    alpha = ROOT.RooRealVar("alpha_p1", "", -0.05, -0.2, 0)
    expo = ROOT.RooExponential("exp_p1", "", mass, alpha)
    keep += [alpha, expo]
    out["sideband_fit_part1"] = timed(
        [lambda: expo.fitTo(data1, ROOT.RooFit.Range("loSB,hiSB"), ROOT.RooFit.PrintLevel(-1))], [alpha]
    )

    # part 3: the signal-shape variations (nominal, scale and smear up/down)
    fits, free = [], []
    for v in ["", "_scaleUp01Sigma", "_scaleDown01Sigma", "_smearUp01Sigma", "_smearDown01Sigma"]:
        mc = dataset("mc_part3.root", "ggH_Tag0" + v, mass, weight, name=f"mc3{v}")
        pdf, f, k = gaussian(mass, f"p3{v}", (124, 126), (1.5, 2.5))
        keep += [mc, pdf, k]
        fits.append(lambda pdf=pdf, mc=mc: pdf.fitTo(mc, *SW2))
        free += f
    out["signal_variations_part3"] = timed(fits, free)

    # part 4: the three background functions fitted to the sidebands (build_workspaces.bkg_functions' options)
    pdfs, params = bkg_functions(mass, data1, suffix="_p4")
    opts = [ROOT.RooFit.Range("loSB,hiSB"), ROOT.RooFit.SumW2Error(True), ROOT.RooFit.PrintLevel(-1)]
    opts.append(ROOT.RooFit.Minimizer("Minuit2", "minimize"))
    keep += [pdfs, params]
    out["sideband_fits_part4"] = timed([lambda p=p: p.fitTo(data1, *opts) for p in pdfs.values()], params)

    # part 6: per process and category, the Gaussian fits of the nominal and varied samples, the signal-shape fits,
    # and per category the three background functions fitted to the sidebands
    keys = [f"{p}_{c}" for p in ("ggH", "VBF") for c in ("Tag0", "Tag1")]
    fits, free = [], []
    for key in keys:
        for v in ["", "_scaleUp01Sigma", "_scaleDown01Sigma", "_smearUp01Sigma", "_smearDown01Sigma"]:
            mc = dataset("mc_part6.root", key + v, mass, weight, name=f"mc6_{key}{v}")
            pdf, f, k = gaussian(mass, f"p6v_{key}{v}", (124, 126), (1, 3))
            keep += [mc, pdf, k]
            fits.append(lambda pdf=pdf, mc=mc: pdf.fitTo(mc, *SW2))
            free += f
    out["signal_variations_part6"] = timed(fits, free)
    fits, free = [], []
    for key in keys:
        mc = dataset("mc_part6.root", key, mass, weight, name=f"mc6s_{key}")
        pdf, f, k = gaussian(mass, f"p6s_{key}", (-2, 2), (1, 5), mh)
        keep += [mc, pdf, k]
        fits.append(lambda pdf=pdf, mc=mc: pdf.fitTo(mc, *SW2))
        free += f
    out["signal_shapes_part6"] = timed(fits, free)
    fits, free = [], []
    for cat in ("Tag0", "Tag1"):
        data = dataset("data_part6.root", f"data_{cat}", mass, weight, name=f"data6_{cat}")
        pdfs, params = bkg_functions(mass, data, suffix=f"_p6_{cat}")
        keep += [data, pdfs, params]
        fits += [lambda p=p, data=data: p.fitTo(data, *opts) for p in pdfs.values()]
        free += params
    out["sideband_fits_part6"] = timed(fits, free)

    machine = f"_{os.environ['MACHINE']}" if os.environ.get("MACHINE") else ""
    path = HERE / "results" / f"roofit_timings{machine}.json"
    path.write_text(json.dumps(out, indent=2))
    for k, v in out.items():
        if not k.startswith("_"):
            print(f"{k:28s} {v['steady'] * 1e3:9.1f} ms  ({v['fits']} fits)", flush=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
