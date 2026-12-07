"""RooFit's numerical integrals of the exercise's power law, the reference for the notebook's `romberg`.

The background `RooGenericPdf("TMath::Power(@0,@1)")` has no analytic integral in RooFit, so it is normalised with
the default numerical integrator (`RooIntegrator1D`, eps 1e-7, as Combine leaves it). Writes
results/roofit_integrals.json: one record per exponent and range.

    pixi run -e combine roofit-integrals
"""

import json
from pathlib import Path

import ROOT

OUT = Path(__file__).resolve().parents[1] / "results" / "roofit_integrals.json"
EXPONENTS = [-9.0, -6.491257, -3.0, -0.5]  # -6.491257: the part-4 sideband fit
RANGES = {"full": (100.0, 180.0), "sideband_lo": (100.0, 115.0), "sideband_hi": (135.0, 180.0)}


def main():
    ROOT.gErrorIgnoreLevel = ROOT.kWarning
    ROOT.RooMsgService.instance().setGlobalKillBelow(ROOT.RooFit.WARNING)
    x = ROOT.RooRealVar("CMS_hgg_mass", "", 125.0, *RANGES["full"])
    p = ROOT.RooRealVar("pow_1", "", -3.0, -10.0, -0.0001)
    pdf = ROOT.RooGenericPdf("env_pdf_0_13TeV_pow1", "", "TMath::Power(@0,@1)", ROOT.RooArgList(x, p))
    for name, (lo, hi) in RANGES.items():
        x.setRange(name, lo, hi)
    config = pdf.getIntegratorConfig() or pdf.defaultIntegratorConfig()
    records = []
    for value in EXPONENTS:
        p.setVal(value)
        for name, (lo, hi) in RANGES.items():
            integral = pdf.createIntegral(ROOT.RooArgSet(x), ROOT.RooFit.Range(name)).getVal()
            records.append({"p": value, "lower": lo, "upper": hi, "integral": integral})
    OUT.write_text(
        json.dumps(
            {
                "root": ROOT.gROOT.GetVersion(),
                "integrator": str(config.method1D().getCurrentLabel()),
                "eps_abs": config.epsAbs(),
                "eps_rel": config.epsRel(),
                "integrals": records,
            },
            indent=1,
        )
    )
    print(f"wrote {OUT} ({len(records)} integrals, {records and config.method1D().getCurrentLabel()})")


if __name__ == "__main__":
    main()
