"""Run the parametric exercise with native CMS Combine and time every step.

Produces the Combine reference outputs (``higgsCombine*.root``) in ``combine/``
and wall-clock timings in ``results/combine_timings.json``. Every command is
the one from the tutorial (parts 2-6); wall time includes process start-up
(ROOT initialisation is ~0.3 s per process on this machine).

    pixi run -e combine bench-combine   (or: python benchmarks/bench_combine.py --only part2,part5 --toys 1000)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
WORK = HERE / "combine"
RESULTS = HERE / "results"

MH = "-m 125 --freezeParameters MH"


def steps(ntoys: int) -> dict[str, list[tuple[str, str]]]:
    p3 = "--setParameterRanges r=0.5,2.5"
    disc = "--cminDefaultMinimizerStrategy 0"
    imp6 = (
        f"combineTool.py -M Impacts -d datacard_part6_combined_multiSignalModel.root {MH} -n .impacts_part6_multiSignal "
        f"--robustFit 1 {disc} -P r_ggH -P r_VBF"
    )
    return {
        "part2": [
            ("t2w_part1", "text2workspace.py datacard_part1_with_norm.txt -m 125"),
            # the exercise's extensions: binned data (320 bins) and the saturated goodness-of-fit test on it
            ("t2w_part1_binned", "text2workspace.py datacard_part1_binned.txt -m 125"),
            ("bestfit_part1_binned", f"combine -M MultiDimFit datacard_part1_binned.root {MH} -n .bestfit.binned"),
            (
                "gof_part2_data",
                f"combine -M GoodnessOfFit datacard_part1_binned.root --algo saturated {MH} -n .goodnessOfFit_data",
            ),
            (
                "gof_part2_toys",
                f"combine -M GoodnessOfFit datacard_part1_binned.root --algo saturated {MH} -n .goodnessOfFit_toys -t {ntoys}",
            ),
            ("bestfit_part1", f"combine -M MultiDimFit datacard_part1_with_norm.root {MH} --saveWorkspace -n .bestfit"),
            ("singles_part1", f"combine -M MultiDimFit datacard_part1_with_norm.root {MH} -n .singles --algo singles"),
            (
                "scan_part1",
                f"combine -M MultiDimFit datacard_part1_with_norm.root {MH} -n .scan --algo grid --points 20 --setParameterRanges r=1,2",
            ),
            (
                "scan_part1_asimov",
                f"combine -M MultiDimFit datacard_part1_with_norm.root {MH} -n .scan.asimov --algo grid --points 20 --setParameterRanges r=0.5,1.5 -t -1 --expectSignal 1",
            ),
        ],
        "part3": [
            ("t2w_part3", "text2workspace.py datacard_part3.txt -m 125"),
            (
                "bestfit_part3",
                f"combine -M MultiDimFit datacard_part3.root {MH} -n .bestfit.with_syst {p3} --saveWorkspace "
                "--saveSpecifiedNuis CMS_scale_j,CMS_hgg_phoIdMva,nuisance_scale,nuisance_smear",
            ),
            (
                "scan_part3",
                f"combine -M MultiDimFit datacard_part3.root {MH} -n .scan.with_syst --algo grid --points 20 {p3}",
            ),
            (
                "scan_part3_statonly",
                f"combine -M MultiDimFit higgsCombine.bestfit.with_syst.MultiDimFit.mH125.root {MH},allConstrainedNuisances "
                f"-n .scan.with_syst.statonly_correct --algo grid --points 20 {p3} --snapshotName MultiDimFit",
            ),
            (
                "scan_part3_freezetheory",
                f"combine -M MultiDimFit higgsCombine.bestfit.with_syst.MultiDimFit.mH125.root {MH} --freezeNuisanceGroups theory "
                f"-n .scan.with_syst.freezeTheory --algo grid --points 20 {p3} --snapshotName MultiDimFit",
            ),
            (
                "impacts_initial",
                f"combineTool.py -M Impacts -d datacard_part3.root {MH} -n .impacts {p3} --doInitialFit --robustFit 1",
            ),
            (
                "impacts_fits",
                f"combineTool.py -M Impacts -d datacard_part3.root {MH} -n .impacts {p3} --doFits --robustFit 1",
            ),
            (
                "impacts_collect",
                f"combineTool.py -M Impacts -d datacard_part3.root {MH} -n .impacts {p3} -o impacts_part3.json",
            ),
        ],
        "part4": [
            *[(f"t2w_part4_{f}", f"text2workspace.py datacard_part4_{f}.txt -m 125") for f in ("exp", "poly", "pow")],
            # the fit of each background function to the data
            *[
                (f"bestfit_part4_{f}", f"combine -M MultiDimFit datacard_part4_{f}.root {MH} -n .bestfit.part4_{f}")
                for f in ("exp", "poly", "pow")
            ],
            (
                "generate_exp",
                f"combine -M GenerateOnly datacard_part4_exp.root {MH} -t {ntoys} -n .generate_exp --expectSignal 1 --saveToys",
            ),
            (
                "bias_truth_exp_fit_poly",
                f"combine -M MultiDimFit datacard_part4_poly.root {MH} -t {ntoys} -n .bias_truth_exp_fit_poly --expectSignal 1 "
                "--toysFile higgsCombine.generate_exp.GenerateOnly.mH125.123456.root --algo singles",
            ),
        ],
        "part5": [
            ("t2w_part5", "text2workspace.py datacard_part5.txt -m 125"),
            # extension (not in the exercise, which only scans): the discrete-profiled best fit
            (
                "bestfit_part5_envelope",
                f"combine -M MultiDimFit datacard_part5.root {MH} -n .bestfit.part5 {disc} --saveSpecifiedIndex pdfindex_Tag0 {p3}",
            ),
            (
                "scan_part5_envelope",
                f"combine -M MultiDimFit datacard_part5.root {MH} -n .scan.multidimfit --algo grid --points 20 {disc} "
                f"--saveSpecifiedIndex pdfindex_Tag0 {p3}",
            ),
            (
                "scan_part5_fix_exp",
                f"combine -M MultiDimFit datacard_part5.root {MH},pdfindex_Tag0 --setParameters pdfindex_Tag0=0 "
                f"-n .scan.multidimfit.fix_exp --algo grid --points 20 {disc} --saveSpecifiedIndex pdfindex_Tag0 {p3}",
            ),
            *[
                (
                    f"scan_part5_idx{i}_nll",
                    f"combine -M MultiDimFit datacard_part5.root {MH},pdfindex_Tag0 --setParameters pdfindex_Tag0={i} "
                    f"-n .scan.part5.idx{i} --algo grid --points 20 {disc} --saveNLL {p3}",
                )
                for i in range(3)
            ],
            (
                "scan_part5_envelope_nll",
                f"combine -M MultiDimFit datacard_part5.root {MH} -n .scan.part5.envelope_nll --algo grid --points 20 {disc} "
                f"--saveSpecifiedIndex pdfindex_Tag0 --saveNLL {p3}",
            ),
            (
                "bias_part5_envelope",
                f"combine -M MultiDimFit datacard_part5.root {MH} --setParameters pdfindex_Tag0=0 -t {ntoys} -n .bias_part5_envelope "
                f"--expectSignal 1 {disc} --saveSpecifiedIndex pdfindex_Tag0",
            ),
        ],
        "part6": [
            (
                "combine_cards",
                "combineCards.py datacard_part6_Tag0.txt datacard_part6_Tag1.txt > datacard_part6_combined.txt",
            ),
            (
                "t2w_part6",
                "text2workspace.py datacard_part6_combined.txt -m 125 -P HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel "
                '--PO "map=.*/ggH:r_ggH[1,0,2]" --PO "map=.*/VBF:r_VBF[1,0,3]" -o datacard_part6_combined_multiSignalModel.root',
            ),
            (
                "bestfit_part6",
                f"combine -M MultiDimFit datacard_part6_combined_multiSignalModel.root {MH} -n .bestfit.part6 {disc} "
                "-P r_ggH -P r_VBF --saveSpecifiedIndex pdfindex_Tag0,pdfindex_Tag1",
            ),
            (
                "scan_part6_r_ggH",
                f"combine -M MultiDimFit datacard_part6_combined_multiSignalModel.root {MH} -n .scan.part6_multiSignalModel_ggH "
                f"--algo grid --points 20 {disc} --saveInactivePOI 1 -P r_ggH --floatOtherPOIs 1 --saveSpecifiedIndex pdfindex_Tag0,pdfindex_Tag1",
            ),
            (
                "scan_part6_r_VBF",
                f"combine -M MultiDimFit datacard_part6_combined_multiSignalModel.root {MH} -n .scan.part6_multiSignalModel_VBF "
                f"--algo grid --points 20 {disc} --saveInactivePOI 1 -P r_VBF --floatOtherPOIs 1 --saveSpecifiedIndex pdfindex_Tag0,pdfindex_Tag1",
            ),
            (
                "scan2d_part6",
                f"combine -M MultiDimFit datacard_part6_combined_multiSignalModel.root {MH} -n .scan2D.part6_multiSignalModel "
                f"--algo grid --points 800 {disc} -P r_ggH -P r_VBF --setParameterRanges r_ggH=0.5,2.5:r_VBF=-1,2",
            ),
            (
                "robusthesse_part6",
                f"combine -M MultiDimFit datacard_part6_combined_multiSignalModel.root {MH} -n .robustHesse.part6_multiSignalModel "
                f"{disc} -P r_ggH -P r_VBF --setParameterRanges r_ggH=0.5,2.5:r_VBF=-1,2 --robustHesse 1 --robustHesseSave 1 --saveFitResult",
            ),
            ("impacts_part6_initial", f"{imp6} --doInitialFit"),
            ("impacts_part6_fits", f"{imp6} --doFits"),
            ("impacts_part6_collect", f"{imp6} -o impacts_part6.json"),
        ],
    }


def patch_combinetool() -> None:
    """combineTool.py -M Impacts fails with ROOT >= 6.40: PyROOT no longer allows comparing a C++
    nullptr with None (`pdf != None`). Apply the two-line fix to the installed copy (idempotent)."""
    import HiggsAnalysis.CombinedLimit.tool_base.utils as utils

    path = Path(utils.__file__)
    src = path.read_text()
    fixed = src.replace("if pdf != None and gobs != None:", "if pdf and gobs:").replace(
        "elif pdf == None or pdf.IsA()", "elif not pdf or pdf.IsA()"
    )
    if fixed != src:
        path.write_text(fixed)
        print(f"patched {path}")


def main() -> None:
    patch_combinetool()
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="part2,part3,part4,part5,part6")
    ap.add_argument("--toys", type=int, default=1000)
    ap.add_argument("--steps", default=None, help="comma-separated step names to run (default: all steps of --only)")
    args = ap.parse_args()
    selected = set(args.steps.split(",")) if args.steps else None
    RESULTS.mkdir(exist_ok=True)
    machine = f"_{os.environ['MACHINE']}" if os.environ.get("MACHINE") else ""  # e.g. MACHINE=ryzen
    out = RESULTS / f"combine_timings{machine}.json"
    timings = json.loads(out.read_text()) if out.exists() else {}
    timings["_machine"] = {"platform": platform.platform(), "processor": platform.processor()}
    for part in args.only.split(","):
        for name, cmd in steps(args.toys)[part]:
            if selected is not None and name not in selected:
                continue
            t0 = time.perf_counter()
            with open(WORK / f"{name}.log", "w") as log:
                proc = subprocess.run(cmd, shell=True, cwd=WORK, stdout=log, stderr=subprocess.STDOUT)
            dt = time.perf_counter() - t0
            status = "ok" if proc.returncode == 0 else f"exit {proc.returncode}"
            print(f"{name:32s} {dt:9.2f} s  {status}", flush=True)
            timings[name] = {"seconds": dt, "status": status, "command": shlex.split(cmd)[0:3]}
            out.write_text(json.dumps(timings, indent=2))


if __name__ == "__main__":
    main()
