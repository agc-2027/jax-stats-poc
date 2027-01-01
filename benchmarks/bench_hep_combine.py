"""Run the parametric exercise with hep-combine (Rust rewrite of Combine, `external/hep-combine`) and time every step.

The steps are `bench_combine.py`'s, with `combine` replaced by `hep-combine combine`, on the same inputs: the
workspaces that native Combine's `text2workspace.py` wrote to combine/ (run `bench-combine` first), and Combine's own
outputs where a step reads one (the best-fit snapshot of the frozen scans, the toys of the bias study). hep-combine
names its outputs hepCombine*.root, so Combine's files stay untouched. Impacts run as combineTool.py runs them: an initial `--algo singles` fit, then one
`--algo impact -P <nuisance>` process per nuisance of Combine's impacts JSON, without `--robustFit` (refused on these
inputs); their time is the sum. The goodness of fit falls back to hep-combine's native `gof` on the text datacard,
since `-M GoodnessOfFit` is not supported on parametric models. Options hep-combine refuses on these inputs are
removed and recorded per step (`adapted`): `MH` in `--freezeParameters` (its model has no `MH`, which Combine keeps
constant anyway), `--saveWorkspace`, `--saveFitResult` and `--robustHesseSave` (outputs only). Every step records its wall time, whether it ran, and its results next to Combine's (best-fit
POIs, and for scans the largest difference in -2ΔlnL).

    pixi run -e hep-combine bench-hep-combine   (or: python benchmarks/bench_hep_combine.py --only part2 --toys 1000)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import bench_combine
import numpy as np
import uproot

HERE = Path(__file__).resolve().parents[1]
WORK = HERE / "combine"
BIN = HERE / "external" / "hep-combine" / "target" / "release" / "hep-combine"
TIMEOUT = 600  # s per step: a stalled step must not hold the queue
POIS = ("r", "r_ggH", "r_VBF")
PO6 = '--po "map=.*/ggH:r_ggH[1,0,2]" --po "map=.*/VBF:r_VBF[1,0,3]"'
REMOVED = ("--saveWorkspace", "--saveFitResult", "--robustHesseSave 1")


def adapt(cmd: str) -> str:
    """Combine's command without what hep-combine refuses on these inputs (see the module docstring)."""
    cmd = cmd.replace("--freezeParameters MH,", "--freezeParameters ").replace(" --freezeParameters MH", "")
    for opt in REMOVED:
        cmd = cmd.replace(" " + opt, "")
    return cmd


def adaptations(cmd: str) -> list[str]:
    return [opt for opt in ("--freezeParameters MH", *REMOVED) if opt in cmd]


def steps(ntoys: int) -> dict[str, list[tuple[str, str, list[str]]]]:
    hc = f"{BIN} combine"
    out = {}
    for part, part_steps in bench_combine.steps(ntoys).items():
        mine = []
        for name, cmd in part_steps:
            if cmd.startswith(("text2workspace.py", "combineCards.py")):
                continue  # the workspaces are Combine's
            if cmd.startswith("combineTool.py"):
                continue  # replaced by one native `impacts` command below
            mine.append((name, hc + adapt(cmd).removeprefix("combine"), adaptations(cmd)))
        if part == "part3":
            mine.append(("impacts_part3", "impacts", ["--robustFit 1"]))
        if part in BIAS:
            mine.append((f"bias_study_{part}", f"{BIN} bias-study {BIAS[part]} --toys {ntoys}", ["native command"]))
        if part == "part6":
            mine.append(("impacts_part6", "impacts", ["--robustFit 1"]))
        out[part] = mine
    return out


# hep-combine reads no toy files on these models and has no `-t N`; its own command generates and fits the toys. From
# exponential toys at r = 1 it fits the envelope (part 5's study) and with --fit-fixed also each function alone (part
# 4's is among them), so it does more fits than Combine's steps, on other toys: compare the pulls, not the times.
_BIAS = "datacard_part5.root --poi r --mass 125 --inject 1 --truth 0 --seed 123456"
BIAS = {
    "part4": f"{_BIAS} --fit-fixed --json hep_bias_study_part4.json",
    "part5": f"{_BIAS} --json hep_bias_study_part5.json",
}

FALLBACKS = {  # a native command for a Combine-mode step that hep-combine refuses on a workspace
    "gof_part2_data": lambda n: f"{BIN} gof datacard_part1_binned.txt --algo saturated --toys 0 --mass 125",
    "gof_part2_toys": lambda n: f"{BIN} gof datacard_part1_binned.txt --algo saturated --toys {n} --mass 125",
}


def output_pair(cmd: str) -> tuple[Path | None, Path | None]:
    """hep-combine's output file and Combine's for the same `-n NAME -M METHOD` step."""
    args = cmd.split()
    if "-n" not in args or "-M" not in args:
        return None, None
    name, method = args[args.index("-n") + 1], args[args.index("-M") + 1]
    mine = sorted(WORK.glob(f"hepCombine{name}.{method}.mH125*.root"))
    ref = sorted(WORK.glob(f"higgsCombine{name}.{method}.mH125*.root"))
    return (mine[0] if mine else None), (ref[0] if ref else None)


def compare(mine: Path, ref: Path) -> dict:
    """Best-fit POIs (first row) and, for scans, the largest |Δ(-2ΔlnL)| over the points both files share."""
    a, b = uproot.open(mine)["limit"], uproot.open(ref)["limit"]
    both = set(a.keys()) & set(b.keys())
    out = {}
    for poi in POIS:
        if poi in both:
            va, vb = a[poi].array(library="np"), b[poi].array(library="np")
            out[poi] = {"hep_combine": float(va[0]), "combine": float(vb[0])}
    if "deltaNLL" in both and a.num_entries > 3 and a.num_entries == b.num_entries:
        da, db = a["deltaNLL"].array(library="np"), b["deltaNLL"].array(library="np")
        out["max_abs_diff_2dnll"] = float(np.max(np.abs(2 * (da[1:] - db[1:]))))
    out["entries"] = {"hep_combine": int(a.num_entries), "combine": int(b.num_entries)}
    return out


IMPACTS = {  # workspace, Combine's impacts JSON, POIs, options as Combine's
    "impacts_part3": ("datacard_part3.root", "impacts_part3.json", ["r"], "--setParameterRanges r=0.5,2.5"),
    "impacts_part6": ("datacard_part6_combined_multiSignalModel.root", "impacts_part6.json", ["r_ggH", "r_VBF"], ""),
}


def run_impacts(name: str) -> dict:
    """Combine's impact procedure with hep-combine: initial fit + one process per nuisance; compared with Combine's."""
    ws, ref_json, pois, opts = IMPACTS[name]
    ref = json.loads((WORK / ref_json).read_text())["params"]
    poi_args = " ".join(f"-P {p}" for p in pois) if len(pois) > 1 else ""
    cmds = [f"{BIN} combine -M MultiDimFit {ws} -m 125 -n .hepimp_{name}.initial --algo singles {poi_args} {opts}"]
    cmds += [
        f"{BIN} combine -M MultiDimFit {ws} -m 125 -n .hepimp_{name}.{p['name']} --algo impact -P {p['name']} "
        f"--floatOtherPOIs 1 --saveInactivePOI 1 {opts}"
        for p in ref
    ]
    total, status, errors = 0.0, "ok", []
    for i, cmd in enumerate(cmds):
        log = WORK / f"hep_{name}_{i}.log"
        dt, st = run(cmd, log)
        total += dt
        if st != "ok":
            status = st
            errors.append(last_lines(log, 1))
    entry = {"seconds": total, "status": status, "command": f"{len(cmds)} processes (initial fit + one per nuisance)"}
    if errors:
        entry["error"] = " || ".join(errors[:3])
        return entry
    worst = 0.0
    for p in ref:
        rows = uproot.open(WORK / f"hepCombine.hepimp_{name}.{p['name']}.MultiDimFit.mH125.root")["limit"]
        for poi in pois:
            mine = rows[poi].array(library="np")  # nominal, then the two crossings
            theirs = p[poi]  # down, nominal, up
            lo, hi = sorted(mine[1:] - mine[0]), sorted([theirs[0] - theirs[1], theirs[2] - theirs[1]])
            worst = max(worst, abs(lo[0] - hi[0]), abs(lo[1] - hi[1]))
    entry["compare"] = {"max_abs_diff_impact": float(worst), "parameters": len(ref)}
    return entry


def run(cmd: str, log: Path) -> tuple[float, str]:
    t0 = time.perf_counter()
    try:
        with open(log, "w") as f:
            proc = subprocess.run(cmd, shell=True, cwd=WORK, stdout=f, stderr=subprocess.STDOUT, timeout=TIMEOUT)
        status = "ok" if proc.returncode == 0 else f"exit {proc.returncode}"
    except subprocess.TimeoutExpired:
        status = f"timeout {TIMEOUT} s"
    return time.perf_counter() - t0, status


def last_lines(log: Path, n: int = 3) -> str:
    lines = [x for x in log.read_text(errors="replace").splitlines() if x.strip()]
    return " | ".join(lines[-n:])[-400:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="part2,part3,part4,part5,part6")
    ap.add_argument("--toys", type=int, default=1000)
    ap.add_argument("--steps", default=None, help="comma-separated step names to run (default: all steps of --only)")
    args = ap.parse_args()
    selected = set(args.steps.split(",")) if args.steps else None
    machine = f"_{os.environ['MACHINE']}" if os.environ.get("MACHINE") else ""
    out_path = HERE / "results" / f"hep_combine_timings{machine}.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    version = subprocess.run([str(BIN), "--version"], capture_output=True, text=True).stdout.strip()
    out["_machine"] = {"platform": platform.platform(), "processor": platform.processor(), "hep_combine": version}
    for part in args.only.split(","):
        for name, cmd, adapted in steps(args.toys)[part]:
            if selected is not None and name not in selected:
                continue
            if cmd == "impacts":
                out[name] = run_impacts(name) | {"adapted": adapted}
                print(f"{name:32s} {out[name]['seconds']:9.2f} s  {out[name]['status']}", flush=True)
                out_path.write_text(json.dumps(out, indent=2))
                continue
            log = WORK / f"hep_{name}.log"
            dt, status = run(cmd, log)
            entry = {
                "seconds": dt,
                "status": status,
                "command": cmd.replace(str(BIN), "hep-combine"),
                "adapted": adapted,
            }
            if status != "ok":
                entry["error"] = last_lines(log)
                if name in FALLBACKS:
                    fb = FALLBACKS[name](args.toys)
                    dt, status = run(fb, log.with_suffix(".native.log"))
                    entry.update(seconds=dt, status=status, command=fb.replace(str(BIN), "hep-combine"), fallback=True)
                    if status != "ok":
                        entry["error"] += " || native: " + last_lines(log.with_suffix(".native.log"))
            mine, ref = output_pair(cmd)
            if status == "ok" and mine and ref:
                try:
                    entry["compare"] = compare(mine, ref)
                except Exception as e:  # a file without the branches we compare
                    entry["compare"] = {"error": f"{type(e).__name__}: {e}"[:200]}
            if name.startswith("bias_study") and status == "ok":  # its summary table, not the toys
                entry["summary"] = log.read_text().splitlines()[-25:]
            out[name] = entry
            pois = {k: round(v["hep_combine"], 4) for k, v in entry.get("compare", {}).items() if k in POIS}
            print(f"{name:32s} {entry['seconds']:9.2f} s  {status}  {pois or ''}", flush=True)
            out_path.write_text(json.dumps(out, indent=2))  # after every step: a crash keeps what ran
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
