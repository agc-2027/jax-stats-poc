"""Run the parametric exercise with combine-jax's command line and time every step.

combine-jax takes Combine's commands (`combine-jax -M MultiDimFit ...`), so the steps are `bench_combine.py`'s on the
same inputs: the workspaces native Combine's text2workspace.py wrote to combine/ (run `bench-combine` first), and
Combine's own outputs where a step reads one (the best-fit snapshot of the frozen scans, the toys of the bias study).
`bench_combine_jax.py` times the compiled fit alone through the Python API; this script covers the whole tool.

What differs from Combine's commands (recorded per step in `adapted`):
* the POIs are named (`--redefineSignalPOIs`, required), and the part-6 1D scans name the workspace's own POI range;
* the covariance (`robusthesse_part6`) comes from `--saveFitResult`: the exact Hessian instead of `--robustHesse`,
  and, as in Combine, the POIs' intervals with it;
* impacts: one `--algo batch-impacts` command instead of combineTool.py's one process per nuisance. It takes one POI,
  so part 6 needs two commands (the other POI is profiled); their time is the sum.
Not included: part 1 (model building) and `generate_exp`, for which combine-jax runs native Combine itself.

Each command is a chain of processes (device check, native Combine for the dataset, workspace import, fit) polled
every 0.5 s. Recorded per step: the wall time of the first run (everything compiled) and of a second run with the
compiled programs in `--jax-cache-dir`, the time of each stage, and inside the fit stage the compilation and the
execution of the fits. Results are compared with Combine's: best-fit POIs, scans (largest difference in -2ΔlnL),
toys (same seed, so the same toys: compared toy by toy) and impacts.

    pixi run -e combine bench-combine-jax-cli                                 # CPU
    pixi run -e combine-cuda bench-combine-jax-cli --backend gpu              # GPU (linux-64)
    ... --only part2,part5 --toys 100 --steps gof_part2_toys --no-warm --list   (--list: print the commands only)

Writes results/combine_jax_cli_timings_{cpu,gpu}[_$MACHINE].json; combine-jax's files go to combine/cjax_cli_*/, never
to combine/, since it names its outputs as Combine does.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import time
from pathlib import Path

import bench_combine

HERE = Path(__file__).resolve().parents[1]
COMBINE = HERE / "combine"
SHIM = HERE / "benchmarks" / "cjax_shim"
TIMEOUT = 3600  # s per command: a stalled step must not hold the queue (1000 toys with intervals take ~35 min)
POIS = ("r", "r_ggH", "r_VBF")
WS6 = "../datacard_part6_combined_multiSignalModel.root"
IMPACTS = {  # step: (Combine's impacts JSON, {POI: command without --output})
    "impacts_part3": (
        "impacts_part3.json",
        {
            "r": "-M MultiDimFit ../datacard_part3.root -m 125 --freezeParameters MH --redefineSignalPOIs r "
            "--setParameterRanges r=0.5,2.5 --algo batch-impacts --robustFit 1"
        },
    ),
    "impacts_part6": (
        "impacts_part6.json",
        {
            poi: f"-M MultiDimFit {WS6} -m 125 --freezeParameters MH --redefineSignalPOIs {poi} "
            "--algo batch-impacts --robustFit 1 --cminDefaultMinimizerStrategy 0"
            for poi in ("r_ggH", "r_VBF")
        },
    ),
}


def adapt(name: str, cmd: str) -> tuple[str, list[str]]:
    """Combine's command as combine-jax takes it, run from a subdirectory of combine/, and what was changed."""
    adapted = []
    cmd = re.sub(r"(?<=\s)([\w.]+\.root)", r"../\1", cmd.removeprefix("combine "))
    if "-M MultiDimFit" in cmd:
        pois = "r_ggH,r_VBF" if "_part6" in name else "r"
        cmd += f" --redefineSignalPOIs {pois}"
        adapted.append(f"--redefineSignalPOIs {pois}")
    for poi, bounds in (("r_ggH", "0,2"), ("r_VBF", "0,3")):  # the ranges of the workspace (text2workspace's --PO)
        if name == f"scan_part6_{poi}":
            cmd += f" --setParameterRanges {poi}={bounds}"
            adapted.append(f"--setParameterRanges {poi}={bounds}")
    if "--robustHesse" in cmd:
        cmd = cmd.replace(" --robustHesse 1 --robustHesseSave 1", "")
        adapted.append("without --robustHesse (covariance from --saveFitResult)")
    return cmd, adapted


def steps(ntoys: int) -> dict[str, list[tuple[str, list[tuple[str, str]], list[str]]]]:
    """{part: [(step, [(output name, command)], adaptations)]}"""
    out = {}
    for part, part_steps in bench_combine.steps(ntoys).items():
        mine = []
        for name, cmd in part_steps:
            if not cmd.startswith("combine ") or "-M GenerateOnly" in cmd:
                continue
            command, adapted = adapt(name, cmd)
            mine.append((name, [(f"{name}.root", command)], adapted))
        impacts = f"impacts_{part}"
        if impacts in IMPACTS:
            commands = [(f"{impacts}_{poi}", cmd) for poi, cmd in IMPACTS[impacts][1].items()]
            mine.append((impacts, commands, ["--algo batch-impacts, one command per POI"]))
        out[part] = mine
    return out


def run(command: str, output: str, args, work: Path, tag: str) -> dict:
    """One combine-jax command: wall time, status and what its JSON report says about the stages and the fits."""
    scratch, log = work / f"workdir_{output}", work / f"{output}.{tag}.log"
    shutil.rmtree(scratch, ignore_errors=True)
    sidecar = (work / output).with_suffix(".json")
    sidecar.unlink(missing_ok=True)
    shutil.rmtree(work / output, ignore_errors=True)  # the directory of batch-impacts; files are replaced
    cmd = ["combine-jax", *shlex.split(command), "--backend", args.backend, "--output", output]
    cmd += ["--workdir", scratch.name] + ([] if args.no_warm else ["--jax-cache-dir", "xla_cache"])
    t0 = time.perf_counter()
    with open(log, "w") as f:
        proc = subprocess.Popen(
            cmd, cwd=work, env=os.environ | {"PYTHONPATH": str(SHIM)}, stdout=f, stderr=subprocess.STDOUT
        )
        try:
            code = proc.wait(timeout=TIMEOUT)
            status = "ok" if code == 0 else f"exit {code}"
        except subprocess.TimeoutExpired:
            # its stages are process groups of their own, which it stops itself when interrupted
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            status = f"timeout {TIMEOUT} s"
    entry = {"seconds": time.perf_counter() - t0, "status": status}
    if sidecar.exists():
        report = json.loads(sidecar.read_text())
        fit = report.get("fit") or {}
        timings = fit.get("timings") or {}
        entry["stages"] = {k: v["wall_seconds"] for k, v in report.get("stages", {}).items() if "wall_seconds" in v}
        entry["compile_seconds"] = sum(timings.get(k, 0.0) for k in ("lower_seconds", "compile_seconds"))
        entry["execution_seconds"] = timings.get("execution_seconds")  # the fits alone
        entry["method_seconds"] = fit.get("execution_wall_seconds")  # all that follows the compilation
        entry["fits"] = len(fit.get("profiles") or [])
        for key in ("nonconverged_points", "impact_parameters_skipped", "impact_method"):
            if fit.get(key):
                entry[key] = fit[key]
        failed = [t["toy"] for t in fit.get("toys") or [] if t["status"] != "complete"]
        if failed:
            entry["failed_toys"] = failed
    if status != "ok":
        lines = [x for x in log.read_text(errors="replace").splitlines() if x.strip()]
        entry["error"] = " | ".join(lines[-3:])[-500:]
    return entry


def reference(command: str) -> Path | None:
    """Combine's output of the same `-n NAME -M METHOD` step."""
    words = shlex.split(command)
    name, method = words[words.index("-n") + 1], words[words.index("-M") + 1]
    found = [COMBINE / f"higgsCombine{name}.{method}.mH125{seed}.root" for seed in ("", ".123456")]
    return next((p for p in found if p.exists()), None)


def is_toys(command: str) -> bool:
    return re.search(r" -t [1-9]", command) is not None  # not the Asimov, -t -1


def compare(mine: Path, ref: Path, command: str) -> dict:
    import numpy as np
    import uproot

    a, b = (uproot.open(p)["limit"].arrays(library="np") for p in (mine, ref))
    out = {"entries": {"combine_jax": len(a["limit"]), "combine": len(b["limit"])}}
    pois = [p for p in POIS if p in a and p in b]
    if is_toys(command):  # the best fits, or without a POI the goodness of fit's test statistic, toy by toy
        for key in pois or ["limit"]:
            x, y = (
                {int(i): v for i, v, q in zip(t["iToy"], t[key], t["quantileExpected"], strict=True) if q == -1}
                for t in (a, b)
            )
            diff = np.abs([x[i] - y[i] for i in sorted(set(x) & set(y))])
            if len(diff):
                out[key] = {
                    "toys": len(diff),
                    "median_abs_diff": float(np.median(diff)),
                    "max_abs_diff": float(diff.max()),
                }
        return out
    for key in pois or ["limit"]:
        out[key] = {"combine_jax": float(a[key][0]), "combine": float(b[key][0])}
    if "--algo grid" in command:  # the points both files have, by the values of the scanned POIs
        axes = re.findall(r"-P (\S+)", command) or ["r"]
        x, y = (
            {tuple(round(float(t[p][i]), 4) for p in axes): float(t["deltaNLL"][i]) for i in range(1, len(t["limit"]))}
            for t in (a, b)
        )
        common = set(x) & set(y)
        out["points_compared"] = len(common)
        if common:
            out["max_abs_diff_2dnll"] = max(abs(2 * (x[k] - y[k])) for k in common)
    elif "--algo singles" in command:
        out["interval"] = {n: sorted(float(v) for v in t["r"][1:]) for n, t in (("combine_jax", a), ("combine", b))}
    return out


def compare_impacts(name: str, work: Path) -> dict:
    """The largest difference of a POI shift from Combine's, over the parameters both have."""
    import numpy as np
    import uproot

    ref_json, commands = IMPACTS[name]
    ref = {p["name"]: p for p in json.loads((COMBINE / ref_json).read_text())["params"]}
    out = {}
    for poi in commands:
        worst, compared, missing = (0.0, None), 0, []
        for parameter, theirs in ref.items():
            path = work / f"{name}_{poi}" / f"higgsCombine_paramFit_Test_{parameter}.MultiDimFit.mH125.root"
            if not path.exists():
                missing.append(parameter)
                continue
            r = uproot.open(path)["limit"][poi].array(library="np")  # best fit, then the two crossings
            down, nominal, up = theirs[poi]
            diff = float(np.max(np.abs(np.sort(r[1:] - r[0]) - np.sort([down - nominal, up - nominal]))))
            worst, compared = max(worst, (diff, parameter), key=lambda x: x[0]), compared + 1
        out[poi] = {"max_abs_diff_impact": worst[0], "parameter": worst[1], "compared": compared, "missing": missing}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="part2,part3,part4,part5,part6")
    ap.add_argument("--toys", type=int, default=1000)
    ap.add_argument("--steps", default=None, help="comma-separated step names to run (default: all steps of --only)")
    ap.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--no-warm", action="store_true", help="skip the second run with the compilation cache filled")
    ap.add_argument("--list", action="store_true", help="print the commands and stop")
    args = ap.parse_args()
    selected = set(args.steps.split(",")) if args.steps else None
    work = COMBINE / f"cjax_cli_{args.backend}"
    machine = f"_{os.environ['MACHINE']}" if os.environ.get("MACHINE") else ""
    path = HERE / "results" / f"combine_jax_cli_timings_{args.backend}{machine}.json"
    todo = [s for part in args.only.split(",") for s in steps(args.toys)[part] if selected is None or s[0] in selected]
    if args.list:
        for name, commands, _ in todo:
            for _, command in commands:
                print(f"{name}: combine-jax {command}")
        return
    work.mkdir(parents=True, exist_ok=True)
    out = json.loads(path.read_text()) if path.exists() else {}
    commit = subprocess.run(
        ["git", "-C", str(HERE / "external" / "combine-jax"), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    out["_machine"] = {"platform": platform.platform(), "processor": platform.processor(), "combine_jax": commit}
    for name, commands, adapted in todo:
        shutil.rmtree(work / "xla_cache", ignore_errors=True)  # the first run compiles everything
        entry = {
            "command": [c for _, c in commands],
            "adapted": adapted,
            "toys": args.toys if is_toys(commands[0][1]) else None,
        }
        for tag in ("cold",) if args.no_warm else ("cold", "warm"):
            runs = [run(command, output, args, work, tag) for output, command in commands]
            bad = next((r for r in runs if r["status"] != "ok"), None)
            entry[tag] = runs[0] if len(runs) == 1 else {"runs": runs}
            entry[tag] |= {"seconds": sum(r["seconds"] for r in runs), "status": bad["status"] if bad else "ok"}
            if len(runs) > 1 and not bad:
                entry[tag] |= {
                    k: sum(r[k] or 0.0 for r in runs)
                    for k in ("compile_seconds", "execution_seconds", "method_seconds")
                }
            if bad:
                break
        entry["status"] = entry["warm" if "warm" in entry else "cold"]["status"]
        if entry["status"] == "ok":
            try:
                if name in IMPACTS:
                    entry["compare"] = compare_impacts(name, work)
                elif ref := reference(commands[0][1]):
                    entry["compare"] = compare(work / commands[0][0], ref, commands[0][1])
            except Exception as e:  # keep the timing when a comparison fails
                entry["compare"] = {"error": f"{type(e).__name__}: {e}"[:300]}
        out[name] = entry
        path.write_text(json.dumps(out, indent=2))  # after every step: a crash keeps what ran
        times = "  ".join(f"{t} {entry[t]['seconds']:8.2f} s" for t in ("cold", "warm") if t in entry)
        print(f"{name:28s} {times}  {entry['status']}", flush=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
