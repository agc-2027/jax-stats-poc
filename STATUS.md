# Status: Combine's parametric exercise in JAX (proof of concept)

*Written 2026-12-05, updated 2026-12-07 (tutorial completed, framework notebook). Machine for every number below:
Apple M4 Max, CPU only, float64.*

## What exists

| file | what |
|---|---|
| `parametric_exercise.py` / `.ipynb` | the exercise, parts 1–6 and its extensions, written as a framework sketch (section 0: `Model` → likelihood, Asimov, toys, saturated model; `Likelihood` with fits, scans, intervals, impacts, covariances, goodness of fit, discrete profiling); executed (14 figures, no errors); `.py` is the source (jupytext) |
| `parametric_exercise_original.py` / `.ipynb` | the pre-framework version (same results), with its own benchmarks (`results/*_original.*`) |
| `pixi.toml` | envs: `default` (notebook), `combine` (Combine 11.1 + combine-jax), `hs3` (pyhs3), `cuda` (linux GPU) |
| `benchmarks/` | build the RooFit workspaces, run Combine / combine-jax / pyhs3 / this notebook, sharding test |
| `results/` | timings (`*_timings*.json`), Combine reference outputs (`combine_reference.json`), HS3 exports (`part2_hs3.json`, `hs3/`), `final_pass.log` |
| `UPSTREAM.md` | the everwillow change and upstream candidates (paramore, everwillow), issues found in other tools |
| `README.md` | how to run everything |
| `DISCRETE_PROFILING.md` | the exact discrete-profiling algorithm vs Combine's and ROOT's sweeps |
| `external/`, `patches/` | dependencies as pinned submodules; our changes to them as patches |

The repository is self-contained: evermore, paramore, everwillow, pyhs3 and combine-jax are git submodules in
`external/` at pinned commits (hep-combine, a Rust Combine, is one of them too; rabbit, the W-mass
template-fit tool, is there for later comparisons), our only changes to them (everwillow, combine-jax) are `patches/*/*.patch`, applied by
`pixi run patch` (every task runs it first), and the exercise inputs come from Combine's `v11.1.0` tag. Setup:
`git clone --recurse-submodules …` then `pixi run execute` (see README).

**Choosing the discrete-profiling method:** `DISCRETE_METHOD = "exact" | "roofit" | "combine"` in the first code
cell of the notebook (or `DISCRETE_METHOD=combine pixi run execute`); running the notebook reproduces parts 5 and 6
with that method. The stored `.ipynb` is executed with `"exact"`.

## What I did, in order

1. Read evermore, paramore, everwillow, pyhs3, combine-jax, Combine's exercise (docs + scripts) and the old zfit version.
2. pixi environments; `benchmarks/build_workspaces.py` (the exercise's ROOT scripts ship commented out, and
   ROOT 6.40 removed the `RooDataSet(TTree)` constructor they use) → all workspaces and datacards.
3. Ran every command of the exercise with native Combine, with timings, and extracted the outputs to
   `results/combine_reference.json`; the notebook overlays them on its own results.
4. Wrote the notebook. What the `ever*` packages lack is implemented in its section 0:
   * PDFs (paramore `BasePDF`s): analytic `Exponential`, `Chebychev`, `MultiPdf` (index = data, Combine's penalty),
     `GenericPdf` (RooGenericPdf) normalised numerically by `romberg`, RooFit's `RooIntegrator1D` in JAX (jittable,
     vmappable, `custom_jvp` for AD); the exercise's power law is one, as in the exercise's workspaces;
   * weighted/binned extended NLL;
   * evermore → everwillow glue (`Likelihood`) where fixing parameters is data (mask), so one compiled fit
     serves fits, scans, stat-only scans, impacts and toys, and everything `vmap`s;
   * `singles` (both 2ΔlnL = 1 crossings at once), vectorised impacts, toy generation with nuisance randomisation;
   * discrete profiling (section 0.5): `fit_discrete_exact` (every combination, one `vmap`),
     `fit_discrete_roofit` (RooFit's `RooMinimizer` loop) and `fit_discrete_combine` (Combine's `CascadeMinimizer`
     loop, its independent candidates fitted in parallel), one signature, selected by `DISCRETE_METHOD`;
   * toys and Asimov data (section 0.6).
   Code style: no type annotations; results are namedtuples (`Fit`, `Condition`, `DiscreteFit`); the library
   part (section 0) is separate from the exercise and written to be portable into a package.
5. Found that everwillow's `fit` compiled in time quadratic in the number of parameters; fixed it (see below).
6. Benchmarked native Combine, combine-jax (through its Python API: its CLI is Linux-only), pyhs3 (all
   backends; parts 2-3 on HS3 exports, Combine's own workspaces via Combine PR #1297) and this notebook; tried
   multi-device sharding on CPU.
7. Completed the tutorial: the saturated goodness-of-fit test (part 2 extension, with toys) and part-6 impacts on
   both POIs (every fit discrete-profiled), with native Combine references.
8. Rewrote the notebook as a framework sketch (the pre-framework version is kept as `parametric_exercise_original`):
   section 0 is generic (`Observable`, `Model` of `Channel`s of `Process`es with a shape and a `Rate`, `Envelope` for
   discrete profiling; the NLL, Asimov data, toys via evermore's prior sampling and the saturated model derive from
   the model; `Likelihood` with all inference methods, discrete-profiled automatically when the model has envelopes),
   and the exercise only declares models and calls methods. Same results; no speed cost (see Performance). The
   benchmark harness now runs the notebook once per process and times the compiled executable (≈ 6 min instead of
   ≈ 50); sharding is an occasional run.
9. Back to optimistix BFGS in the framework notebook (plain DFP stalled on some toys; MIGRAD itself switches DFP →
   BFGS, combine-jax uses BFGS); re-ran the notebook and its benchmarks.

## Status per part

| part | status | agreement with native Combine |
|---|---|---|
| 1 model building | done (signal/MC fit with SumW2 errors, efficiency, sideband fit, binned vs unbinned) | dMH, σ, α to 10⁻⁴; our minima are lower (RooFit stops early with 10⁻⁸ weights) |
| 2 fits, intervals, scans, Asimov, goodness of fit | done (incl. the binned and saturated goodness-of-fit extensions) | r = 1.5472, interval [1.3373, 1.7609] vs [1.3373, 1.7610], scan within 8·10⁻⁴; GoF q = 285.176 vs 285.175, toys p = 0.944 vs 0.940 |
| 3 systematics, breakdown, impacts | done | total scan within 10⁻³; our minimum has the lower NLL (Combine's tolerance); impacts: same order and sizes as the exercise's plot; vs our Combine 11.1 run, its Δr are offset by ≈ +0.002 (its r̂ stops inside MIGRAD's tolerance) and its `alpha` interval has zero width |
| 4 toys, bias study | done (3 fit functions × 1000 toys with singles) | consistent pulls (different toys) |
| 5 discrete profiling | done (envelope, pdf index vs r, envelope toys) | exact envelope is *lower* than Combine's at the 2 lowest r points (see findings) |
| 6 multi-signal, 2 categories | done (best fit, the three methods side by side, 1D scans, 2D scan, correlation, impacts on both POIs) | scans/contours on top of Combine's; small shifts explained by RooFit's Tag1 signal fit; impacts: same parameters and rankings (Combine's `alpha_Tag1` interval has zero width) |
| GPU measurements | done 2026-12-14: one RTX 4080 SUPER, float64 and float32, both notebooks, single-GPU chunk sweep | float64 results identical to the CPU's; float32 not closure-quality (see findings) |
| multi-GPU measurements | **not done** (no multi-GPU node); code path exists (`benchmarks/bench_sharding.py`) | – |

## Findings worth knowing

* **everwillow compile time (fixed by `patches/everwillow/0001-fit-flat-parameter-vector.patch`; upstreaming
  undecided):** `ew.fit` gave optimistix one scalar leaf per parameter;
  quasi-Newton solvers (BFGS, DFP) then carry an n×n pytree of pytrees (n² leaves). A 20-parameter fit compiled in 12 s (now 0.5 s); the
  vmapped part-4 toy study did not finish compiling in 30 min (now 2 s). Now the optimiser sees one flat
  vector. Tests: 426 pass; 4 updated; 1 pre-existing failure (JAX 0.12, unrelated).
* **Combine's discrete profiling stops early** (algorithms side by side: `DISCRETE_PROFILING.md`; an earlier
  explanation of mine, "frozen candidate fits", was wrong: the frozen candidate fit already prefers the
  polynomial; Combine v11.1's log shows ROOT's `RooMinimizer` discrete loop nested inside Combine's, comparing
  the functions without refitting them; cause not fully diagnosed). Combine v11.1's default search keeps the exponential at r = 0.55
  and 0.65 although its own frozen-index scans put the polynomial (with penalty) 0.94 lower in NLL there;
  combine-jax and this notebook (with any of the three methods, including Combine's own loop) agree on the lower
  envelope. On exponential-truth toys native Combine keeps the starting function in 97% of toys; here the
  polynomial is picked in about a third of them (32–35% depending on the toys and the method; ≈ P(χ²₃ > 3)).
* **MIGRAD is not plain DFP, and plain DFP is less robust; the framework notebook uses BFGS.** Minuit2's
  `DavidonErrorUpdator` applies the DFP update of the inverse Hessian but adds the BFGS term whenever δᵀγ > γᵀVγ
  (Fletcher's switching rule). With plain DFP (optimistix's, our default for a while, "MIGRAD's update") 4 of the
  framework notebook's 1000 goodness-of-fit toys did not converge (still not after 10 000 steps); BFGS converges
  them in 56–75 steps, to an NLL up to 0.095 lower, and since a vmapped batch waits for its slowest fit the stalls
  also cost time. combine-jax uses BFGS too (with Minuit's EDM stopping rule). The framework notebook is back on
  BFGS (2026-12-07); the original notebook keeps DFP and its benchmarks.
* **RooFit with tiny MC weights stops early** (NLL O(10⁻³) vs Minuit's absolute EDM threshold). For ggH/Tag1
  its signal width is 6.1 NLL units from the minimum; substituting RooFit's shapes reproduces Combine's
  r_VBF = 0.547 exactly. Rescaling weights to unit mean fixes it (minimum and SumW2 errors unchanged).
* **float32 trap:** ROOT branches are float32; with weakly-typed parameter values JAX computes the pdfs in
  float32 (−∞ log densities). Data are cast to float64.
* **HS3:** released Combine workspaces cannot be exported (ROOT has no serialiser for `ProcessNormalization`).
  Combine [PR #1297](https://github.com/cms-analysis/HiggsAnalysis-CombinedLimit/pull/1297) (draft) adds the
  serialisers: built against ROOT 6.40 (it does not compile with the ROOT 6.34 its branch pins), it exports parts 2-4;
  parts 5-6 not (`RooMultiPdf` has none). pyhs3 then needs patches (`benchmarks/export_hs3_combine.py`): the PR's type
  name, its asymmetric-lnN kappas (written as the names `"first"`/`"second"`), free parameters missing from the
  analysis domains, and binned data as weighted bin centres (HS3 leaves a continuous pdf on binned data undefined).
  pyhs3 smooths asymmetric lnN over |θ| < 1, Combine over |θ| < 0.5 (`UPSTREAM.md`). ROOT 6.40 writes `"generic"`
  where pyhs3 expects `"generic_function"`, and no `init` parameter set.
* **GPU (RTX 4080 SUPER), against the same machine's Ryzen 7 7800X3D CPU:** batched work 1.3–7× faster in float64
  (2D scan 4.2 s vs 20.1 s), single fits slower (part 6: 0.31 s vs 45 ms: a lone fit's `while_loop` launches many
  small kernels). That CPU matches the M4 Max on single fits and is up to 1.7× slower on large batches. On one GPU,
  never split a batch: one batch is fastest (2D scan 2.7 s; the notebook's chunks of 128 points, chosen on the CPU,
  give 4.2 s).
* **float32:** 2.5–15× faster again on the GPU, but the NLL (a sum of 10⁴ terms, ≈ −4·10⁴) is resolved only to
  ≈ 0.01–0.03: r moves by up to 2·10⁻³ (original notebook, part 6: 0.015), scans by up to 0.19 in −2ΔlnL, and impacts
  are wrong (the ΔNLL = 0.5 crossings are not resolved). Remedy before using float32: offset the NLL (sum each event's
  log-density relative to a reference point, like RooFit's offsetting) or accumulate in float64. Also found: the
  warm-start margin off parameter bounds (1e-9 of the range) rounds onto the bound in float32; it is now
  max(1e-9, 8 ulp) of the range (float64 unchanged).
* **Tools:** `combineTool.py -M Impacts` crashes with ROOT 6.40 (fix applied by `bench_combine.py`);
  combine-jax's CLI needs Linux and its own pip build of Combine; `benchmarks/cjax_shim` stands in for both
  (`bench_combine_jax_cli.py`).
* **hep-combine** (2.4.0) reads Combine's parametric workspaces unchanged and reproduces its fits, intervals, scans
  and impacts; `RooMultiPdf` included. Missing on such workspaces: goodness of fit, saving or reading toys,
  `--robustHesse`. Its own toy study gives pulls 6–7 wide on our model (cause not investigated).
* **combine-jax on macOS** works through `benchmarks/cjax_shim`. Its command line now does everything in the
  exercise except model building and toy generation, and 2 of the 21 part-6 impacts. 1000 toys with intervals take
  33 min for 25 s of fits, since its JSON report is rewritten after every fit.
* **Never restart MIGRAD at its own minimum before MINOS:** it stops at once with a meaningless covariance (error of
  r 0.0006 instead of 0.26), and MINOS then fails without an exception, returning crossings at the minimum.
  `bench_pyhs3.py` did this for the impacts; it now runs MINOS on the one fit from the start values and reports
  invalid intervals. The impacts became right again and 4–5× faster.

## Performance: this notebook vs Combine, hep-combine, combine-jax and pyhs3

CPU measurements on one machine (Apple M4 Max, float64), all tools on 2027-01-01, one after the other. Native
**Combine v11.1** (conda-forge, ROOT 6.40, `benchmarks/bench_combine.py`): wall time of the tutorial's command, of
which ≈ 0.2 s is process start-up. **This notebook** (the framework notebook, `pixi run bench-jax`): steady-state
wall time of the compiled call, with the one-off compilation in parentheses (optimistix BFGS, numerically normalised
power law).

The GPU columns come from another machine: an NVIDIA GeForce RTX 4080 SUPER (16 GB; a consumer card, whose float64
throughput is 1/64 of its float32) with an AMD Ryzen 7 7800X3D CPU, JAX 0.12.1 with CUDA 13, December 2026; steady
state only. In float64 the notebook runs there with no change, in the CUDA environment (`pixi run -e cuda
bench-jax`); float32 needs `JAX_ENABLE_X64=0`, which skips the notebook's float64 switch. "–" in a GPU column: not
run in float32, where some fits of the later-added rows do not finish for lack of precision. Bold: the fastest of
this machine's columns (combine-jax by its fits, without the rows marked ³); compare the GPU with its own machine's
CPU (below).

| task (exercise part) | native Combine / RooFit ¹ | hep-combine | combine-jax: fits (command) ² | this notebook, CPU | GPU, float64 | GPU, float32 † |
|---|---|---|---|---|---|---|
| signal fit to simulation, SumW2 errors (1) ¹ | 18 ms | – | – | **3.5 ms** (0.26 s) | 1.9 ms | – |
| background fit to the sidebands (1) ¹ | **0.93 ms** | – | – | 0.98 ms (109 ms) | 1.3 ms | – |
| best fit, unbinned 10k events (2) | 0.42 s | 25 ms | 7.5 ms (7.15 s) | **2.1 ms** (134 ms) | 2.4 ms | 2.3 ms |
| same, 320 bins (2) | 0.42 s | 50 ms | 3.1 ms (6.06 s) | **0.11 ms** (200 ms) | 1.9 ms | 2.4 ms |
| 68% interval, `--algo singles` (2) | 0.41 s | 49 ms | 44 ms (7.11 s) | **23 ms** (0.33 s) | 11 ms | 8.3 ms |
| 20-point scan (2) | 0.43 s | 50 ms | 42 ms (7.11 s) | **23 ms** (0.26 s) | 7.8 ms | 1.9 ms |
| expected (Asimov) 20-point scan (2) | 0.41 s | 26 ms | 8.9 ms (6.59 s) | **8.0 ms** (0.26 s) | 3.4 ms | – |
| goodness of fit (saturated), data (2) | 0.42 s | – | 3.0 ms (6.59 s) | **0.17 ms** (0.30 s) | 4.8 ms | 2.8 ms |
| goodness of fit, 1000 toys: generate + fit (2) | 1.68 s | – | 0.33 s (30.1 s) ³ | **0.32 s** (0.98 s) | 51 ms | 3.4 ms |
| fits of the 5 signal-shape variations (3) ¹ | 79 ms | – | – | **14 ms** (178 ms) | 8.1 ms | – |
| best fit with 14 nuisances (3) | 0.46 s | 25 ms | 18 ms (7.61 s) | **6.2 ms** (0.39 s) | 7.3 ms | 6.6 ms |
| 20-point scan with systematics (3) | 0.77 s | 154 ms | 183 ms (7.61 s) | **52 ms** (0.87 s) | 46 ms | 6.1 ms |
| stat-only scan, frozen at best fit (3) | 0.45 s | 50 ms | 43 ms (7.07 s) | **20 ms** (0.84 s) | 14 ms | 3.6 ms |
| scan with the theory group frozen (3) | 0.61 s | 87 ms | 133 ms (7.64 s) | **59 ms** (0.81 s) | 45 ms | – |
| impacts of 16 parameters (3) | 20.4 s | 2.29 s | **0.41 s** (9.68 s) | 0.60 s (1.33 s) | 0.24 s | 21 ms ‡ |
| sideband fits of the 3 functions (4) ¹ | 9.2 ms | – | – | **3.1 ms** (0.35 s) | 15 ms | – |
| fit to the data, exponential (4) | 0.43 s | 24 ms | 3.9 ms (6.63 s) | **0.36 ms** (0.61 s) | 6.9 ms | – |
| fit to the data, polynomial (4) | 0.41 s | 24 ms | 3.2 ms (6.64 s) | **0.46 ms** (0.63 s) | 12 ms | – |
| fit to the data, power law (4) | 0.42 s | 44 ms | 3.4 ms (7.09 s) | **0.79 ms** (0.68 s) | 37 ms | – |
| generate 1000 toys (4) | 0.75 s | – | – | **86 ms** (0.93 s) | 1.1 ms | 0.78 ms |
| fit 1000 toys + singles (4) | 10.5 s | – | 25.0 s (1969 s) ³ | **2.44 s** (2.37 s) | 0.63 s | 161 ms |
| discrete-profiled best fit (5)* | 0.43 s | 49 ms | 3.7 ms (6.61 s) | **3.6 ms** (1.60 s) | 53 ms | 40 ms |
| discrete-profiled 20-point scan (5) | 0.54 s | 0.50 s § | **42 ms** (8.13 s) § | 107 ms (1.46 s) | 102 ms | 40 ms |
| 20-point scans, each function fixed: 3 scans (5) | 1.53 s | 0.23 s | **29 ms** (19.8 s) | 95 ms (1.48 s) | 90 ms | – |
| 1000 toys, discrete profiling (5) | 6.18 s | – | 2.39 s (34.0 s) ³ | **1.80 s** (1.35 s) | 0.42 s | 59 ms |
| fits of 20 signal samples: 4 × 5 variations (6) ¹ | 0.32 s | – | – | **115 ms** (198 ms) | 22 ms | – |
| signal-shape fits of the 4 samples (6) ¹ | 65 ms | – | – | **13 ms** (177 ms) | 8.4 ms | – |
| sideband fits, 2 categories × 3 functions (6) ¹ | 13 ms | – | – | **4.0 ms** (0.72 s) | 30 ms | – |
| best fit, 2 categories × 3 pdfs (6) | 0.47 s | 152 ms | **10 ms** (7.64 s) | 40 ms (3.60 s) | 0.31 s | 113 ms |
| profiled 1D scan r_ggH (6) | 0.94 s | 2.23 s § | **140 ms** (9.63 s) § | 0.52 s (2.78 s) | 0.33 s | 131 ms |
| profiled 1D scan r_VBF (6) | 1.04 s | 2.56 s | **110 ms** (9.63 s) | 0.50 s (2.83 s) | 0.33 s | 131 ms |
| 2D scan, 29 × 29 points (6) | 16.3 s | 92.3 s ‖ | **4.81 s** (19.9 s) § | 12.6 s (5.16 s) | 4.20 s | 1.04 s |
| covariance (`--robustHesse` / AD Hessian) (6) | 0.55 s | – | 71 ms (13.2 s) | **0.30 ms** (1.12 s) | 1.0 ms | 0.65 ms |
| impacts of 21 parameters on r_ggH and r_VBF (6) | 67.3 s | 45.7 s | **0.48 s** (25.4 s) | 3.82 s (4.06 s) | 1.77 s | 0.66 s ‡ |

The discrete-profiled rows use the exact method. By method (steady state; full + partial fits run):

| task | exact | roofit | combine | native Combine | hep-combine | combine-jax: fits |
|---|---|---|---|---|---|---|
| best fit (5) | 3.6 ms (3) | 2.3 ms (4) | 1.8 ms (2 + 3) | 0.43 s | 49 ms | 3.7 ms |
| 20-point scan (5) | 107 ms (60) | 184 ms (80) | 118 ms (42 + 66) | 0.54 s | 0.50 s | 42 ms |
| 1000 toys (5) | 1.80 s (3000) | 3.63 s (4000) | 2.72 s (2306 + 3918) | 6.18 s | – | 2.39 s |
| best fit (6) | 40 ms (9) | 13 ms (6) | 8.3 ms (2 + 5) | 0.47 s | 152 ms | 10 ms |
| 1D scans r_ggH / r_VBF (6) | 0.52 s / 0.50 s (180 / 180) | 0.73 s / 0.65 s (132 / 120) | 0.36 s / 162 ms (46 + 130 / 40 + 100) | 0.94 s / 1.04 s | 2.23 s / 2.56 s | 140 ms / 110 ms |
| 2D scan (6) | 12.6 s (7569) | 24.8 s (5417) | 11.1 s (1882 + 5205) | 16.3 s | 92.3 s | 4.81 s |

\* Not a command of the exercise (part 5 only scans), run on the same inputs and options.

**hep-combine** (2.4.0, a Rust rewrite of Combine, `benchmarks/bench_hep_combine.py`): wall time of Combine's own
command, read from Combine's workspaces. Impacts: one initial fit, then one process per parameter, as
`combineTool.py`. **combine-jax** (`benchmarks/bench_combine_jax_cli.py`): Combine's commands through its CLI.

¹ Not Combine commands: the model-building fits of parts 1, 3, 4 and 6, done with RooFit
(`benchmarks/bench_roofit.py`, time of the fits only). "–" there for hep-combine and combine-jax: they start from a
finished workspace.

² combine-jax: first the time in its compiled fits, which is what compares with this notebook's column; in
parentheses the wall time of the whole command with its compiled programs already cached on disk (start-up, native
Combine preparing the data set, import of the ROOT model, bookkeeping). The first command, with compilation, takes
8–26 s. It has no toy generation of its own (native Combine's toys: "–"). Its impacts of part 6 cover 19 of the 21
parameters: it cannot fix a background shape parameter while the function choice is profiled.

³ Fits only: the toys were generated by native Combine. For part 4 the whole command takes 33 min (without cached
programs): it makes 25,051 fits and after each one rewrites a JSON report that holds all fits so far.

§ These find a lower NLL than native Combine at points far from the best fit (Combine's −2ΔlnL > 9), by up to 1.9
(part 5), 6.4 (part 6, r_ggH) and 6.7 (2D). In the 1D scans these are the points at small r, where the polynomial
becomes the best function and Combine's discrete search stays on the exponential. This notebook's exact envelope
finds the same lower values, in the 2D scan within 0.09 of combine-jax's (its Tag1 signal width differs slightly
from RooFit's, see part 6). At all other points, and in all other scans, hep-combine agrees with Combine to 0.002 in
−2ΔlnL and combine-jax to 3·10⁻⁴.

‖ hep-combine lays 800 points out as 28 × 28 including the edges, Combine as 29 × 29 bin centres: 7% fewer points.

"–" for hep-combine: on workspaces with parametric shapes it has no goodness of fit, no `--robustHesse`, and neither
saves nor reads toys. Its own toy study (`bias-study`) does run (191 s for 1000 toys, each fitted with 4 models),
but on this model its pulls are 6–7 wide and its 68% intervals cover the truth in 6–9% of the toys, also when it
fits the function it generated; the cause was not investigated, so no time is given.

† float32 is not of closure quality: r up to 2·10⁻³ from float64, scans up to 0.05 in −2ΔlnL from Combine's
(stat-only 0.19), the 68% interval [1.3380, 1.7600] instead of [1.3373, 1.7609]. ‡ Impacts wrong in float32 (part 3,
jet energy scale: +0.116 / −0.140 instead of +0.080 / −0.083). Cause and remedy in the findings.

**GPU vs CPU, on the GPU machine** (its Ryzen CPU in float64: `results/jax_timings_cpu_ryzen.json`). Batched work
gains 1.3–7× in float64 (2D scan 4.20 s vs 20.1 s, 1000 toys 0.63 s vs 3.40 s, part-6 impacts 1.77 s vs 4.47 s) and
another 2.5–15× in float32. Single fits are slower on the GPU (part 6: 0.31 s vs 45 ms): a lone fit is a
`while_loop` of small kernels whose launches cost more than their arithmetic. On one GPU the batches are best not
split (section "Scaling to many devices").

Single GPU, batch split into k chunks run one after the other (`CHUNKS=1,2,4,8,16 pixi run -e cuda bench-sharding`),
seconds, float64 / float32:

| chunks | 1000 toys, fit + singles | 1000 envelope toys | 2D scan, 7569 fits |
|---|---|---|---|
| 1 | 0.64 / 0.16 | 0.42 / 0.06 | 2.74 / 0.29 |
| 2 | 0.74 / 0.17 | 0.50 / 0.10 | 3.19 / 0.43 |
| 4 | 0.92 / 0.39 | 0.69 / 0.18 | 3.38 / 0.67 |
| 8 | 1.67 / 0.50 | 0.93 / 0.36 | 4.59 / 1.14 |
| 16 | 2.90 / 0.88 | 1.66 / 0.74 | 6.43 / 2.16 |

**pyhs3, every backend** (`benchmarks/bench_pyhs3.py`, 2027-01-01). pyhs3
compiles the NLL and its gradient with one backend per column (PyTensor C (CVM), C (fused), numba, JAX) and has no
minimiser: in those columns iminuit minimises it with its default strategy 1 (MIGRAD, one fit per scan point; MINOS
for the interval and the impacts' crossings, then a fit at each crossing). In the jaxify column pyhs3's likelihood is
converted to a JAX function and minimised this notebook's way (jit, optimistix BFGS, `vmap`; no crossing search in
pyhs3: "–"). Part-2 unbinned rows: the part-2 likelihood rebuilt from standard RooFit classes (`export_hs3.py`); the
others: Combine's own workspaces exported with PR #1297 (`export_hs3_combine.py`; that build only exports, all
native-Combine numbers are the release). Every backend reproduces Combine: r = 1.5472 / 1.5482 (binned), interval
[1.3373, 1.7610], q = 285.175; part 3: r = 1.5604, impacts as this notebook, 
most scan points within 0.01 of Combine's (single far points up to 0.06, where MIGRAD stops early; the expected scan
as this notebook's, whose Asimov data set it uses).

| task (exercise part) | PyTensor C (CVM) | PyTensor C (fused) | numba | JAX | `pyhs3.jaxify` + optimistix BFGS + `vmap` | this notebook |
|---|---|---|---|---|---|---|
| signal fit to simulation, SumW2 errors (1) | 11 ms | 5.9 ms | **0.70 ms** | 5.2 ms | 2.2 ms | 3.5 ms |
| best fit, unbinned 10k events (2) | 13 ms | 14 ms | 7.3 ms | 10 ms | 6.3 ms | **2.1 ms** |
| 20-point scan (2) | 114 ms | 109 ms | 64 ms | 93 ms | 35 ms | **23 ms** |
| 68% interval, MINOS / `--algo singles` (2) | 21 ms | 20 ms | **11 ms** | 15 ms | – | 23 ms |
| best fit, 320 bins (2) | 2.7 ms | 1.9 ms | 0.56 ms | 2.0 ms | 0.20 ms | **0.11 ms** |
| expected (Asimov) 20-point scan (2) | 31 ms | 26 ms | 12 ms | 20 ms | 19 ms | **8.0 ms** |
| goodness of fit (saturated), data (2) | 2.8 ms | 1.9 ms | 0.56 ms | 2.0 ms | 0.21 ms | **0.17 ms** |
| goodness of fit, 1000 toys: generate + fit (2) ⁴ | 38.5 s | 49.4 s | 22.7 s | 25.7 s | – | **0.32 s** |
| fits of the 5 signal-shape variations (3) | 47 ms | 28 ms | **2.9 ms** | 22 ms | 13 ms | 14 ms |
| best fit with 14 nuisances (3) | 141 ms | 130 ms | 65 ms | 81 ms | 21 ms | **6.2 ms** |
| 20-point scan with systematics (3) | 4.58 s | 3.78 s | 2.38 s | 2.25 s | 168 ms | **52 ms** |
| stat-only scan, frozen at best fit (3) | 174 ms | 153 ms | 89 ms | 102 ms | 45 ms | **20 ms** |
| scan with the theory group frozen (3) | 2.77 s | 2.42 s | 1.37 s | 1.27 s | 146 ms | **59 ms** |
| impacts of 16 parameters (3) | 6.08 s | 5.86 s | 2.64 s | 3.77 s | – | **0.60 s** |
| fit to the data, exponential (4) | 41 ms | 20 ms | 3.1 ms | 15 ms | **0.36 ms** | 0.36 ms |
| fit to the data, polynomial (4) | 58 ms | 28 ms | 4.4 ms | 21 ms | 0.69 ms | **0.46 ms** |
| fit to the data, power law (4) | 46 ms | 22 ms | 4.7 ms | 20 ms | **0.62 ms** | 0.79 ms |
| generate 1000 toys (4) ⁴ | 0.30 s | 0.31 s | 0.30 s | 0.30 s | – | **86 ms** |
| fit 1000 toys + interval (4) ⁴ | 448 s | 515 s | 209 s | 242 s | – | **2.44 s** |
| fits of 20 signal samples: 4 × 5 variations (6) | 164 ms | 113 ms | **12 ms** | 92 ms | 53 ms | 115 ms |
| signal-shape fits of the 4 samples (6) | 30 ms | 22 ms | **2.4 ms** | 17 ms | 10 ms | 13 ms |
| NLL + gradient, one call (2) | 268 µs | 282 µs | 155 µs | 212 µs | – | – |
| compile, part-2 / part-3 likelihood ⁵ | 0.96 s / 0.50 s | 159 ms / 0.29 s | 0.77 s / 0.47 s | 0.41 s / 0.49 s | 0.21 s / 2.44 s | 134 ms / 0.39 s |

⁴ pyhs3 can only swap the data of a compiled likelihood for binned channels, so the toys use HS3 v0.3's
`bincounts_extended_dist` (`binned_model` in `bench_pyhs3.py`): the same model, but integrated over each bin instead
of taken at the bin centre as Combine does (q of the data 285.042 instead of 285.175, as expected). One fit after
the other, interval from MINOS; all 1000 toys converged, p-value 0.949, pulls of mean -0.15 and width 1.01. "–" for
`jaxify`: it bakes the data into the function. ⁵ With PyTensor's compilation cache filled; part 3 of the `jaxify`
column includes the fit and two scans.

Not possible in pyhs3: parts 5–6 with discrete profiling (no MultiPdf, and Combine's `RooMultiPdf` has no HS3
export). pyhs3's fastest backend with iminuit is 4–10× slower per fit than this notebook, 1.5–43× on scans and
impacts (part 3 most: every conditional fit restarts MIGRAD with 16 free parameters on 10k events) and 71–86× on
toys; its batched path (`jaxify` + `vmap`) takes 0.8–3× this notebook's time. numba with iminuit is faster in MINOS
for the 68% interval and in the small fits to simulated signal (5–9×).

**Reading the numbers.**
* The model is tiny (≤ 33 parameters, 10k events or 640 bins) and Combine is fast: a fit is a few ms in any
  implementation, and a Combine command is dominated by process start-up and I/O.
* Against native Combine the gains are in *batched* work, because a batch is one compiled program instead of a loop
  over fits or processes: impacts 34× (part 3) and 18× (part 6), toy fits 4.3×, goodness-of-fit toys 5.3×,
  discrete-profiled toys 3.4×, single-category scans 5–51×. The part-6 scans gain least (1D 1.8–2.1×, 2D 1.3×): 33
  parameters and up to 9 fits per point, and on a CPU a batch of fits runs no faster than the fits one by one (one
  fit: 1.6 ms; 7569 one by one ≈ 12.3 s; batched 12.6 s), since every batch waits for its slowest fit. RooFit's fits
  of the model building are 2.8–6× slower than ours (the single sideband fit of part 1: 0.93 ms against 0.98 ms).
* **hep-combine** is the fastest way to run Combine's commands on single-category models: 5–18× faster than native
  Combine in parts 2–4, mostly because it starts in milliseconds, with the same results. With discrete profiling
  over two categories it is slower than native Combine: 2.23 s against 0.94 s for a 1D scan, 92.3 s against 16.3 s
  for the 2D scan. Where best fits differ (part 3: r = 1.5604, Combine 1.5585), it is at the same minimum as this
  notebook; Combine stops within Minuit's tolerance.
* **combine-jax** is the fastest in the discrete-profiled scans and in the impacts: 2.5–5× faster than this
  notebook's exact envelope in part 5's scan and in part 6, 1.5× and 8× in the impacts. It does less work, not the
  same work faster: one chain of MIGRAD fits per point, started at the best fit and stopped at Minuit's tolerance
  (28 steps per point of the 2D scan), where the exact envelope runs 9 full fits of ≈ 170 steps. This notebook is
  2.9–28× faster in single fits without discrete profiling and 1.1–4× in the scans and intervals of parts 2–3.
  Around the fits, a combine-jax command takes at least 6 s.
* One-off compilation costs 0.1–5 s per program. It is paid once per model and set of shapes (data, parameter values
  and fixed parameters are all runtime arguments), and could be cached on disk.
* The numerics agree with Combine to 10⁻³ in −2ΔlnL in the scans of parts 2 and 3 that profile every nuisance (the
  expected scan to 0.14: our Asimov data set has 1600 bins, Combine's is binned differently), to 0.01 and 0.03 in
  the two that freeze nuisances at their best-fit values (Combine stops at slightly different ones), and to 0.09 in
  part 6, where our Tag1 signal width differs slightly from RooFit's; where best fits differ, our minimum is lower
  (part 3) or Combine's discrete search stops early (parts 5 and 6).

CPU scaling with forced host devices (`pixi run bench-sharding N`), seconds:

| devices | 1000 toys, fit + singles (SPMD) | 1000 envelope toys (SPMD) | 2D scan, 7569 fits (per-device) |
|---|---|---|---|
| 1 | 2.91 | 1.80 | 12.1 |
| 2 | 2.09 | 1.28 | 12.1 |
| 4 | 1.55 | 1.05 | 11.5 |
| 8 | 1.36 | 1.33 | 13.4 |

### The framework's cost: none

Both notebooks measured back to back with the same minimiser, DFP (before the framework notebook went back to BFGS;
`results/abstraction_cost_original.json` and `results/abstraction_cost_framework.json`):

| task | original | framework | framework / original |
|---|---|---|---|
| best fit, unbinned (2) | 3.0 ms | 3.1 ms | 1.02 |
| best fit, 320 bins (2) | 0.14 ms | 0.12 ms | 0.88 |
| singles (2) | 20 ms | 20 ms | 0.99 |
| 20-point scan (2) | 22 ms | 22 ms | 1.00 |
| goodness of fit, data (2) | 0.14 ms | 0.15 ms | 1.05 |
| goodness of fit, 1000 toys (2) | 0.65 s | 1.5 s | 2.27 (DFP stalled on 4 of the framework's toys, see findings; BFGS: 0.32 s) |
| best fit, 17 parameters (3) | 5.3 ms | 5.0 ms | 0.95 |
| 20-point scan (3) | 50 ms | 36 ms | 0.73 |
| stat-only scan (3) | 31 ms | 29 ms | 0.93 |
| impacts (3) | 0.56 s | 0.53 s | 0.96 |
| generate 1000 toys (4) | 79 ms | 81 ms | 1.03 |
| 1000 toys: fit + singles (4) | 2.6 s | 2.2 s | 0.85 |
| discrete-profiled best fit (5) | 3.4 ms | 3.4 ms | 1.00 |
| discrete-profiled scan (5) | 84 ms | 86 ms | 1.01 |
| 1000 envelope toys (5) | 1.7 s | 1.7 s | 1.01 |
| best fit (6) | 36 ms | 36 ms | 1.01 |
| 1D scans r_ggH / r_VBF (6) | 0.45 / 0.43 s | 0.45 / 0.43 s | 1.01 / 0.99 |
| 2D scan (6) | 12.9 s | 11.4 s | 0.88 |
| covariance (6) | 0.44 ms | 0.30 ms | 0.69 |
| impacts (6) | 3.8 s | 3.5 s | 0.90 |

Median ratio 0.99, geometric mean 0.98; single short tasks scatter by up to ±30% either way (run-to-run noise).
`jit` traces through the framework's classes, so the compiled programs are the hand-written ones. The
goodness-of-fit toys are the exception, and not because of the framework: on the original notebook's toys the
framework's fits take 0.59 s; its own toys (evermore's prior sampling, another random stream) include 4 on which DFP
stalls for 2000 steps (99th percentile of steps 245 against 159), and a vmapped batch runs as long as its slowest fit.

## Why the 2D scan is only about as fast as Combine

Measured (part 6: 841 points, 33 parameters, 640 bins):

| measurement | value |
|---|---|
| exact method: fits | 841 points × 9 function combinations = 7569 full fits |
| one fit, unbatched (jitted) | 1.62 ms → 7569 one after another ≈ 12.3 s |
| exact method, all fits batched (`lax.map`, batches of 128 points) | 12.6 s |
| only the combination Combine ends up using (841 fits) | **1.75 s** |
| Combine's loop in JAX (`DISCRETE_METHOD = "combine"`) | 1882 full + 5205 partial fits, **11.1 s** |
| RooFit's loop in JAX | 5417 full fits, 24.8 s |
| BFGS steps per fit | 104–290 (mean 169) |
| executed lane-steps / useful steps in the batches | 1.68 |
| native Combine | 16.3 s ≈ 19 ms per point |

1. **The exact envelope does more fits** (9 full per point). Combine's loop (`DISCRETE_PROFILING.md`) does about
   2 full + 6 small ones per point, a quarter of the full fits; with many categories the gap grows
   (∏Nₖ vs 1 + Σ(Nₖ − 1) per pass).
2. **But on a CPU fewer fits are not much faster when batched.** Combine's loop in JAX takes 11.1 s, against the
   exact envelope's 12.6 s: its fits run in stages one after the other (candidates, full fit, a confirming pass), and every
   batched stage lasts as long as its slowest lane; the exact envelope runs all 9 fits of a point in one stage.
   RooFit's loop is fully sequential (each candidate starts where the previous ended) and takes almost twice as long.
3. **On a CPU, batching buys nothing here anyway:** all 7569 fits batched take as long as one by one (12.6 s vs
   ≈ 12.3 s; XLA uses ~4 cores), and a batch waits for its slowest fit (1.7× wasted lane-steps).

So per point we are ~9× faster than Combine (1.75 s for the 841 fits of one combination), but the discrete search
costs 6–7× that on a CPU, whichever method. Ways to make it faster (not tried yet): fewer optimiser iterations
(Newton/trust-region steps with the exact AD Hessian, cheap at 33 parameters); screening combinations that are
far above the minimum everywhere (the power law: 17.5 NLL); grouping fits of similar difficulty into a batch; a
GPU, where a batch of thousands of fits really runs in parallel.

## Open items / next steps

* Decide on the everwillow change (`UPSTREAM.md`) and the paramore/everwillow candidates.
* Binned likelihood: exact bin integrals instead of the bin-centre density (iminuit's default, zfit; RooFit's
  `IntegrateBins`), keeping Combine's bin-centre convention as an option for closure tests. Measured on the part-2
  binned model: r moves by +5.8·10⁻⁴ (0.3% of σ), the goodness-of-fit q from 285.176 to 285.042 (Combine: 285.175,
  i.e. Combine uses bin centres).
* Multi-GPU timings (`pixi run -e cuda python benchmarks/bench_sharding.py` on a multi-GPU node), a data-centre GPU
  (full-rate float64), and an offset NLL for float32.
* Faster fits (Newton/trust-region), combination screening for the 2D envelope.
* Not covered: persistent compilation cache.
* Earlier session leftovers you may delete: `../combine-jax/.venv` (gitignored).
