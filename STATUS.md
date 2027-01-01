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
`external/` at pinned commits (hep-combine and rabbit are there too, not used yet: a Rust Combine and the W-mass
template-fit tool, for later comparisons), our only changes to them (everwillow, combine-jax) are `patches/*/*.patch`, applied by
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
* **GPU (RTX 4080 SUPER), against the same machine's Ryzen 7 7800X3D CPU:** batched work 1.7–12× faster in float64
  (2D scan 4.2 s vs 20.3 s), single fits slower (part 6: 0.28 s vs 45 ms: a lone fit's `while_loop` launches many
  small kernels; one part-6 fit takes 87 ms vs 2.1 ms). That CPU matches the M4 Max on single fits and is 2–3× slower
  on large batches (8 cores vs 14, less memory bandwidth). On one GPU, never split a batch: one batch is fastest (2D scan 2.7 s; the notebook's chunks
  of 128 points, chosen on the CPU, give 4.2 s).
* **float32:** 2.5–15× faster again on the GPU, but the NLL (a sum of 10⁴ terms, ≈ −4·10⁴) is resolved only to
  ≈ 0.01–0.03: r moves by up to 2·10⁻³ (original notebook, part 6: 0.015), scans by up to 0.19 in −2ΔlnL, and impacts
  are wrong (the ΔNLL = 0.5 crossings are not resolved). Remedy before using float32: offset the NLL (sum each event's
  log-density relative to a reference point, like RooFit's offsetting) or accumulate in float64. Also found: the
  warm-start margin off parameter bounds (1e-9 of the range) rounds onto the bound in float32; it is now
  max(1e-9, 8 ulp) of the range (float64 unchanged).
* **Tools:** `combineTool.py -M Impacts` crashes with ROOT 6.40 (fix applied by `bench_combine.py`);
  combine-jax's CLI needs Linux and the pip `higgs-combine-tool` (shim in `benchmarks/cjax_shim`).

## Performance: this notebook vs Combine, combine-jax and pyhs3

Steady-state wall time; one-off compilation in parentheses. JAX numbers: the framework notebook
(`pixi run bench-jax`, ≈ 6 min; optimistix BFGS, numerically normalised power law), 2026-12-07. Native Combine: the
conda-forge release 11.1, wall time of the exercise's command, ≈ 0.2 s of which is process start-up. combine-jax: its
fit function with its CLI's options, one call per scan point. GPU columns: another machine, an NVIDIA GeForce RTX
4080 SUPER (16 GB, consumer card: float64 at 1/64 of float32) with an AMD Ryzen 7 7800X3D CPU, JAX 0.12.1 / CUDA 13,
2026-12-14, steady state; float64 needs no code change (`pixi run -e cuda bench-jax`), float32 `JAX_ENABLE_X64=0`.
Bold: the fastest of this machine's columns. Against its own CPU (`jax_timings_cpu_ryzen.json`; native Combine there:
`combine_timings_ryzen.json`) the GPU gains 1.7–12× on batched work and loses on single fits. pyhs3: second table.

| task | native Combine | combine-jax | this notebook, CPU | GPU, float64 | GPU, float32 † |
|---|---|---|---|---|---|
| part 2 best fit (unbinned, 3 parameters) | 0.47 s | 6.0 ms (1.7 s) | **2.1 ms** (0.16 s) | 2.4 ms | 2.3 ms |
| part 2 20-point scan | 0.50 s | 90 ms | **23 ms** (0.28 s) | 8.2 ms | 1.9 ms |
| part 2 68% interval (singles) | 0.44 s | – | **22 ms** (0.33 s) | 11 ms | 8.3 ms |
| part 2 best fit, 320 bins | 0.45 s | 0.8 ms (2.3 s) | **0.15 ms** (0.21 s) | 2.1 ms | 2.4 ms |
| part 2 goodness of fit: data / 1000 toys (generate + fit) | 0.45 s / 1.70 s | – | **0.17 ms / 0.32 s** (0.26 / 0.90 s) | 2.8 ms / 50 ms | 2.8 ms / 3.4 ms |
| part 3 best fit (17 parameters) | 0.48 s | 11 ms (2.6 s) | **6.3 ms** (0.40 s) | 7.3 ms | 6.6 ms |
| part 3 20-point scan | 0.82 s | 171 ms (2.7 s) | **50 ms** (0.81 s) | 46 ms | 6.1 ms |
| part 3 impacts (16 parameters) | 21.5 s | – | **0.60 s** (1.3 s) | 0.24 s | 21 ms ‡ |
| part 4 1000 toys: fit + singles | 10.7 s | – | **2.5 s** (2.2 s) | 0.63 s | 161 ms |
| part 5 discrete-profiled best fit* | 0.47 s | 5.2 ms (15 s) | **3.6 ms** (1.6 s) | 56 ms | 40 ms |
| part 5 discrete-profiled 20-point scan | 0.56 s | 133 ms (16 s) | **103 ms** (1.5 s) | 103 ms | 40 ms |
| part 5 1000 toys with discrete profiling | 6.3 s | – | **1.8 s** (1.4 s) | 0.42 s | 59 ms |
| part 6 best fit (2 cat. × 3 pdfs, 33 par.) | 0.51 s | – | **41 ms** (3.6 s) | 0.28 s | 113 ms |
| part 6 1D scans r_ggH / r_VBF | 0.98 / 1.06 s | – | **0.51 / 0.48 s** (2.9 s) | 0.33 s / 0.33 s | 131 ms / 131 ms |
| part 6 2D scan, 29 × 29 | 16.5 s | – | **12.7 s** (5.1 s) | 4.2 s | 1.0 s |
| part 6 impacts (21 parameters, 2 POIs) | 66.6 s | – | **3.8 s** (4.3 s) | 1.8 s | 0.66 s ‡ |

The discrete-profiled rows use the exact method. By method (steady state; full + partial fits run):

| task | exact | roofit | combine | native Combine |
|---|---|---|---|---|
| best fit (5) | 3.6 ms (3) | 2.3 ms (4) | 1.9 ms (2 + 3) | 0.47 s |
| 20-point scan (5) | 103 ms (60) | 184 ms (80) | 113 ms (42 + 66) | 0.56 s |
| 1000 toys (5) | 1.8 s (3000) | 3.7 s (4000) | 2.8 s (2306 + 3918) | 6.3 s |
| best fit (6) | 41 ms (9) | 11 ms (6) | 8.6 ms (2 + 5) | 0.51 s |
| 1D scans r_ggH / r_VBF (6) | 0.51 / 0.48 s (180 / 180) | 0.70 / 0.65 s (132 / 120) | 0.35 / 0.16 s (46 + 130 / 40 + 100) | 0.98 / 1.06 s |
| 2D scan (6) | 12.7 s (7569) | 24.3 s (5417) | 11.0 s (1882 + 5205) | 16.5 s |

\* Not a command of the exercise (part 5 only scans), run with native Combine and combine-jax on the same inputs
(`bench_combine.py` step `bestfit_part5_envelope`). "–": combine-jax's own commands for singles, impacts and 2D grids
run on Asimov data only, and it has no toy generation, goodness of fit, post-fit snapshots (frozen-at-best-fit
scans) or covariance output; part 6 was not tried.

† float32 is not of closure quality: r up to 2·10⁻³ from float64, scans up to 0.05 in −2ΔlnL from Combine's
(stat-only 0.19), the 68% interval [1.3380, 1.7600] instead of [1.3373, 1.7609]. ‡ Impacts wrong in float32 (part 3,
jet energy scale: +0.116 / −0.140 instead of +0.080 / −0.083). Cause and remedy in the findings.

Single GPU, batch split into k chunks run one after the other (`CHUNKS=1,2,4,8,16 pixi run -e cuda bench-sharding`),
seconds, float64 / float32:

| chunks | 1000 toys, fit + singles | 1000 envelope toys | 2D scan, 7569 fits |
|---|---|---|---|
| 1 | 0.64 / 0.16 | 0.42 / 0.06 | 2.74 / 0.29 |
| 2 | 0.74 / 0.17 | 0.50 / 0.10 | 3.19 / 0.43 |
| 4 | 0.92 / 0.39 | 0.69 / 0.18 | 3.38 / 0.67 |
| 8 | 1.67 / 0.50 | 0.93 / 0.36 | 4.59 / 1.14 |
| 16 | 2.90 / 0.88 | 1.66 / 0.74 | 6.43 / 2.16 |

**pyhs3, every backend** (`benchmarks/bench_pyhs3.py`, 2026-12-08 for the rows on Combine's workspaces). pyhs3
compiles the NLL and its gradient with one backend per column (PyTensor C (CVM), C (fused), numba, JAX) and has no
minimiser: in those columns iminuit minimises it with its default strategy 1 (MIGRAD, one fit per scan point; MINOS
for the interval and the impacts' crossings, then a fit at each crossing). In the jaxify column pyhs3's likelihood is
converted to a JAX function and minimised this notebook's way (jit, optimistix BFGS, `vmap`; no crossing search in
pyhs3: "–"). Part-2 unbinned rows: the part-2 likelihood rebuilt from standard RooFit classes (`export_hs3.py`); the
others: Combine's own workspaces exported with PR #1297 (`export_hs3_combine.py`; that build only exports, all
native-Combine numbers are the release). Every backend reproduces Combine: r = 1.5472 / 1.5482 (binned), interval
[1.3373, 1.7610], q = 285.175; part 3: r = 1.5604, impacts as this notebook, scans within 0.005 of Combine's.

| task | PyTensor C (CVM) | PyTensor C (fused) | numba | JAX | jaxify + optimistix + vmap | this notebook |
|---|---|---|---|---|---|---|
| NLL + gradient, one call (2) | 264 µs | 272 µs | 143 µs | 168 µs | – | – |
| best fit, unbinned (2) | 12.9 ms | 13.0 ms | 6.6 ms | 8.2 ms | 6.0 ms | **2.1 ms** |
| 20-point scan (2) | 111 ms | 112 ms | 57 ms | 71 ms | 28 ms | **23 ms** |
| 68% interval, MINOS / singles (2) | 20 ms | 22 ms | **8.5 ms** | 10 ms | – | 22 ms |
| best fit, 320 bins (2) | 2.5 ms | 1.8 ms | 0.50 ms | 1.5 ms | 0.17 ms | **0.15 ms** |
| goodness of fit, data (2) | 2.6 ms | 1.7 ms | 0.50 ms | 1.6 ms | 0.19 ms | **0.17 ms** |
| best fit, 17 parameters (3) | 155 ms | 140 ms | 54 ms | 73 ms | 15 ms | **6.3 ms** |
| 20-point scan (3) | 4.4 s | 4.0 s | 1.5 s | 1.9 s | 100 ms | **50 ms** |
| stat-only scan (3) | 186 ms | 169 ms | 69 ms | 87 ms | 57 ms | **19 ms** |
| impacts, 16 parameters (3) | 33.7 s | 29.1 s | 4.8 s | 4.5 s | – | **0.60 s** |
| compile, part 2 (cold / warm cache) | 26 s / 1.0 s | 6.0 s / 0.1 s | 5.7 s / 0.9 s | 0.5 s / 0.4 s | 0.2 s | 0.16 s |
| compile, part 3 (warm cache) | 0.7 s | 4.9 s | 2.2 s | 0.5 s | 1.7 s | 0.4–1.3 s |

Not possible in pyhs3: toys of these models (goodness-of-fit toys, part 4: pyhs3 generates toys and swaps data only
for HistFactory channels and bakes the weights of binned data in), part 4's polynomial (no Chebychev), parts 5-6 (no
MultiPdf; no HS3 export of Combine's `RooMultiPdf`).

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
| exact method, all fits batched (`lax.map`, batches of 128 points) | 12.7 s |
| only the combination Combine ends up using (841 fits) | **1.75 s** |
| Combine's loop in JAX (`DISCRETE_METHOD = "combine"`) | 1882 full + 5205 partial fits, **11.0 s** |
| RooFit's loop in JAX | 5417 full fits, 24.3 s |
| BFGS steps per fit | 104–290 (mean 169) |
| executed lane-steps / useful steps in the batches | 1.68 |
| native Combine | 16.5 s ≈ 20 ms per point |

1. **The exact envelope does more fits** (9 full per point). Combine's loop (`DISCRETE_PROFILING.md`) does about
   2 full + 6 small ones per point, a quarter of the full fits; with many categories the gap grows
   (∏Nₖ vs 1 + Σ(Nₖ − 1) per pass).
2. **But on a CPU fewer fits are not much faster when batched.** Combine's loop in JAX takes 11.0 s, against the
   exact envelope's 12.7 s: its fits run in stages one after the other (candidates, full fit, a confirming pass), and every
   batched stage lasts as long as its slowest lane; the exact envelope runs all 9 fits of a point in one stage.
   RooFit's loop is fully sequential (each candidate starts where the previous ended) and takes almost twice as long.
3. **On a CPU, batching buys nothing here anyway:** all 7569 fits batched take as long as one by one (12.7 s vs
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
  (full-rate float64), and an offset NLL for float32; the framework notebook's CPU scaling was measured with 1 and 8
  devices only (2 and 4: original notebook).
* Faster fits (Newton/trust-region), combination screening for the 2D envelope.
* Not covered: persistent compilation cache.
* Earlier session leftovers you may delete: `../combine-jax/.venv` (gitignored).
