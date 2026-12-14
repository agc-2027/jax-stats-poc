# Changes made to the `ever*` packages, and upstream candidates

## Changed (as patches on the pinned submodules, `patches/`)

### everwillow — `src/everwillow/_src/inference/fitting.py` (+ `tests/inference/test_fitting.py`)

Patch (against everwillow `main` @ ae7ceb8, the pinned submodule `external/everwillow`):
`patches/everwillow/0001-fit-flat-parameter-vector.patch`, applied by `pixi run patch`
(standalone: `git -C <everwillow checkout> apply patches/everwillow/0001-fit-flat-parameter-vector.patch`).

**Ravel the free parameters into one vector before `optx.minimise`.** `ew.fit` used to pass the
free-parameter `State` (one scalar leaf per parameter) to optimistix. Quasi-Newton solvers keep their
inverse Hessian with the structure of `y × y`, i.e. an n × n pytree-of-pytrees with n² scalar leaves,
so the traced program and XLA compile time grow quadratically with the number of parameters:

| model | parameters | compile before | compile after | result |
|---|---|---|---|---|
| part 4 (poly background) | 20 | 12.2 s | 0.50 s | bit-identical |
| part 4 toy study (1000 × fit + singles, vmapped) | 20 | stopped after 30 min | 2.1 s | — |

The change: `ravel_pytree(free_state)` → the optimiser works on a flat vector, `_WrappedNLL.unravel`
maps it back (static field), the solution is unravelled before reconstructing the full state, and `ifit`
callbacks still receive the free `State`. Side effect: with *all* parameters fixed `ew.fit` now returns
the fixed state and its NLL instead of raising optimistix's `IndexError` (test updated). Three
argument-forwarding tests that mocked `optx.minimise` now return a flat vector. Test suite: 426 passed,
1 failed (`TestQ0::test_ignores_poi_test`, which also fails without this change under JAX 0.12: the test
uses `.flat` on a `jax.Array`).

## Upstream candidates (implemented in the notebook, not in the packages)

### everwillow
* **Fixing parameters as data.** `fixed=` partitions the `State`, so the *set* of fixed parameters is
  part of the compiled program: every scan/stat-only/impact configuration recompiles and one cannot `vmap`
  over which parameter is fixed. The notebook's `Likelihood` passes a boolean mask and values as data
  (masked parameters are substituted inside the NLL; their gradient is zero). One compiled fit then serves
  fits, scans, frozen-group scans and impacts, and impacts are a single `vmap` over parameters.
* **Warm starts at a bound.** `MinuitTransform.wrap` maps ℝ onto the *closed* interval, so a fitted value
  can round onto a bound; re-using it as a starting point fails in `unwrap` (`eqx.error_if`, which also
  kills a whole vmapped batch). The notebook clips starting values into the open interval, by max(1e-9, 8 ulp) of
  the range: a fixed 1e-9 rounds back onto the bound in float32 (the GPU float32 run crashed on it).
* Discrete profiling as library functions with one signature: `fit_discrete_exact` / `_roofit` / `_combine`
  (jittable and vmappable); in the framework notebook `Likelihood.fit` calls them whenever the model has envelopes
  and the data carry no index, so scans, intervals, impacts and toy fits are discrete-profiled with no extra code.
* **MIGRAD's update.** optimistix's `DFP` is plain DFP; MIGRAD (Minuit2's `DavidonErrorUpdator`) switches to the
  BFGS update whenever δᵀγ > γᵀVγ. Plain DFP stalls on some fits that BFGS converges in ≈ 60 steps (4 of 1000
  goodness-of-fit toys here). A solver with MIGRAD's switch would belong in optimistix or everwillow.
* `Likelihood.crossings` / `singles` / `impacts`: profile-likelihood intervals (both crossings at once) and
  Combine-style impacts (one `vmap` over the parameters, via `fix_selected`) are generic
  and fully vectorised; they would fit next to `everwillow.uncertainty`.
* Test incompatibility with JAX 0.12 noted above.

### paramore
* `Exponential.integrate` analytically (it falls back to `quadgk`), with a safe `λ → 0` limit.
* New pdfs: `Chebychev` (RooChebychev, analytic integral, sub-range normalisation), `MultiPdf`
  (RooMultiPdf with traced index and Combine's penalty), `GenericPdf` (RooGenericPdf: any expression).
* Numerical normalisation: `BasePDF.integrate` uses quadax's `quadgk`, which is ≈ 20× slower than RooFit's
  Romberg (`RooIntegrator1D`) per call and ≈ 500× under `vmap`, and compiles in ≈ 3 s. The notebook's `romberg`
  reproduces RooFit's integrals bit for bit, jits and vmaps (`lax.while_loop`, fixed 8-point chunks) and is
  differentiable through a `custom_jvp`; it would make a better default (or an `integrator=` option).
* `create_extended_nll`: support event weights / binned data (`Σ w log f`, `Σw`) and drop the `+1e-8`
  inside the log (it biases the NLL by O(N·10⁻⁸/f)).
* The patch of `evm.BaseParameter.__init__` in `paramore/__init__.py` (bounds stored as floats) is a
  workaround for evermore storing bounds as arrays in pytree metadata; better fixed in evermore.
* Documentation pitfall: data read from ROOT are float32; with weakly-typed parameter values JAX then
  evaluates the pdfs in float32 (we saw −∞ log-densities). Cast data to float64.

### evermore
* Nothing needed changing; `scale_log_asymmetric` reproduces Combine's `ProcessNormalization`
  interpolation exactly and `Compose` handled 12 lnN modifiers per process; `evm.sample.sample_from_priors` draws
  the toys' nuisances in the framework notebook.

### The merged package
* The framework notebook's model layer: `Observable`, `Model` = `Channel`s of `Process`es (a shape and a `Rate`:
  nominal × POI or normalisation × lnN), `Envelope` (RooMultiPdf); the NLL, Asimov data (`expected`), toys and the
  saturated model derive from it for any number of channels. Nothing of it exists in the three packages; it costs
  no speed (the compiled programs are the hand-written ones).

## Found in other tools (for reference)
* **Combine v11.1**: `combineTool.py -M Impacts` fails with ROOT 6.40's PyROOT
  (`tool_base/utils.py`: `pdf != None` on a C++ nullptr now raises); patched locally in the pixi env.
  The default discrete-profiling search misses the envelope minimum at the low-r edge of the part 5 scan
  and keeps the starting function in 97% of exponential-truth toys (see notebook part 5). Not caused by its
  frozen candidate fits (they prefer the polynomial too); its log shows ROOT's `RooMinimizer` discrete loop
  nested inside Combine's, comparing the functions without refitting them (`DISCRETE_PROFILING.md`).
* **combine-jax**: the CLI assumes Linux (`os.sched_getaffinity`, `/proc/self/status`) and the pip
  `higgs-combine-tool` package (`cms_combine`); the benchmarks use a small shim (`benchmarks/cjax_shim`)
  and drive its Python API.
* **HS3 export**: released Combine cannot export its classes (`ProcessNormalization`: "no export keys"), ROOT 6.40
  writes `"type": "generic"` where pyhs3 expects `"generic_function"`, and the exported analysis has no
  `init` parameter point (pyhs3 needs `parameter_set="default_values"`).
* **Combine PR #1297** (HS3 support, draft, @ `a14c27e6`), used only to export (`benchmarks/export_hs3_combine.py`):
  * it needs ROOT >= 6.40 (`RooJSONFactoryWSTool::testValidName`, `JSONNode::is_null`, string-keyed
    `registerExporter`, `RooRealVar::enableSilentClipping`); with the branch's pinned ROOT 6.34 it does not compile.
    With ROOT 6.40 the branch's pixi environment also needs `libboost-devel` instead of `boost-cpp` (1.85 wants an
    older ICU), TBB unpinned and, on macOS, conda's `clangxx_osx-arm64` 20 (otherwise CMake picks a bare `clang++`
    that does not match the linker or the libc++ 20 headers);
  * the `ProcessNormalization` exporter writes `logAsymmKappa` as the names `["first", "second", ...]`:
    `RooAbsCollection::add(RooArgList)` flattens the pairs of temporary `RooRealVar`s and `fillSeq` writes names. It
    should write the numbers (`[[logKappaLo, logKappaHi], ...]`);
  * its type key is `CMS::ProcessNormalization`, pyhs3's is `CMS::process_normalization`;
  * free parameters (background shape and yield, which Combine finds at run time) are in no analysis domain, which
    HS3 (and pyhs3's validation) requires;
  * `RooMultiPdf` has no serialiser (parts 5-6), and ROOT 6.40 ships its own `RooMultiPdf`, which clashes with
    Combine's in the class table (a warning at load).
* **pyhs3** (@ `ba9d654`):
  * asymmetric lnN (`CMS::process_normalization`): pyhs3 smooths over |θ| < 1 with h(θ), Combine's `logKappaForX`
    over |θ| < 0.5 with h(2θ) (`h(x) = (3x⁵ − 10x³ + 15x)/8`): the same for |θ| ≥ 1 and at 0, different in between
    (at θ = 0.5 the factor of the kappa sum is 0.40 instead of 0.5);
  * a continuous pdf on binned data is refused, since HS3 does not say whether bins are evaluated at the centres
    or integrated (hep-statistics-serialization-standard #93); the workaround its error suggests (weighted bin
    centres) is Combine's and RooFit's convention;
  * toys and swapping data (`sample_data`, `compile_nll(data_inputs=True)`) only for HistFactory channels, and
    data weights are baked in (also in `jaxify`), so toy studies of parametric models need a rebuild per toy;
  * no Chebychev (`chebychev_dist`, which ROOT exports) and no MultiPdf.
