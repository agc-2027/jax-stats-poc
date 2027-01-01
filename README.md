# jax-stats-poc: Combine's parametric-fit exercise in JAX

A proof of concept that the CMS Combine
[parametric-model exercise](https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/v11.1.0/tutorial2023/parametric_exercise/)
(H→γγ: model building, fits and intervals, goodness of fit, systematics and impacts, toys and bias studies,
**discrete profiling** with `RooMultiPdf`, and a two-category multi-signal model with 1D/2D scans and impacts)
can be done entirely in JAX on top of evermore, paramore and everwillow, with every fit a pure, jittable function and
every batch of fits a `vmap`.

* `parametric_exercise.py` / `.ipynb` (jupytext pair, the `.py` is the source): the exercise written the way a
  framework would be. Section 0 is generic library code: a `Model` of channels and processes (shapes, rates with
  POIs and lnN, envelopes for discrete profiling) from which the likelihood, Asimov data, toys and the saturated
  model derive, and a `Likelihood` with fits, scans, intervals, impacts, covariances, goodness of fit and discrete
  profiling. The exercise only declares models and calls methods. Native Combine results are overlaid.
* `parametric_exercise_original.py` / `.ipynb`: the pre-framework version (same results), with its own benchmarks
  (`results/*_original.json`).
* `benchmarks/`: scripts that build the exercise's RooFit workspaces, run native Combine, combine-jax,
  pyhs3 and this implementation, and write `results/*.json`.
* `external/`: the dependencies as git submodules at pinned commits, `patches/<name>/*.patch`: our changes to
  them (applied by `pixi run patch`, which every task runs first).
* `UPSTREAM.md`: the one change made to everwillow (and why), and upstream candidates found on the way.
* `STATUS.md`: what was done, status per part, findings, the full performance comparison, open items.
* `DISCRETE_PROFILING.md`: the exact discrete-profiling algorithm, Combine's and ROOT's versions.

## Setup

The repository is self-contained: dependencies are submodules, the exercise inputs are downloaded from Combine's
`v11.1.0` tag.

```bash
git clone --recurse-submodules https://github.com/agc-2027/jax-stats-poc.git
cd jax-stats-poc                                   # (existing clone without submodules: git submodule update --init)
pixi run execute                                   # applies the patches, fetches the data, runs the notebook
```

| submodule | upstream | pinned | patches |
|---|---|---|---|
| `external/evermore` | pfackeldey/evermore | `2bae283` (`main`) | – |
| `external/paramore` | maxgalli/paramore | `5aea803` (`master`) | – |
| `external/everwillow` | MoAly98/everwillow | `ae7ceb8` (`main`) | `0001-fit-flat-parameter-vector.patch`: without it compilation is quadratic in the number of parameters and the larger fits do not compile in reasonable time |
| `external/pyhs3` | scipp-atlas/pyhs3 | `246b489` (`main`, after 0.6.1) | – |
| `external/combine-jax` | DickyChant/combine-jax | `2a7d791` (`main`) | `0001-cuda13-plugin-version.patch`: its GPU report looks up the version of JAX's CUDA 12 plugin; we install CUDA 13 |
| `external/hep-combine` | derekgrove/hep-combine | `0a2b5b6` (`main`, 2.4.0) | – (Rust Combine, `bench-hep-combine`) |
| `external/rabbit` | WMass/rabbit | `cc42af6` (`main`) | – (not used yet: reference for trust-region fits with exact Hessian-vector products; template fits only) |

## Environments (pixi)

| environment | contents | used for |
|---|---|---|
| `default` | JAX, flax, optimistix, evermore/paramore/everwillow (editable, `external/`), scikit-hep, Jupyter | the notebook |
| `combine` | conda-forge `cms-combine` 11.1 (ROOT 6.40) + combine-jax (editable, `external/`) | references and timings |
| `hs3` | default + pyhs3 (editable, `external/`, with numba / JAX backends) | pyhs3 comparison |
| `cuda` | default with `jax[cuda13]` (linux-64, CUDA-13 driver) | GPU runs (measured on an RTX 4080 SUPER) |
| `hs3-cuda` | `hs3` with `jax[cuda13]` (linux-64) | pyhs3's JAX routes on the GPU |
| `combine-cuda` | `combine` with `jax[cuda13]` (linux-64) | combine-jax on the GPU |
| `hep-combine` | default + Rust | hep-combine (built from `external/`) on Combine's workspaces |
| `root` | default + ROOT 6.42 | the part-2 HS3 export (ROOT 6.42 writes HS3 v0.3, which pyhs3 >= 0.6 requires) |

```bash
pixi run lab             # open parametric_exercise.ipynb
pixi run execute         # re-run the notebook and store its outputs
pixi run execute-original                  # the same for parametric_exercise_original.ipynb
DISCRETE_METHOD=combine pixi run execute   # parts 5-6 with Combine's discrete-profiling loop (or roofit)
```

## Reproducing the comparison

```bash
pixi run -e combine bench-combine        # builds the workspaces into combine/, runs native Combine (+ timings)
pixi run extract-reference               # -> results/combine_reference.json (overlaid in the notebook)
pixi run -e combine roofit-integrals     # -> results/roofit_integrals.json (numerical-integration reference)
pixi run -e combine bench-combine-jax    # combine-jax on the same workspaces: the compiled fits alone (parts 2-5)
pixi run -e combine bench-combine-jax-cli                     # its command line, every step it supports (parts 2-6)
pixi run -e combine-cuda bench-combine-jax-cli --backend gpu  # the same on the GPU (`--list` prints the commands)
pixi run -e hep-combine bench-hep-combine                     # hep-combine on the same workspaces (after bench-combine)
pixi run bench-jax                       # this notebook, all tasks and the 3 discrete methods (≈ 6 min; `-e cuda` for GPU)
NOTEBOOK=parametric_exercise_original pixi run bench-jax   # the pre-framework notebook (-> *_original.json, ≈ 4 min)
pixi run -e cuda bench-jax               # GPU, float64 (-> results/jax_timings_gpu.json, ≈ 7 min)
JAX_ENABLE_X64=0 pixi run -e cuda bench-jax                 # GPU, float32 (-> *_fp32.json; not closure-quality)
CHUNKS=1,2,4,8,16 pixi run -e cuda bench-sharding           # one GPU, batches split into chunks (-> splitting_gpu*.json)
MACHINE=ryzen pixi run bench-jax         # tag the results with the machine (-> *_ryzen.json; also for bench-combine)
pixi run -e root export-hs3 && pixi run -e hs3 bench-pyhs3   # pyhs3, every backend
pixi run -e hs3 bench-pyhs3 parts        # only the tasks on Combine's own workspaces (results/hs3/, ≈ 3.5 min), merged in
PYHS3_BACKENDS=jax MACHINE=ryzen pixi run -e hs3 bench-pyhs3        # pyhs3's JAX routes only, CPU (-> pyhs3_timings_cpu_ryzen.json)
PYHS3_BACKENDS=jax MACHINE=ryzen pixi run -e hs3-cuda bench-pyhs3   # the same on the GPU (-> pyhs3_timings_gpu_ryzen.json)
pixi run bench-sharding 8                # occasional: multi-device (8 forced host devices, ≈ 3 min per count)
```

`export-hs3` rebuilds the part-2 likelihood from standard RooFit classes, since released Combine cannot export its
workspaces to HS3. `results/hs3/` holds Combine's own workspaces of parts 2-4 in HS3, exported with a build of Combine
[PR #1297](https://github.com/cms-analysis/HiggsAnalysis-CombinedLimit/pull/1297) (it needs ROOT 6.40; build notes in
`benchmarks/export_hs3_combine.py`), used only for this export. ROOT 6.40 writes HS3 v0.2 and pyhs3 >= 0.6 reads only
v0.3, so the script upgrades its output (`benchmarks/hs3_v03.py`, also runnable on existing files):

```bash
pixi run --manifest-path <PR-1297 clone>/pixi.toml python benchmarks/export_hs3_combine.py
```
