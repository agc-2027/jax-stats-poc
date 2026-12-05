# jax-stats-poc: Combine's parametric-fit exercise in JAX

A proof of concept that the CMS Combine
[parametric-model exercise](https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/v11.1.0/tutorial2023/parametric_exercise/)
(H→γγ: model building, fits and intervals, systematics and impacts, toys and bias studies,
**discrete profiling** with `RooMultiPdf`, and a two-category multi-signal model with 1D/2D scans)
can be done entirely in JAX on top of [evermore](../evermore), [paramore](../paramore) and
[everwillow](../everwillow), with every fit a pure, jittable function and every batch of fits a `vmap`.

* `parametric_exercise.py` / `.ipynb` (jupytext pair, the `.py` is the source): the exercise, with
  everything not provided by the `ever*` packages implemented in section 0 and native Combine results overlaid.
* `benchmarks/`: scripts that build the exercise's RooFit workspaces, run native Combine, combine-jax,
  pyhs3 and this implementation, and write `results/*.json`.
* `UPSTREAM.md`: the one change made to everwillow (and why), and upstream candidates found on the way.
* `STATUS.md`: what was done, status per part, findings, the full performance comparison, open items.
* `DISCRETE_PROFILING.md`: the exact discrete-profiling algorithm, Combine's and ROOT's versions.

The notebook uses the sibling checkouts of evermore (`main`), paramore (`master`) and everwillow (`main` with
`patches/everwillow-flat-parameter-vector.patch` applied; without it compilation is quadratic in the number of
parameters and the larger fits do not compile in reasonable time).

## Environments (pixi)

| environment | contents | used for |
|---|---|---|
| `default` | JAX, flax, optimistix, `ever*` (editable from `../`), scikit-hep, Jupyter | the notebook |
| `combine` | conda-forge `cms-combine` 11.1 (ROOT 6.40) + combine-jax (editable from `../combine-jax`) | references and timings |
| `hs3` | default + pyhs3 (editable from `../pyhs3`, with numba / JAX backends) | pyhs3 comparison |
| `cuda` | default with `jax[cuda13]` (linux-64, CUDA-13 driver) | GPU runs |

```bash
pixi run fetch-data      # inputs of the exercise -> data/
pixi run lab             # open parametric_exercise.ipynb
pixi run execute         # re-run the notebook and store its outputs
```

## Reproducing the comparison

```bash
mkdir -p combine && cd combine && pixi run -e combine python ../benchmarks/build_workspaces.py && cd ..
pixi run -e combine python benchmarks/bench_combine.py     # native Combine, all parts (+ timings)
pixi run python benchmarks/extract_reference.py            # -> results/combine_reference.json (overlaid in the notebook)
PYTHONPATH=benchmarks/cjax_shim pixi run -e combine python benchmarks/bench_combine_jax.py
pixi run bench-jax                                         # this implementation (CPU; `-e cuda` for GPU)
pixi run -e combine python benchmarks/export_hs3.py && pixi run -e hs3 bench-pyhs3
pixi run python benchmarks/bench_sharding.py 8             # multi-device (8 forced host devices)
```
