# Discrete profiling: the exact algorithm and what Combine does

Setup: K categories; category k has its own `RooMultiPdf` (its own envelope and index) with Nₖ candidate
background functions. A *combination* c = (i₁, …, i_K) picks one function per category. Part 5: one category
with exp/poly/pow → 3 combinations. Part 6: Tag0 and Tag1, each with its own exp/poly/pow envelope
(`pdfindex_Tag0`, `pdfindex_Tag1`) → 3 × 3 = 9 combinations: (exp, exp), (exp, poly), …, (pow, pow). They are
profiled jointly because the categories share the POIs and nuisances. Each function j carries a penalty
pⱼ = 0.5 × (number of its floating parameters) (`RooMultiPdf` correction factor; Combine's count also includes
the observable, a constant offset that cancels). θ = all continuous parameters.

**What is being computed** (Dauncey et al., arXiv:1408.6865): the envelope

    NLL_env(POI) = min over c of [ min over θ of NLL(POI, θ; c) + Σₖ p(iₖ) ]

i.e. for every combination the fully profiled NLL plus its penalty, and the smallest one wins.

## Exact (the notebook's `fit_discrete_exact`)

1. Enumerate every combination: ∏ Nₖ of them (3 × 3 = 9 in part 6).
2. For each combination: full fit with everything floating (the POI fixed at the scan point when scanning) →
   NLL_c + penalty_c.
3. The envelope value is the smallest NLL_c + penalty_c; the indices are its argmin.
4. For a scan, do 1–3 independently at every point (warm starts are fine, they only change the speed).

Cost: ∏ Nₖ full fits per point. In JAX: one `vmap` over combinations (and over scan points). Fixed shape, no
data-dependent control flow, independent of the starting index.

## Combine's default (`CascadeMinimizer::iterativeMinimize`, `runShortCombinations = true`; the notebook's `fit_discrete_combine`)

1. Full fit with everything floating at the current indices → reference NLL.
2. Freeze the POIs and every floating parameter that is not a parameter of a `RooMultiPdf`. Only the envelopes'
   background shape parameters stay free (the background normalisations are not pdf parameters: frozen too).
3. Sweep: starting from the current best combination, move one index at a time through its candidates,
   refitting the free shape parameters each time: 1 + Σ(Nₖ − 1) fits. Keep the combination with the lowest
   NLL + penalty.
4. Set the indices to that best combination, unfreeze everything, do one full fit.
5. If the NLL moved by more than `--cminDiscreteMinTol` (10⁻³) since the last pass, go back to 2. At most 15 passes.

The index is never a Minuit parameter: this loop sets it, and `RooMultiPdf` evaluates only the selected pdf
plus its fixed penalty. `--cminRunAllDiscreteCombinations` switches to a fuller search (scan of the remaining
combinations after dropping functions more than 10 NLL above the best).

Cost per pass: 1 full fit + 1 + Σ(Nₖ − 1) small fits (5 for part 6), vs ∏ Nₖ full fits for the exact version.
Every candidate restarts from the same values (the snapshot of step 2), so the candidates of a pass are
independent and can be fitted in parallel; the notebook does that and replays Combine's in-order selection.

## RooFit's loop (`RooMinimizer::fitFCN`, recent ROOT; the notebook's `fit_discrete_roofit`)

Runs inside every `RooMinimizer` minimisation whenever a `RooCategory` index is a floating parameter of the NLL:

1. Sweep the "one index at a time" combinations around the current best; combinations already tried are skipped.
2. For each: set the indices, freeze the categories and the parameters disconnected from the active pdfs
   (the inactive alternatives), **full** Minuit fit of everything else, starting from where the previous
   candidate ended; record its minimum.
3. If any combination is strictly lower, sweep again around the new best; otherwise stop.
4. Set the best combination and do a final full fit.

Full candidate fits, coordinate descent over the indices. Each candidate starts where the previous one ended,
so the candidates of a pass depend on each other and the loop is sequential.

## RooFit vs Combine, side by side

| | RooFit (`RooMinimizer::fitFCN`) | Combine (`CascadeMinimizer`, default) |
|---|---|---|
| runs when | a `RooCategory` floats in the NLL (inside any `Minimize`) | the datacard declares the index `discrete` |
| candidates per pass | one index changed at a time around the best: 1 + Σ(Nₖ − 1) | the same |
| candidate fit | full fit, all continuous parameters (inactive alternatives frozen) | partial: POIs and all non-envelope parameters frozen, only envelope shape parameters float |
| candidate starting point | where the previous candidate ended | reset to the snapshot taken at the start of the pass |
| after a pass | another pass if anything improved | one full fit at the winner, another pass if the NLL moved by > 10⁻³ |
| stops | no strict improvement (never revisits a combination) | NLL change < 10⁻³, or 15 passes |
| penalty | added once when `fitTo` builds the NLL, as a constant (`RooConstVar` of `getCorrection()`): it does not follow the index during the loop, and it is 0 unless the fitted pdf *is* the `RooMultiPdf` (only `RooMultiPdf` overrides `getCorrection`) | inside Combine's NLL at every evaluation, for the active function of every category |
| cost per pass | 1 + Σ(Nₖ − 1) full fits | 1 full fit + 1 + Σ(Nₖ − 1) partial fits |

Both are the same coordinate descent over the indices; they differ in how a candidate is fitted and how the
penalty enters. Note the RooFit penalty behaviour if you use RooFit's loop directly: with `RooMultiPdf` inside an
S+B `RooAddPdf` no penalty is applied, and with a bare `RooMultiPdf` the creation-time penalty is applied to every
candidate. In Combine v11.1 with ROOT 6.40 the two loops are nested: Combine leaves the category it is
changing floating, so RooFit's loop runs inside each of Combine's candidate fits, on Combine's NLL (which
carries the correct, index-dependent penalty).

## Why the sweeps can differ from the exact envelope

* **Coordinate descent:** they stop when no *single* index change helps. With interacting categories the best
  combination may need two indices to change at once.
* **Frozen candidate fits (Combine):** the ranking in step 3 is done with the POI and nuisances fixed at the
  current combination's values. If refitting them would change which function wins, the sweep picks the
  wrong one. In part 5 at r = 0.55 this does **not** happen: the frozen polynomial candidate already beats the
  exponential (NLL + penalty 10.52 vs 11.40; a full refit gives 10.46).

What we observed with native Combine v11.1 on ROOT 6.40 (part 5): it keeps the exponential at r = 0.55 and 0.65,
where the exact envelope (and combine-jax, which implements Combine's sweep in JAX) switch to the polynomial,
0.94 lower. Its verbose log (`combine/debug055.log`) shows ROOT's `RooMinimizer` loop running *nested inside*
Combine's loop (Combine leaves the category it is changing floating); there the candidate minimisations
converge immediately (EDM ~10⁻¹⁵) and the polynomial is reported ≈ 3.0 above the exponential at every stage,
i.e. the other functions are not refitted. The exercise's documentation (an older Combine) shows the expected
switch. The exact cause is not diagnosed yet.
