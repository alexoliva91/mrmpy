# mrmpy performance benchmark

Measured performance of mrmpy as an MCMC forward model, using
[`examples/benchmark_mrmpy.py`](../examples/benchmark_mrmpy.py) on the
real-world THM reaction case the engine is validated against (see the
[README's Validation section](../README.md#validation)). The same
methodology (identical likelihood — same forward model, data,
uncertainties and parameter bounds — handed to four frequentist optimisers
and to `emcee`) applies to any reaction case you set up yourself, following
[the guide in the README](../README.md#setting-up-your-own-reaction);
these are simply the numbers we've measured so far.

**Setup**: 12th Gen Intel Core i7-1255U (WSL2, Linux 6.6), Python 3.12,
numpy 2.4.6, scipy 1.17.1, emcee 3.1.6. Wall-clock times, single process, no
multiprocessing (everything below runs serially on one core).

> `benchmark_mrmpy.py` discovers case configs automatically: with no
> `--case` flag it benchmarks every `examples/cases/*.yaml` except the
> `template` placeholder, so if you've added your own case (see
> [the guide above](../README.md#setting-up-your-own-reaction)) it's
> included with no further wiring. Use `--case <tag> [<tag> ...]` to
> benchmark specific cases only.

## 1. Forward-model cost

| | reference case |
|---|---|
| grid points | 2 200 |
| levels (free parameters) | 6 (15) |
| data points | 20 |
| table build, cold (one-off) | ~1.5 min |
| model construction, warm cache | ~10 ms |
| raw cross section on the grid | 0.86 ms |
| **full likelihood call** (smeared model at the data + chi-square) | **2.7 ms** |

The design point of mrmpy is visible here: all parameter-independent
quantities (Coulomb wave functions, shift functions, penetrabilities,
Bessel functions) are computed once with arbitrary-precision arithmetic and
cached on disk; a likelihood call afterwards is pure vectorised numpy.
Without that split, every likelihood evaluation would have to re-evaluate
the `mpmath` functions on the grid — roughly the cold-build time — so the
effective speedup per call is a factor of about **33,000** for this case
(~90 s → 2.7 ms). This is what turns an MCMC fit from "months" into
"minutes".

The likelihood cost scales with the grid size: a coarser grid (away from
sub-keV resonance structures) cuts the cost proportionally.

## 2. Fitting the same likelihood: frequentist vs. MCMC

Methods (scipy defaults unless noted):

* **TRF** — `scipy.optimize.least_squares`, Trust Region Reflective,
  bounded, numerical Jacobian; run both from the notebook's hand-tuned
  starting values and from a 10%-perturbed start.
* **Nelder–Mead** — derivative-free simplex, bounded, capped at 3 000
  evaluations.
* **Differential evolution** — global, bounded, needs *no* starting point
  (popsize 8, up to 30 generations, L-BFGS-B polish).
* **emcee** — affine-invariant ensemble sampler on the same
  log-probability, with uniform priors equal to the parameter bounds.

Best chi-square reached, likelihood calls, and wall time:

| method | chi2 / calls / time |
|---|---|
| (starting value) | 76.5 |
| TRF (notebook start) | **10.49** / 2.1k calls / 6.0 s |
| TRF (10%-perturbed start) | 11.09 / 5.7k calls / 16 s |
| Nelder–Mead (capped) | 10.63 / 3.0k calls / 8.5 s |
| differential evolution | 11.18 / 4.8k calls / 15 s |
| emcee (best of chain)\* | 12.26 / 32k calls / 42 s |

\* emcee is a sampler, not an optimiser — its "best chi2" is the best point
its (deliberately short) benchmark chain visited, quoted only for context.

Observations:

* **A gradient-based least-squares fit is the cheapest route to the
  chi-square minimum** here — a few seconds. Essentially all of its cost is
  the numerical Jacobian (`ndim + 1` likelihood calls per iteration);
  analytic or parallel Jacobians would cut it further.
* The two TRF rows show that **the starting point matters**: a
  10%-perturbed start reaches a nearby but distinct optimum (11.09 vs.
  10.49). Differential evolution needs no starting point and is a useful
  global cross-check when in doubt, at a few times the TRF cost.
* Nelder–Mead is not particularly competitive in this many dimensions
  (15 free parameters here).
* The optimisers substantially improved on the hand-tuned notebook starting
  point (chi2 76.5 → 10.5), confirming the intended workflow: the original
  Mathematica notebook fixed parameters by eye, and mrmpy makes them
  fittable by an optimiser or sampler instead.

### emcee sampling throughput

| | reference case |
|---|---|
| walkers × steps | 32 × 1 000 |
| wall time | 42 s |
| acceptance fraction | 0.07 |
| integrated autocorrelation time (est.) | ~125 |
| effective samples / second | 6.1 |
| **time to ESS ≈ 1 000 posterior** | **~3 min** |

**This chain is deliberately short**: it's sized to measure sampler
*throughput* (cost per step, per likelihood call), not to do inference —
which is also why the autocorrelation time here is a rough estimate and the
ESS/s figure conservative. The complete, run-to-convergence MCMC result —
with the real end-to-end wall time, full corner plot and posterior
cross-section ensemble — is produced by `mrmpy fit` (Section 4 below).
emcee parallelises trivially over walkers (`pool=`), so on an N-core
machine the sampling wall time divides by close to N.

## 3. Uncertainties: parabolic errors vs. posterior

The standard frequentist 1-sigma errors come from the Gauss–Newton
covariance `(J^T J)^-1` at the chi-square minimum. In our experience across
fitted THM cases, this covariance is well-behaved for parameters where the
likelihood is genuinely close to parabolic — the resonance energies — but
explodes by several orders of magnitude for the reduced-width amplitudes
and the overall normalization. This is a *sloppy-model* symptom: there are
near-degenerate combinations of parameters (overall scale vs. widths,
reduced-width amplitude sign ambiguities, entrance/exit width trade-offs at
fixed observed width) that leave the cross section almost unchanged, making
the Hessian nearly singular in those directions. Frequentist remedies
(profile likelihoods, MINOS) cost roughly a full re-minimisation per
parameter per side — of the same order as an entire MCMC run — and still
don't return parameter correlations. The posterior, with the physical
bounds acting as priors, gives finite, asymmetric, correlated uncertainties
directly; this — not raw speed — is the practical argument for the
Bayesian fit over a covariance-matrix error estimate.

## 4. Production runs: zero → complete posterior

`mrmpy fit <case>.yaml` runs a case from zero to a finished MCMC result
and times every stage:

1. **optimize** — bounded least squares (TRF) from the values declared in
   the config finds the chi-square minimum, quoted as the frequentist
   reference. The walkers then start at those values plus a per-parameter
   Gaussian scatter (the per-parameter `scatter:` in the config, or its
   defaults). If a chain doesn't converge from there (autocorrelation time
   keeps growing with chain length), rerun with `--init trf` to centre the
   starting ball on the TRF minimum instead of the declared values, or
   `--init de` for a differential-evolution global search over the prior
   box followed by a TRF polish — the recommended mode when no trustworthy
   starting point exists yet.
2. **sample** — `emcee` (default `StretchMove`; `--moves de|mix` to
   experiment with others) with a multiprocessing pool over the walkers and
   an HDF5 backend (`<outdir>/chain_<case>_prod.h5`) that stores every
   accepted sample, advanced with `thin_by` (default 10) until tau × 10 is
   below the number of stored iterations and tau is stable to 1% between
   checks.
3. **plots** — the full corner plot of all free parameters
   (`<outdir>/figures/<case>_corner.png`) and the posterior HOES
   cross-section band (`<outdir>/figures/<case>_ensemble.png`): the model
   curve is evaluated, in parallel, for every retained posterior sample,
   the pointwise 2.5th/50th/97.5th percentiles are taken, and the plot
   shows the median as the best-fit curve with the 95% credible band as a
   shaded region, THM data points overlaid. The quantiles are also written
   to `<outdir>/quantiles_<case>.dat` for custom re-plotting;
   `--plot-only --outdir <previous run>` redoes this stage from a saved
   chain without resampling.

Each run writes into a fresh output directory (`<case>_<n>` under the
current directory, or `--outdir`); all timings and convergence
diagnostics land in `<outdir>/results.json`.

## 5. Reproducing these numbers

Set up your reaction case first (see
[the README guide](../README.md#setting-up-your-own-reaction)); then:

```bash
git clone <this-repo-url> mrmpy && cd mrmpy
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[mcmc]"

# one-off Coulomb-table cache build for your case (cold: minutes of
# single-core mpmath, stored in ~/.cache/mrmpy)
python examples/build_cache.py --case <your_case>

# quick smoke test of the install -- fast now that the cache is warm
mrmpy fit examples/cases/<your_case>.yaml --quick

# full zero-to-posterior production run (chain, corner plot, posterior
# band); --procs defaults to the machine's core count
mrmpy fit examples/cases/<your_case>.yaml --procs 4

# the synthetic component benchmark of this document
python examples/benchmark_mrmpy.py --case <your_case>
```

Notes:

* if the run ends with `STEP CAP REACHED`, rerun with a larger
  `--max-steps`;
* `--walkers` (default `4 x ndim`) can be raised on wide machines — more
  walkers means more effective samples per step and better pool
  utilisation;
* the full chain (every stored sample, all walkers, with log
  probabilities) is kept in `<outdir>/chain_<case>_prod.h5` (an `emcee`
  `HDFBackend`) for further post-processing, e.g. evaluating
  `model.observed_widths(...)` / `model.anc2(...)` over the posterior.

## 6. Bottom line

* One likelihood call: **2.7 ms** for this case; the `mpmath`/numpy split
  buys a factor of roughly 33,000 per call over a naive implementation,
  after a one-off table build of ~1.5 minutes (disk-cached, so paid once
  per pair/grid combination, not once per run).
* Point estimate (bounded least squares): seconds to reach the chi-square
  minimum; cross-check with differential evolution when no good starting
  point exists, and don't trust a single local optimisation result without
  a second start or a global search — local minima are a real risk in
  these fits.
* Full posterior with `emcee`: minutes when parallelised over walkers, and
  the only method here that produces usable, correlated uncertainties for
  the reduced widths (see Section 3).
* The production workflow implemented by `mrmpy fit`: TRF
  (or differential evolution → TRF, when no good start exists) → `emcee`
  initialised in a tight ball around the minimum, sampled well past the
  point where the chain length exceeds 10x the estimated autocorrelation
  time.
