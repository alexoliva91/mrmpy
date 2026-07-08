# The mrmpy wiki

A guided, in-depth reference to **mrmpy** — a modified R-matrix forward model
for Trojan Horse Method (THM) half-off-energy-shell (HOES) cross sections,
built to be fast enough to drive an MCMC fit.

This wiki is written for **experimental nuclear astrophysicists**: it assumes
you know what a resonance, a partial width, a penetrability and an R-matrix
fit are, but it does *not* assume you have read the source code. It explains
the physics first, then the software that implements it, and finally documents
every user-facing class, function and API in detail.

If you just want to run a fit, jump to
[Installation & quick start](02-installation-and-quickstart.md). If you want to
understand *what mrmpy computes and why*, start with
[The physics](01-physics.md).

---

## How to read this wiki

The pages are ordered so that each builds on the previous one, but every page
is self-contained enough to be used as a reference.

| # | Page | What it covers |
|---|------|----------------|
| 1 | [The physics](01-physics.md) | THM, the half-off-shell cross section, the modified R-matrix formalism, the transfer form factor, coherence rules, sub-threshold levels and ANCs. The "why". |
| 2 | [Installation & quick start](02-installation-and-quickstart.md) | Installing the package, the one-file-per-reaction workflow, and your first fit in five commands. |
| 3 | [The data model](03-data-model.md) | `Pair`, `Channel`, `Level`, `Reaction` — the AZURE2-style vocabulary — and the flat parameter vector `theta`. |
| 4 | [The model engine (`MRMModel`)](04-model-engine.md) | The N-level/N-channel engine: construction, the level matrix, the cross section, formal vs. Brune parametrization, and every method. |
| 5 | [The YAML configuration](05-configuration.md) | The one-file-per-reaction schema, block by block, with every key documented. |
| 6 | [Fitting & post-processing](06-fitting-and-postprocessing.md) | `normalize`, `fit`, `plot`, `widths`; the `FitSpec` log-probability; the CLI; publication-quality labels. |
| 7 | [AZURE2 interoperability](07-azure2-interop.md) | Importing an existing AZURE2 level scheme, `parameters.out`, and an emcee posterior chain. |
| 8 | [Numerical internals](08-numerical-internals.md) | Coulomb functions, exact smearing, the Brune transform, the on-disk table cache, physical constants. |
| 9 | [API reference](09-api-reference.md) | A compact index of every public class, method and function with its signature. |

---

## What mrmpy is, in one paragraph

Ordinary R-matrix theory (as implemented by, e.g., [AZURE2](https://azure.nd.edu/))
describes an **on-shell** reaction cross section. The Trojan Horse Method
measures the same resonances **half-off-shell**, through a quasi-free
three-body reaction with a spectator particle. mrmpy implements this by
**replacing** — not multiplying — the entrance-channel penetrability of
conventional R-matrix theory with a THM transfer form factor `M_l(E)`,
evaluated at the half-off-shell entrance momentum
`p = sqrt(2 mu_in (E + binding_energy))`. Everything else — the interior
level-matrix algebra, the exit-channel penetrability, the sub-threshold
(Whittaker) continuation — is the same machinery a conventional R-matrix code
uses. Because the two codes compute *different observables*, their cross
sections do not agree even when both are correct; only the interior pieces
(pole positions, the level matrix, observed widths) are cross-checkable. See
[The physics](01-physics.md#relation-to-conventional-r-matrix) for the full
comparison.

## Why it is fast

Everything that does **not** depend on the fit parameters — Coulomb wave
functions, shift functions `S_l(E)`, penetrabilities `P_l(E)`, Bessel tables —
is precomputed once per reaction on a fixed energy grid with
arbitrary-precision (`mpmath`) arithmetic and cached on disk under
`~/.cache/mrmpy`. After that, a model evaluation is pure vectorised numpy.

| stage | typical cost |
|-------|--------------|
| first model construction (builds & caches the tables) | ~1–2 minutes |
| every later construction (loads the cache) | milliseconds |
| one forward-model call `model(theta, E)` | ~3 ms |

That is fast enough for the millions of likelihood evaluations an MCMC chain
needs.

## Where the physics comes from

The formalism implemented here is that of Mukhamedzhanov and collaborators;
the spin/channel-spin conventions and the operative cross-section formula are
taken from the THM applications literature. Full citations are in
[The physics](01-physics.md#references) and in
[`docs/SPIN_FORMALISM.md`](../SPIN_FORMALISM.md).

## Related documents in this repository

- [`README.md`](../../README.md) — the project's top-level readme.
- [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md) — the canonical architecture note this wiki expands on.
- [`docs/SPIN_FORMALISM.md`](../SPIN_FORMALISM.md) — the derivation of the spin/coherence rules, with citations.
- [`docs/BENCHMARK.md`](../BENCHMARK.md) — performance benchmarks.
- [`examples/cases/template.yaml`](../../examples/cases/template.yaml) — the commented, runnable configuration skeleton.
