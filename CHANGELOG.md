# Changelog

Notable changes to mrmpy, by version.

## 0.5.0 — 2026-07

- **Partial-width posterior PDFs**: `mrmpy widths case.yaml --outdir
  <run>` (or `mrmpy fit --widths`, or `mrmpy.compute_widths(...)`)
  derives the observed-partial-width posteriors by transforming every
  retained chain sample through the Thomas-corrected width formula —
  the statistically exact procedure; plugging parameter summaries into
  the formula does not commute with mean/mode/credible intervals.
  Outputs: a summary table, the full posterior samples of every channel
  and resonance energy (`.npz`), and a corner plot over the resonance
  energies and derived widths (same column layout as the
  sampled-parameter corner). Channels bound
  for every sample are reported as squared ANCs; threshold-straddling
  channels are flagged and left unsummarized; formal-parametrization
  samples are converted to physical (Brune) parameters first. `--exact`
  switches to the arbitrary-precision primitives per sample.
- **AZURE2 import, split into three explicit verbs** (breaking change:
  replaces the single, overloaded `mrmpy import-azure2 config.yaml
  parameters.out [--azr FILE]` command with one verb per AZURE2
  artifact):
  - `mrmpy import-azure2 project.azr [-o case.yaml] [--force]` (API:
    `mrmpy.import_azure2_project`) builds/refreshes a case YAML's
    `pairs:`, `levels:` (`J^pi`/energy only) and
    `reaction.entrance`/`exit` from the AZURE2 project file. Missing
    target -> a new scaffold (levels fully populated, zero fixed
    placeholder widths with `l: 0` pending the next step). Existing
    target -> a surgical refresh (CLI prompts, or `--force`): matched
    levels keep their `widths:` verbatim; unmatched-new levels get
    placeholder widths; dropped levels are reported; every other
    section is untouched.
  - `mrmpy update-par-azr2out parameters.out case.yaml [--tol]
    [--prior-frac] [--prior-floor]` (API:
    `mrmpy.update_config_from_azure2`, **argument order flipped** to
    `(parameters, config, ...)`) transcribes AZURE2's physical (Brune)
    level energies and per-channel reduced-width amplitudes (`g_int`)
    into an **existing** case YAML's matching levels, editing only the
    affected numeric literals so all comments and formatting survive.
    Levels matched by `J^pi`+energy, channels by `l`/`s` then
    declaration order; anything unmatched on either side is reported
    rather than guessed; a matched level with no `widths:` yet has one
    inserted. `normal` prior means move to the new values (`uniform`
    bounds shift by the same delta, preserving the range width), and
    `--prior-frac`/`--prior-floor` optionally rescale/re-derive the
    width priors' widths (an already-existing energy prior's width is
    only ever re-centred by this, never rescaled). A width or energy
    transcribed with **no prior at all yet** (e.g. everything straight
    out of an `import-azure2` scaffold, which starts fixed by design)
    now gets a brand-new default Gaussian prior — a width gets `{normal:
    [g_int, sigma]}`, `sigma = |g_int| * prior_frac + prior_floor`
    (`prior_frac` defaults to `0.5`); a level energy gets a deliberately
    **narrow** `{normal: [E_level, sigma]}`, `sigma` defaulting to
    `--tol` unless `--energy-prior-sigma` is given — fixing a bug where
    such parameters silently stayed fixed/unfittable forever after
    `import-azure2` + `update-par-azr2out`.
  - `mrmpy update-par-azr2mcmc chain.h5 case.yaml [--azr] [--parameters]
    [--labels]` (API: `mrmpy.update_config_from_mcmc_chain`) copies an
    AZURE2+emcee posterior chain's per-column marginal mean/std into the
    matching parameter's `prior: {normal: [mean, std]}`; `n_*`/`TT_*`
    (normalization/target-integration) columns are skipped and
    reported. The `.h5` carries no column labels itself -- its columns
    are the fit's floated variables, level by level in the same order
    the levels appear in the `.azr` that produced the chain (not
    re-sorted by `J^pi`/energy or anything else -- reading a chain
    always requires that same `.azr`, so its on-disk order is the
    authoritative one AZURE2 itself used), each level's energy (if
    floated) then its partial widths in `.azr` row order (each, if
    floated); `--azr` (`--parameters` too, to disambiguate `l`/`s`)
    reconstructs labels in that order automatically, or give them
    explicitly with `--labels`.
    The reconstructed labels are mrmpy's own scheme, not AZURE2's native
    label strings (not cross-checked against a real AZURE2 label file);
    the command always checks the reconstructed count against the
    chain's and raises rather than silently misaligning columns.
- **`mrmpy plot`**: plot/table regeneration from a saved chain promoted
  to a dedicated subcommand and API (`mrmpy.replot`); `mrmpy fit
  --plot-only` remains as an alias.
- Corner-plot axes are padded past the sample extent, so a posterior
  piled against a prior bound or likelihood boundary is no longer
  visually chopped by the panel edge.
- **Publication (LaTeX) plot labels**: `--labels tex` (or `fit:
  {labels: tex}`) relabels the corner plots with standard R-matrix
  notation — lower-case `gamma` for the sampled reduced-width
  amplitudes, upper-case `Gamma`/`C^2` for the derived partial
  widths/ANCs, `E` for resonance energies, `N` for normalizations. The
  width subscripts read *channel, level*: the emitting particle (with
  the orbital `l` appended only when a level couples to that pair
  through more than one partial wave), then the level as `J^pi` with a
  1-based per-`J^pi` index so several same-`J^pi` levels stay distinct.
  Per-pair, per-level and per-reaction `tex:` tokens in the YAML
  customize the particle symbols (e.g. `\alpha`), level tags and
  dataset labels; everything is plain matplotlib mathtext, so no LaTeX
  install is needed. The default (`plain`) keeps the greppable
  parameter names.

## 0.4.0 — 2026-07

The fit workflow moved into the package: a reaction analysis is now one
YAML config file driven by the `mrmpy` command.

- **YAML config layer**: `mrmpy.load_config()` builds a ready-to-run
  `FitSpec` from a single schema-validated config (pairs, levels with
  in-place priors, reactions, grid segments, data inline or from a CSV
  next to the config). Typos, undeclared pairs, unknown priors and
  duplicate keys are rejected with the offending name.
- **`mrmpy` console command**: `mrmpy fit case.yaml` runs the whole
  pipeline (bounded least-squares reference fit, optional
  differential-evolution global search, emcee sampling to a
  tau-based convergence criterion, corner plot, parameter table and
  posterior cross-section band), writing each run into a fresh output
  directory; `mrmpy normalize case.yaml` performs the THM normalization
  anchoring against a literature reference resonance. Both are also
  available from Python (`mrmpy.run_fit`, `mrmpy.anchor_normalization`).
- **Multi-window smearing**: `Reaction.smear_limits` accepts a list of
  integration windows, summed — non-standard convolutions (e.g. split
  around an excluded grid point) are now purely declarative.
- **Robustness**: strictly-increasing-grid validation; below-threshold
  exit-channel flux clipped to zero instead of NaN; undefined
  half-off-shell momenta rejected at construction; atomic on-disk table
  cache writes with corrupt-cache recovery; version single-sourced from
  the package.
- The old per-case Python modules and driver scripts are replaced by the
  shipped YAML cases; `examples/run_example.py` and
  `examples/normalize_thm.py` remain as thin wrappers over the CLI.

## 0.3.0 — 2026-06/07

- **Generalised N-level / N-channel engine**: one model class assembles
  arbitrary `J^pi` interference groups over an arbitrary channel list
  (the earlier two-channel model class was folded in and removed), with
  AZURE2-style vocabulary (`Pair`, `Channel`, `Level`, `Reaction`),
  angular-momentum/parity selection rules, and both the entrance-c.m.
  and absolute excitation-energy (`energy_frame="excitation"`)
  conventions.
- Multiple reactions can share one level scheme, each with its own
  normalization and resolution.
- Coherence rules fixed per the spin formalism notes: coherent over
  entrance partial waves within a channel spin, incoherent across
  channel spins, exit channels and `J^pi` groups.

## 0.2.0 — 2026-06

- **Brune (physical) parametrization** (Brune 2002), as in AZURE2:
  observed resonance energies and physical reduced-width amplitudes as
  the sampled parameters, with exact `to_physical`/`to_formal`
  conversion and a selectable THM-vertex boundary convention.
- Production MCMC tooling: HDF5-backed emcee runs to a convergence
  criterion, normalization-anchoring workflow, performance benchmark.

## 0.1.0 — 2026-06

- Initial release: modified R-matrix (Trojan Horse Method) forward model
  of half-off-energy-shell cross sections — the entrance penetrability
  replaced by the THM transfer form factor at the half-off-shell
  momentum. Formal R-matrix parametrization, exact (mpmath) Coulomb
  functions with disk-cached shift/penetrability tables, closed-form
  Gaussian resolution smearing, sub-threshold (Whittaker) continuation.
  Validated end to end against an independent Mathematica reference
  calculation of a real-world published THM data analysis.
