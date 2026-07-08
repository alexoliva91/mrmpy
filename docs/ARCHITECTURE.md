# mrmpy architecture

This document goes deeper than the [README](../README.md#how-it-works)'s
overview of the physics: it describes the data model, the level-matrix math,
and how mrmpy's internals relate to conventional R-matrix codes like
AZURE2. Read it if you're extending the model, debugging an unexpected
cross section, or comparing mrmpy's output against another R-matrix
implementation. For the spin/channel-spin coupling specifically, see
[`SPIN_FORMALISM.md`](SPIN_FORMALISM.md) instead — this document treats
channel spin `s` as an opaque label.

`mrmpy.model.MRMModel` is the single model class in the package: an
**N-level, N-channel** modified R-matrix engine. It builds and inverts a
full level matrix for any number of interfering levels per spin/parity
group, and sums it over an arbitrary list of partial channels per group —
the same generality as AZURE2's level-matrix assembly, adapted to the
half-off-shell THM observable.

## Data model

```
Pair(m1, m2, z1, z2, radius, spin/parity, separation_energy, closed_channel, name)
Channel(pair, l, s)               # one partial channel (assembled by the model)
Level(jpi, energy, widths={(pair, l): gamma, ...}, group, scale, label)
Reaction(entrance, exit, binding_energy, norm, sigma_res, ...)  # one measured reaction
MRMModel(levels, reactions, e_grid, energy_frame="cm"|"excitation", ...)
```

- **`Pair`** (≈ AZURE2 `PPair`) carries kinematics *and* threshold:
  `separation_energy` (+ optional `excitation_energy`) gives a channel's
  c.m. energy `E_in + (S_in - S_pair)` and the reaction Q-value
  `S_in - S_exit`. Only *differences* between pairs' separation energies
  ever enter a calculation — never an absolute value. `closed_channel`
  (`"continue"` | `"zero"`) selects the below-threshold penetrability rule.
  Pairs are never declared in a separate registry; they're inferred
  automatically from the levels' widths and the reactions you pass to
  `MRMModel`.
- **`Channel(pair, l, s)`** is one partial wave, assembled internally by the
  model rather than built by hand. Channel spin `s` is a label only: the
  radial quantities (shift function, penetrability) depend on `(pair, l)`
  alone, never on `s` — two channels differing only in `s` are distinct
  fit parameters that happen to share the same radial table.
- **`Level`** carries a spin/parity `J^pi`, an `energy` (interpreted in the
  model's `energy_frame`), and a reduced-width amplitude per channel it
  couples to. The model groups levels sharing `(group, J^pi)` into one
  interfering level matrix; levels with no shared `group` tag are each
  their own independent (1x1) matrix.
- **`Reaction`** (≈ AZURE2 `ESegment`) — `entrance`/`exit` are *roles*, not
  fixed identities: several `Reaction`s can share one list of levels, each
  with its own `binding_energy` (the THM form factor's binding energy) and
  `norm` (overall yield scale).
- **Parameter vector.** `theta = [per group, per level: er, *gammas] + one
  norm per reaction]`, with `er` in the declared `energy_frame`. Never index
  `theta` by hand — use `MRMModel.param_index(level, channel)` (`channel` is
  `"E"` for the energy entry or a `(pair, l)` key for a width) and
  `MRMModel.norm_index(reaction)`.

## The level matrix and cross section

For one `J^pi` group, the inverse level matrix (formal parametrization) is

```
(A^-1)_{lm}(E) = (E_l - E) delta_lm - sum_c gamma_lc gamma_mc (S_c(E) - B_c + i P_c(E))
```

summed over every channel `c` in the group. `S_c(E)` and `P_c(E)` are the
usual R-matrix shift function and penetrability; `B_c` is a boundary
constant, fixed to the shift function at the group's first level's energy
in formal mode. Passing `parametrization="brune"` replaces the bracket with
the energy-dependent S-tilde matrices of
[Brune (2002)](https://doi.org/10.1103/PhysRevC.66.044611): there are no
boundary constants at all, and every level's declared energy and reduced
width are directly the physical (observed) resonance energy and reduced
width amplitude.

The THM half-off-energy-shell cross section for a measured reaction is

```
sigma(E) = sum_groups scale (2J+1) (k_f/mu_f)
             sum_{c_exit} 2 P_{c_exit}(E)
             | sum_{lm} gamma_{l,c_exit} A_{lm}(E) sum_{c_in} gamma_{m,c_in} M_{l(c_in)}(E) |^2
```

with the following coherence structure:

- **Coherent** (summed inside the modulus): levels of a group, through the
  level matrix `A`; and entrance partial waves sharing one entrance channel
  spin (each carries its own transfer form factor `M_l`).
- **Incoherent** (summed as separate `|...|^2` terms): distinct entrance
  channel spins, distinct exit channels, and distinct `J^pi` groups.

The THM transfer form factor uses the entrance pair's half-off-shell
momentum `p = sqrt(2 mu_in (E + binding_energy))`; **only entrance-pair
channels get `M_l`** — every other channel (including all exit channels)
uses the ordinary R-matrix `sqrt(2P)`. The full derivation of the coherence
rules and the `(2J+1)` statistical weight, with citations, is in
[`SPIN_FORMALISM.md`](SPIN_FORMALISM.md).

## Relation to conventional R-matrix (AZURE2)

mrmpy and AZURE2 share the **interior** R-matrix algebra — the level matrix
above is the standard Lane–Thomas form used by both codes. They differ at
the channel surface, i.e. in how a channel connects to an observable cross
section:

| | conventional R-matrix (AZURE2) | modified R-matrix (mrmpy, THM) |
|---|---|---|
| entrance external function | `sqrt(P_in)` + hard-sphere & Coulomb phases | THM transfer form factor `M_l` |
| entrance kinematics | on-shell | half-off-shell (`p = sqrt(2 mu_in (E + binding_energy))`) |
| exit external function | `sqrt(P_out)` + phases | `sqrt(P_out)` (on-shell) |
| amplitude | collision matrix, `T = delta - U` | direct, `T ~ sum gamma_f A gamma_i M` |
| observable | direct-reaction cross section, `1/k_in^2` flux | HOES cross section (arb. units), `k_f/mu_f` flux |

The practical consequence: **mrmpy and AZURE2 compute different physical
observables** (an on-shell vs. a half-off-shell cross section), so their
output cross sections are not directly comparable — not even as a
consistency check — even when both codes are correct. What *is* comparable
between the two, because it's the shared interior piece, is the underlying
R-matrix machinery: pole positions, the inverted level matrix, and observed
partial widths (with the Thomas correction).

## The config / fit layer

Everything above is the forward-model engine. On top of it the package
ships the user-facing fit layer, so a reaction analysis is one YAML file
and one command (`mrmpy fit case.yaml`) rather than a hand-written script:

- **`config.py`** — `load_config(path)` parses and validates one YAML
  config (pairs, levels with in-place priors, reaction(s), grid segments,
  data inline or from a CSV next to the config) and builds the
  `MRMModel`. The schema is documented in the module docstring and,
  fully commented, in [`examples/cases/template.yaml`](../examples/cases/template.yaml).
  A parameter is *sampled* iff it declares a `prior:`; otherwise it is
  held fixed at its `value`. Grid segments are expanded as
  `start + step*arange(n)`, concatenated, rounded to `e_grid_decimals`
  (default 7) and deduplicated — the rounding makes the grid, and hence
  the on-disk Coulomb-table cache key, reproducible across platforms.
- **`spec.py`** — `FitSpec` bundles model + data + priors and derives the
  free-parameter plumbing (`FREE/LO/HI/INITIAL/MASK`) and the
  log-probability that emcee consumes. It can also be assembled directly
  from Python for non-standard cases.
- **`fit.py`** — `run_fit()`: bounded least-squares reference fit (with
  optional differential-evolution global search), emcee sampling to a
  tau-based convergence criterion with an HDF5 backend, then corner plot,
  parameter table and posterior cross-section band, all written to a
  fresh per-run output directory. Settings resolve as
  built-in defaults ← the config's `fit:` section ← CLI flags.
- **`normalize.py`** — `anchor_normalization()`: the THM
  normalization-anchoring step (reference-resonance-only curve, analytic
  one-parameter scale fit), driven by the config's
  `normalization_anchor:` section.
- **`postprocess.py`** — chain post-processing: `replot()` regenerates
  the stage-3 outputs from a saved chain, and `compute_widths()` derives
  the observed-partial-width (and bound-channel ANC²) posterior PDFs by
  transforming **every retained sample** through `observed_widths` —
  never by plugging parameter summaries into the width formula, which
  does not commute with mean/mode/quantiles (multivariate, non-affine,
  two-to-one in each signed amplitude). Channels are classified per
  sample (open → Γ; bound → ANC²; threshold-straddling → flagged,
  unsummarized), and formal-mode samples are converted to physical
  (Brune) parameters before the transform.
- **`labels.py`** — `tex_labels()`: builds publication (matplotlib
  mathtext) axis labels for the corner plots — lower-case `\gamma` for
  the sampled reduced-width amplitudes, `\Gamma`/`C^2` for the derived
  widths/ANCs, `E`/`N` for energies and normalizations. Width subscripts
  are channel-then-level: the emitting particle (with the orbital `l`
  only when a level couples to that pair through more than one partial
  wave), then the level as `J^pi` with a 1-based per-`J^pi` index.
  Per-pair / per-level / per-reaction `tex:` tokens from the config
  override the particle symbols and level tags. Enabled with `--labels
  tex` / `fit: {labels: tex}`; the default keeps the parameter names.
- **`azure2.py`** — three verbs, one per AZURE2 artifact, all sharing the
  same character-level, comment-preserving edit machinery (`yaml.compose`
  node marks + right-to-left span replacement):
  - `import_azure2_project(azr, out=None, overwrite=False)`: builds/
    refreshes a case YAML's `pairs:`, `levels:` (`J^pi`, energy only) and
    `reaction.entrance`/`exit` from the AZURE2 project file (`.azr`).
    Missing target -> a new scaffold (levels fully populated, zero
    fixed placeholder widths with `l: 0`, `>>> EDIT` elsewhere). Existing
    target + `overwrite=True` -> a surgical refresh: levels matched by
    `J^pi`+energy keep their `widths:` verbatim (byte-for-byte splice);
    unmatched new levels get placeholder widths; dropped levels are
    reported; every other section is untouched.
  - `update_config_from_azure2(parameters, config, out=None, tol=1e-3,
    prior_frac=None, prior_floor=0.0)`: transcribes AZURE2
    `parameters.out` (physical/Brune level energies and `g_int`
    amplitudes) into an **existing** case YAML's matching levels.
    Levels matched by `J^pi`+energy (tol), channels by `l`/`s`; a level
    with no `widths:` yet has one inserted (pair order from the YAML).
    `normal` priors re-centre their mean; `uniform` priors shift both
    bounds by the same delta (or, with `prior_frac`, recompute the
    half-width around the new value, same convention as the `normal`
    sigma rescale) -- never for an *already-existing* energy prior's
    width, only its mean. A width or energy with no prior at all yet
    (e.g. straight out of an `import-azure2` scaffold) gets a brand-new
    default prior instead of silently staying fixed forever: a width
    gets `{normal: [g_int, sigma]}` (`sigma = |g_int| * prior_frac +
    prior_floor`, `prior_frac` defaulting to `0.5`); a level energy gets
    a deliberately narrow `{normal: [E_level, sigma]}` (`sigma`
    defaulting to `tol` unless `energy_prior_sigma` is given).
  - `update_config_from_mcmc_chain(chain, config, azr=None,
    parameters=None, labels=None, ...)`: copies an AZURE2+emcee `.h5`
    posterior chain's per-column mean/std into the matching parameter's
    `prior: {normal: [mean, std]}`. The `.h5` carries no labels itself;
    its columns are the fit's floated variables, level by level in the
    same order the levels appear in the `.azr` that produced the chain
    (file order, not re-sorted -- reading a chain always requires that
    same `.azr`, whose on-disk order is the one AZURE2 itself used),
    each level's energy (if floated) then its partial widths in `.azr`
    row order (each, if floated). `azure2_mcmc_labels()` reconstructs
    mrmpy's own self-describing labels in that order (AZURE2's own
    native label strings are not cross-checked against a real label
    file), or pass `--labels` explicitly.
- **`cli.py`** — the `mrmpy` console command (`fit`, `plot`, `widths`,
  `import-azure2`, `update-par-azr2out`, `update-par-azr2mcmc`,
  `normalize`).

The optional `[mcmc]` dependencies (emcee, corner, matplotlib, h5py) are
imported lazily by `fit.py`/`normalize.py`; `import mrmpy` and
`load_config` need only the core dependencies.

## Validation coverage of this layer

mrmpy is developed against a regression suite maintained with the
development sources (releases will ship via package managers once
stabilised). What it pins down:

- **The YAML config layer** is checked against the Python API: a config
  and the equivalent hand-built model must produce identical grids,
  parameter vectors and cross sections (including a frozen twin of the
  validation-case configuration), and the schema validation errors are
  exercised one by one. The normalization anchoring is checked against
  the analytic one-parameter scale-fit solution.
- **A real-world published THM data analysis** is reproduced end to end
  through the engine, in both `formal` and `brune` mode. See the
  [README's Validation section](../README.md#validation) for the
  measured agreement.
- **Genuinely multichannel behaviour** that a single-entrance-channel
  case can't exercise: the exact incoherent channel-spin partition
  (`(g1+g2)^2/(g1^2+g2^2)` vs. the coherent case), incoherent
  exit-channel and `J^pi`-group sums, the vectorised level matrix checked
  against an explicit per-channel loop, a zero-width channel being a
  no-op, the Brune round-trip identity for more than two interfering
  levels, and energy-frame invariance (the cross section, and the
  on-disk cache key, are unchanged between `"cm"` and `"excitation"`
  frames).
- [`examples/multichannel_demo.py`](../examples/multichannel_demo.py) is a
  runnable synthetic case (one `J^pi` level fed by two coherent entrance
  partial waves, decaying into two open exit pairs) that builds synthetic
  data from known parameters and recovers them with a short `emcee` fit.

## Known limitations

- **No external multichannel validation.** The AZURE2 cross-check described
  above only applies at the shared interior level, and has only been
  exercised for single-entrance-channel reactions. A genuinely multichannel
  case (more than two channels, multiple `l`/`s` per `J^pi`) has not been
  checked against an external R-matrix code's pole positions, level matrix,
  or observed widths — only against mrmpy's own algebraic regression
  suite (see above).
- **Entrance multichannel coherence** (coherent over entrance orbital `l`
  within a fixed channel spin, incoherent across channel spins) follows
  Mukhamedzhanov (2011) and is currently exercised only by algebraic tests,
  not by fitting a real multichannel resonance.
- **Angular distributions and channel-spin statistics beyond `(2J+1)`** are
  out of scope: mrmpy computes angle-integrated cross sections only.
