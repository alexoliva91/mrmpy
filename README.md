# mrmpy

Disclaimer: while the code was written by me, with little help from LLM with code compleion, the present README and all the docs and wiki are
entirely written by LLM tools, as I strongly believe they do a far better job than humans in this specific task. Nonetheless, error may still
be present, therefore please open an issue if you think something is wrong.

**A modified R-matrix forward model for Trojan Horse Method (THM) reactions,
fast enough to drive MCMC fits.**

`mrmpy` computes half-off-energy-shell (HOES) cross sections for resonant
sub-Coulomb transfer reactions measured with the [Trojan Horse
Method](https://en.wikipedia.org/wiki/Trojan_Horse_Method) (THM), a technique
used in nuclear astrophysics to measure charged-particle reaction cross
sections down to astrophysically relevant energies. It is built to be called
millions of times inside a Bayesian fit (e.g. with
[emcee](https://emcee.readthedocs.io/)) rather than just a handful of times
for a single calculation.

- **Physics-accurate**: implements the modified R-matrix / THM formalism of
  Mukhamedzhanov et al., validated end to end against an independent
  reference (Mathematica) calculation of a published THM analysis — see
  [Validation](#validation).
- **Fast**: the expensive, parameter-independent pieces (Coulomb functions,
  penetrabilities, shift functions) are precomputed once with
  arbitrary-precision arithmetic and cached on disk; every subsequent model
  evaluation is a few milliseconds of vectorised numpy.
- **General**: an arbitrary number of interfering R-matrix levels and partial
  channels per spin/parity, sub-threshold (bound) levels, both the *formal*
  and *Brune* (physical) parametrizations, and AZURE2-style vocabulary
  (`Pair`, `Channel`, `Level`, `Reaction`).

## Table of contents

- [How it works](#how-it-works)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Setting up your own reaction](#setting-up-your-own-reaction)
- [Advanced usage](#advanced-usage)
- [Validation](#validation)
- [Project layout](#project-layout)
- [References](#references)
- [License](#license)

## How it works

Ordinary R-matrix theory (e.g. [AZURE2](https://azure.nd.edu/)) describes an
*on-shell* reaction cross section. THM measures the same resonances
*half-off-shell*, through a quasi-free three-body reaction with a spectator
particle. mrmpy implements this by **replacing** — not multiplying — the
entrance-channel penetrability of conventional R-matrix theory with the THM
transfer form factor:

```
M_l(E) = (B - 1) j_l(rho) - rho j_l'(rho),    rho = p_xA(E) r_x / (hbar c)
```

where `p_xA = sqrt(2 mu_xA (E + binding_energy))` is the half-off-shell
entrance momentum. Everything else — the interior R-matrix level-matrix
algebra, the exit-channel penetrability, sub-threshold (Whittaker-function)
continuation — is the same machinery used by conventional R-matrix codes.
Any number of levels sharing a spin/parity can interfere through the full
level matrix.

For the derivation and exact conventions see:

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — the data model, the
  level-matrix math, and how mrmpy relates to conventional R-matrix codes
  like AZURE2.
- [`docs/SPIN_FORMALISM.md`](docs/SPIN_FORMALISM.md) — spin and
  channel-spin coupling, coherence rules, and the papers they come from.

**Why it's fast:** everything that does *not* depend on the fit parameters —
Coulomb wave functions, shift functions `S_l(E)`, penetrabilities `P_l(E)` —
is precomputed once per reaction on a fixed energy grid with
arbitrary-precision (`mpmath`) arithmetic, then cached on disk under
`~/.cache/mrmpy`. A model evaluation afterwards is pure vectorised numpy:

| stage | typical cost |
|---|---|
| first model construction (builds & caches the tables) | ~1–2 minutes |
| every later construction (loads the cache) | milliseconds |
| `model(theta, E)` (one forward-model call) | ~3 ms |

That's fast enough for millions of likelihood evaluations in an MCMC chain.
See [`docs/BENCHMARK.md`](docs/BENCHMARK.md) for a full benchmark
(forward-model cost, and frequentist optimisers vs. emcee).

Gaussian energy-resolution smearing is also done analytically — a closed-form
convolution of the piecewise-linear grid interpolant with the normal CDF —
so it is exact, with no quadrature error.

## Installation

Requires Python >= 3.9.

```bash
git clone <this-repo-url> mrmpy && cd mrmpy
python3 -m venv .venv && source .venv/bin/activate

pip install -e .              # core: numpy, scipy, mpmath, pyyaml
pip install -e ".[mcmc]"      # + emcee, corner, matplotlib, h5py (for fitting)
```

Installing also puts the `mrmpy` command on your path.

## Quick start

A complete fit is described by **one YAML config file** — pairs, levels
(values *and* priors), the measured reaction, the model grid, your data and
the sampler settings ([`examples/cases/template.yaml`](examples/cases/template.yaml)
is the commented skeleton, runnable out of the box with placeholder data).
Then:

```bash
mrmpy normalize myreaction.yaml     # once: anchor the yield normalization N
mrmpy fit myreaction.yaml --quick   # smoke test
mrmpy fit myreaction.yaml --init de # real fit (global search start)
```

or, from Python:

```python
from mrmpy import run_fit
run_fit("myreaction.yaml", procs=16)
```

Each run writes a corner plot, the posterior cross-section band, a parameter
table and the full HDF5 chain into a fresh output directory. See
[Setting up your own reaction](#setting-up-your-own-reaction) for the config
walkthrough.

### The Python API underneath

The vocabulary follows AZURE2: a `Pair` is a two-body particle pair, a
`Channel` is a partial channel `(pair, l, s)`, a `Level` is an R-matrix level
tagged with its spin/parity `J^pi`, and a `Reaction` is one measured
entrance → exit cross section. You declare pairs, levels and reactions;
`MRMModel` assembles the `J^pi` level matrices and computes the cross
section. Levels interfere only if they share a `group` tag *and* `J^pi`;
otherwise each is independent.

```python
import numpy as np
from mrmpy import Pair, Level, Reaction, MRMModel

# a generic A(x,y)B transfer reaction: entrance pair x+A, exit pair y+B.
# Only the *difference* of separation_energy between pairs matters (= Q-value).
xA = Pair(mass1=1.0, mass2=12.0, z1=1, z2=6, radius=4.3,
          separation_energy=1.5, name="xA")   # entrance gets the Q-value
yB = Pair(mass1=4.0, mass2=9.0, z1=2, z2=4, radius=5.0, name="yB")

levels = [
    # the two 1- levels interfere (they share group="d"); the 2+ doesn't
    Level("1-", -0.05, {(xA, 1): 0.40, (yB, 1): 0.30}, group="d"),
    Level("1-",  0.30, {(xA, 1): 0.20, (yB, 1): 0.50}, group="d"),
    Level("2+",  0.25, {(xA, 2): 0.25, (yB, 2): 0.15}),
]

model = MRMModel(
    levels,
    Reaction(entrance=xA, exit=yB, binding_energy=2.225,
             norm=1.0e4, sigma_res=0.020),
    e_grid=np.arange(-0.3, 0.8, 0.001))

theta = model.theta0()            # [er, *gammas, ...] per level + norm per reaction
E_data = np.array([0.05, 0.10, 0.20, 0.40])
y = model(theta, E_data)          # smeared HOES cross section (arb. units)
```

`theta` is a flat parameter vector — `[per level: er, *gammas] + one norm per
reaction` — exactly what an `emcee` log-probability wants. Never index it by
hand; instead use:

- `model.param_index(level, channel)` — `channel` is `"E"` for the energy, or
  a `(pair, l)` key for a reduced width.
- `model.norm_index(reaction)`.

Pairs are inferred automatically from the levels and reactions you pass in —
there's no separate pair registry to keep in sync.

This is the raw, low-level API: you build the model and evaluate it yourself.
The YAML config layer (`mrmpy.load_config`) builds exactly these objects for
you — everything the config can express, the API can too, and vice versa.

## Setting up your own reaction

The package contains only generic machinery; a measured reaction is described
entirely by one YAML file. Copy the commented skeleton and edit its blocks:

```bash
cp examples/cases/template.yaml my_reaction.yaml
```

### 1. The particle pairs

A pair carries the kinematics of one two-body partition *and* its threshold:

```yaml
pairs:
  entrance: {mass1: 1.0, mass2: 12.0, z1: 1, z2: 6, radius: 4.278,
             separation_energy: 1.5, closed_channel: zero}
  exit:     {mass1: 4.0, mass2: 9.0, z1: 2, z2: 4, radius: 5.0,
             closed_channel: zero}
```

Only the *difference* between the two pairs' `separation_energy` matters (it
is the reaction Q-value); the standard convention is `entrance = Q`,
`exit = 0` (the default). `closed_channel` picks the below-threshold
penetrability rule: `zero` (P = 0 below threshold, the usual AZURE2/notebook
choice) or `continue` (analytic continuation, the default). Declaring the
fragment `spin1/parity1/spin2/parity2` additionally turns on the
angular-momentum/parity selection-rule validation.

### 2. The resonant levels — values *and* priors in one place

Each level carries its `J^pi`, its energy, and a reduced-width amplitude for
every partial channel it decays through. **A parameter with a `prior:` is
sampled; without one it is held fixed** — that's the whole free/fixed
mechanism:

```yaml
levels:
  - jpi: 1-
    energy: {value: 0.10, prior: {normal: [0.10, 0.005]}}
    widths:
      - {pair: entrance, l: 1, value: 0.30, prior: {uniform: [0.0, 1.0]}}
      - {pair: exit,     l: 1, value: 0.20, prior: {uniform: [0.0, 1.0]}}
  - jpi: 1-            # same group + same J^pi -> the two levels interfere
    group: g1
    energy: -0.05      # a bare number = fixed
    widths: [...]
```

Priors are `{normal: [mu, sigma]}` (informative — literature values,
anchored normalizations) or `{uniform: [lo, hi]}` (let the data decide). The
sign of a width amplitude carries the interference phase.

If you already have an [AZURE2](https://azure.nd.edu/) fit of the same level
scheme, you don't have to copy the numbers by hand. Three commands cover the
three separate AZURE2 artifacts, each driven by exactly one of them:

**`mrmpy import-azure2 project.azr`** builds/refreshes a case YAML's
`pairs:`, `levels:` (`J^pi` and energy only) and
`reaction.entrance`/`reaction.exit` from the AZURE2 project file (`.azr`):

```bash
mrmpy import-azure2 project.azr -o my_reaction.yaml     # create a scaffold
mrmpy import-azure2 project.azr -o my_reaction.yaml --force  # refresh in place
```

If the target doesn't exist, a new scaffold is written: the levels are
written out in full (`J^pi`, energy, an interference group per `J^pi`) with
zero, fixed, placeholder widths (`l: 0`, since `.azr` alone can't reliably
give `l`/`s`) — the sections `.azr` can't provide (real isotope masses, the
reaction's binding energy, the model grid and the data) are left as clearly
marked `>>> EDIT` placeholders. If the target **exists**, `--force` (or
answering the confirmation prompt) refreshes `pairs:`, `levels:` and
`reaction.entrance`/`exit` in place, at the character level: levels matched
by `J^pi`+energy keep their existing `widths:` verbatim (comments, priors
and all); unmatched new levels get zero-placeholder widths; levels no
longer in the `.azr` are dropped and reported. Everything else (`name:`,
`model:`, `data:`, `fit:`, every other `reaction:` key) is untouched.

**`mrmpy update-par-azr2out parameters.out case.yaml`** then transcribes
AZURE2's physical (Brune) level energies and reduced-width amplitudes
(`g_int`) into the matching levels of an **existing** case YAML, editing
only the affected numbers so every comment and bit of formatting is
preserved:

```bash
mrmpy update-par-azr2out parameters.out my_reaction.yaml
mrmpy update-par-azr2out parameters.out my_reaction.yaml --out updated.yaml
```

Levels are matched by `J^pi` and energy and channels by orbital `l`;
anything present in only one of the two files is reported, never guessed. A
matched level with no `widths:` key yet (e.g. straight out of
`import-azure2`) has one inserted, positionally from the YAML's own pair
order. `normal` prior means move to the new values (`uniform` bounds shift
by the same delta, keeping the range width), and `--prior-frac F
--prior-floor c` optionally reset each width prior's width to `|value|·F +
c` around the new value (an already-existing energy prior's *width* is
never rescaled this way, only its mean re-centred). A width or energy
transcribed from `parameters.out` that has **no prior at all yet** (e.g.
straight out of an `import-azure2` scaffold, which starts everything
fixed) gets a brand-new default Gaussian prior instead of silently
staying fixed forever: a width gets `{normal: [g_int, sigma]}`, `sigma =
|g_int|·F + c` (same `--prior-frac`/`--prior-floor`, `F` defaulting to
`0.5`); a level energy gets a deliberately **narrow** `{normal:
[E_level, sigma]}`, `sigma` defaulting to `--tol` (its own MeV
match-tolerance) unless `--energy-prior-sigma` is given. From Python:
`mrmpy.update_config_from_azure2("parameters.out", "case.yaml")`.

**`mrmpy update-par-azr2mcmc chain.h5 case.yaml`** copies an AZURE2+emcee
posterior chain's marginal mean/std, column by column, into the matching
parameter's `prior: {normal: [mean, std]}`. The `.h5` file itself carries no
column labels. Its columns are exactly the fit's floated variables: for
each level, taken in **`.azr` file order** (not re-sorted — the same
`.azr` that produced the chain is required to read it anyway, so its
on-disk order is the authoritative one AZURE2 itself used), its energy
(if not fixed) followed by its partial widths in `.azr` row order (each,
if not fixed). `--azr` (`--parameters` too, to also disambiguate `l`/`s`)
reconstructs column labels in that order automatically; give them
explicitly with `--labels` instead if you'd rather not. `n_*`/`TT_*` columns (AZURE2
normalization/target-integration parameters) are skipped and reported, not
an error. The reconstructed labels are mrmpy's own scheme, not AZURE2's
native label strings (not cross-checked against a real AZURE2 label file
in this implementation) — `update-par-azr2mcmc` always checks the
reconstructed column count against the chain's and fails clearly on a
mismatch rather than silently misaligning columns.

### 3. The measured reaction, model grid and data

```yaml
reaction:
  entrance: entrance
  exit: exit
  binding_energy: 2.225        # of the Trojan-Horse nucleus (deuteron)
  sigma_res: 0.020             # Gaussian energy resolution (1 sigma, MeV)
  norm: {value: 1.0e4, prior: {normal: [1.0e4, 200.0]}}
model:
  e_grid: [{start: -0.3, stop: 0.8, step: 1.0e-3}]   # segments are merged
  er_bounds: [-0.3, 0.8]
  parametrization: brune       # recommended for MCMC (physical parameters)
data:
  file: my_reaction.csv        # columns E, Y, DY -- or inline E:/Y:/DY: lists
```

`binding_energy` enters the half-off-shell entrance momentum (see
[How it works](#how-it-works)). The grid must cover the data padded by
several `sigma_res`; add a second, finer segment across any resonance
narrower than the spacing. Non-standard convolutions are
declarative too: `smear_windows` takes several integration windows, summed
(e.g. to split the convolution around an excluded grid point), and
`extrapolate: true` extends the model linearly outside the grid.

### 4. Anchor the normalization, then fit

The THM workflow fixes the dataset normalization N first, against a
literature reference resonance, over a window that resonance dominates:

```yaml
normalization_anchor:
  ref_levels: [1]         # index into the levels list
  window: [0.20, 0.30]    # MeV
```

```bash
mrmpy normalize my_reaction.yaml          # prints N, sigma_N + the prior line
# paste the printed prior into the reaction's norm:, then
mrmpy fit my_reaction.yaml --quick        # smoke test
mrmpy fit my_reaction.yaml --init de      # real fit, no starting point needed
```

The first run for a new reaction builds and caches its Coulomb/penetrability
tables (a one-off cost, see [How it works](#how-it-works)). Every run writes
its corner plot, posterior cross-section band, parameter table, quantile
table and HDF5 chain into a fresh `<case>_<n>` output directory (never
overwriting a previous run); sampler settings come from the config's `fit:`
section, overridable per run by the CLI flags (`mrmpy fit --help`).

## Advanced usage

### Genuinely multichannel configurations

The template above has a single entrance partial wave per level. For a
configuration that needs the full channels-first machinery — one `J^pi`
level fed by **two coherent entrance partial waves** and decaying into
**two competing open exit pairs**, in AZURE2's absolute
excitation-energy convention (`energy_frame="excitation"`) — see
[`examples/multichannel_demo.py`](examples/multichannel_demo.py). It
generates synthetic data from known parameters and recovers them with a short
`emcee` fit:

```bash
python examples/multichannel_demo.py --quick   # tiny smoke run
python examples/multichannel_demo.py --plot    # full run + figure
```

The coherence rules — coherent over entrance partial waves within one channel
spin, incoherent across channel spins and exit channels — and the `(2J+1)`
statistical weight are derived in
[`docs/SPIN_FORMALISM.md`](docs/SPIN_FORMALISM.md).

### Formal vs. Brune (physical) parametrization

By default (`parametrization="formal"`), levels in an interference group
share the boundary condition of the group's *first* level, so only that
level's parameters are physically meaningful. Passing
`parametrization="brune"` switches to the physical parametrization of
[Brune (2002)](https://doi.org/10.1103/PhysRevC.66.044611) (as used by
AZURE2): there are no boundary constants, and **every** level's energy and
reduced width are directly the observed resonance energy and physical
reduced-width amplitude. This is the recommended mode for MCMC, since priors
and posteriors then act on physical quantities:

```python
from mrmpy import load_config

model = load_config("my_reaction.yaml").model
theta_phys = model.to_physical(theta_formal)   # convert an existing fit
```

(In the YAML this is just `model: {parametrization: brune}`.)

`vertex_boundary="per_level"` (default) gives each level's THM vertex its own
natural boundary; `vertex_boundary="ref"` anchors all vertices to the first
level, which reproduces the formal-mode cross section exactly under the
Brune transform (useful for cross-checks).

### Derived quantities

```python
model.observed_widths(theta)          # per-channel widths, Thomas-corrected
model.anc2(level, (pair, l), theta)   # squared ANC of a sub-threshold level
```

### Partial-width posterior PDFs

The sampled parameters are the reduced-width amplitudes; the observed
partial widths are *derived* quantities. Because the width formula is a
non-affine, multivariate function of correlated parameters, posterior
summaries do **not** commute with it — plugging the median/mode of the
amplitudes into the formula does not give the median/mode of the width
(the mode especially can be off by ~10%, and credible intervals fail
badly when an amplitude is compatible with zero). mrmpy therefore derives
width posteriors the exact way: every retained chain sample is pushed
through `observed_widths` and the *transformed samples* are summarized.

```bash
mrmpy fit case.yaml --widths            # derive them as part of the fit
mrmpy widths case.yaml --outdir run_1   # or later, from the saved chain
mrmpy plot   case.yaml --outdir run_1   # likewise: regenerate plots/tables
```

(Python: `mrmpy.compute_widths("case.yaml", outdir="run_1")`,
`mrmpy.replot(...)`.) The outputs are a summary table
(`widths_<tag>.dat`), the full posterior samples for every channel and
every level's resonance energy (`width_samples_<tag>.npz` — the PDFs
themselves, for custom analysis) and a corner plot over the resonance
energies and derived widths, mirroring the sampled-parameter corner's
column layout. Channels that are *bound*
for every posterior sample are reported as squared ANCs instead of
widths; channels whose resonance energy straddles a threshold across the
posterior are flagged and left unsummarized. `--exact` recomputes the
penetrability/shift derivative with the exact arbitrary-precision
primitives per sample for final published numbers.

### Publication-quality plot labels

By default the corner plots are labelled with the greppable parameter
names (`2+@0.25.exit_l2`). Pass `--labels tex` (on `mrmpy fit`, `plot`
or `widths`), or set `fit: {labels: tex}` in the config, to relabel them
with standard R-matrix notation instead: lower-case *γ* for the sampled
reduced-width amplitudes, upper-case *Γ* (or *C²* for bound channels)
for the derived widths, *E* for resonance energies and *N* for the
normalization. The width subscripts read *channel, level* — the emitting
particle (with the orbital *l* appended only when a level couples to
that pair through more than one partial wave), then the level as *Jᵖ*
with a 1-based per-*Jᵖ* index (the *i*-th level of that *Jᵖ*), so
several same-*Jᵖ* levels stay distinct. Add `tex:` tokens in the YAML to
choose the particle symbols and level tags:

```yaml
pairs:
  proton: {..., tex: p}
  alpha:  {..., tex: '\alpha'}
levels:
  - {jpi: "2+", tex: "2^+_a", ...}   # -> E_{2^+_a}, gamma_{alpha, 2^+_a}
```

The labels are plain matplotlib mathtext, so no LaTeX installation is
required.

## Validation

mrmpy is validated end to end against an independent, high-working-precision
Mathematica reference calculation of a real-world published THM data
analysis, reproduced through the engine in both `formal` and `brune` mode by
the maintained regression suite. The smeared cross section agrees to < 3e-7
(relative) across most of the fitted range, and to < 1e-3 near a
sub-keV-wide resonance.

The reference `.nb` notebook is not distributed; the frozen numerical values
it produced are what the regression suite checks against. Where mrmpy and
the notebook disagree at the ~1e-3 level near that sharp resonance, it is
because the notebook's `NIntegrate` smearing carries its own quadrature
error, while mrmpy's convolution is closed-form and exact — this is
documented and expected, not something the suite "fixes" toward the
notebook.

`MRMModel` and AZURE2 share the *interior* R-matrix algebra (the level
matrix) exactly; they compute different *observables* (on-shell vs.
half-off-shell cross section), so their outputs are not directly comparable
except at that shared interior level. See
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#relation-to-conventional-r-matrix-azure2)
for details.

## Project layout

```
src/mrmpy/                the package
  constants.py    hbar*c, amu, alpha (matching the reference notebook values)
  coulomb.py      Coulomb functions F_l, G_l, Whittaker W; shift & penetrability (mpmath, exact)
  channels.py     Pair/Channel/Level/Reaction data model, selection rules,
                  cached shift/penetrability tables
  brune.py        Brune (2002) formal <-> physical parameter conversion
  smear.py        exact (closed-form) Gaussian energy-resolution smearing
  model.py        MRMModel: the N-level/N-channel engine, theta -> HOES cross section
  config.py       load_config: one YAML file -> a ready-to-run FitSpec
  spec.py         FitSpec: model + data + priors -> the emcee log-probability
  fit.py          run_fit: optimize -> sample -> plots/tables (the `mrmpy fit` pipeline)
  normalize.py    anchor_normalization: the THM normalization step (`mrmpy normalize`)
  cli.py          the `mrmpy` console command (fit / normalize subcommands)

examples/                  the case-config skeleton + auxiliary drivers
  cases/template.yaml     copy-and-fill-in skeleton for a new reaction
  cases/data/             per-case data files (E, Y, DY columns) live here
  multichannel_demo.py    synthetic multichannel demo of the Python API
  build_cache.py          one-off Coulomb/Bessel table build, timed per case
  benchmark_mrmpy.py      performance benchmark (see docs/BENCHMARK.md)
  make_report.py          assembles a report from the benchmark + production outputs
  run_example.py          deprecated `mrmpy fit` wrapper, kept as a usage example
  normalize_thm.py        deprecated `mrmpy normalize` wrapper, ditto

docs/                       architecture notes, spin formalism, benchmark
CHANGELOG.md                version history
```

## References

The physics implemented here comes from:

- A. M. Mukhamedzhanov et al., *Trojan Horse as an indirect technique in
  nuclear astrophysics*, J. Phys. G **35**, 014016 (2008).
- A. M. Mukhamedzhanov, *Theory of deuteron stripping: from surface integrals
  to a generalized R-matrix approach*, Phys. Rev. C **84**, 044616 (2011).
- M. La Cognata et al., *Trojan Horse applications in nuclear astrophysics*,
  ApJ **708**, 796 (2010).
- C. R. Brune, *Alternative parametrization of R-matrix theory*, Phys. Rev.
  C **66**, 044611 (2002) — the physical parametrization behind
  `parametrization="brune"`.

## License

MIT — see [`LICENSE`](LICENSE). Authorship/contact in `pyproject.toml`.
