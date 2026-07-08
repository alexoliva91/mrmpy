# 5. The YAML configuration

[← The model engine](04-model-engine.md) · [Wiki home](HOME.md) · [Next: Fitting & post-processing →](06-fitting-and-postprocessing.md)

A complete THM analysis is described by **one YAML file**. `mrmpy.config.load_config`
turns it into a [`FitSpec`](06-fitting-and-postprocessing.md#the-fitspec) — the
model, the data, and the priors — ready for the fit pipeline. This page
documents the schema block by block. The commented, runnable skeleton is
[`examples/cases/template.yaml`](../../examples/cases/template.yaml); copy it and
edit the `>>> EDIT` blocks.

```python
from mrmpy import load_config
spec = load_config("my_reaction.yaml")   # -> FitSpec
model = spec.model                        # the built MRMModel
```

**The one rule to remember:** a parameter with a `prior:` is **sampled**; a
parameter without one is **held fixed** at its value. A bare number is fixed; a
`{value: …, prior: …}` mapping is sampled.

**Contents**

- [Top-level structure](#top-level-structure)
- [`pairs`](#pairs)
- [`levels`](#levels)
- [`reaction`](#reaction)
- [`model`](#model)
- [`data`](#data)
- [`fit`](#fit)
- [`normalization_anchor`](#normalization_anchor)
- [Priors](#priors)

---

## Top-level structure

```yaml
name: ...                    # display name, e.g. A(x,y)B
pairs: {...}                 # the particle pairs
levels: [...]                # the resonant levels (values + priors)
reaction: {...}              # the measured reaction (or reactions:)
model: {...}                 # grid, energy frame, parametrization
data: {...}                  # experimental E, Y, DY
fit: {...}                   # sampler settings (optional)
normalization_anchor: {...}  # reference level(s) + window for `mrmpy normalize`
```

## `pairs`

A named map of pairs. Each entry maps directly onto the [`Pair`](03-data-model.md#pair)
fields.

```yaml
pairs:
  entrance: {mass1: 1.0, mass2: 12.0, z1: 1, z2: 6, radius: 4.278,
             separation_energy: 1.5, closed_channel: zero, tex: p}
  exit:     {mass1: 4.0, mass2: 9.0, z1: 2, z2: 4, radius: 5.0,
             closed_channel: zero, tex: '\alpha'}
```

The names (`entrance`, `exit` here) are referenced from `levels` and `reaction`.
`separation_energy` sets the energy zero — only the difference between pairs
matters (`entrance = Q`, `exit = 0` by convention). `closed_channel` is
`"continue"` (default) or `"zero"`. Supplying `spin1/parity1/spin2/parity2` turns
on `(l, s)` selection-rule validation. `tex:` is an optional LaTeX token for the
particle symbol in [publication plot labels](06-fitting-and-postprocessing.md#publication-quality-labels).

## `levels`

A list of levels; each maps onto a [`Level`](03-data-model.md#level). This is
where **values and priors live together**.

```yaml
levels:
  - jpi: 1-
    energy: {value: 0.10, prior: {normal: [0.10, 0.005]}}   # sampled
    widths:
      - {pair: entrance, l: 1, value: 0.30, prior: {uniform: [0.0, 1.0]}}
      - {pair: exit,     l: 1, value: 0.20, prior: {uniform: [0.0, 1.0]}}
  - jpi: 1-            # same group + same J^pi -> the two levels interfere
    group: g1
    energy: -0.05      # a bare number = FIXED
    widths: [...]
```

| key | meaning |
|-----|---------|
| `jpi` | `"J^pi"`, e.g. `3/2+`, `1-`, `2+` |
| `energy` | level energy in the model's `energy_frame`; a bare number is fixed, a `{value, prior}` mapping is sampled; negative = sub-threshold |
| `widths` | one entry per partial channel: `{pair: <name>, l: <int>, value: <gamma>, prior: {...}}`; the sign of `value` carries the interference phase. An optional `s:` sets the channel spin. |
| `group` | interference tag — levels interfere only if they share both `group` and `jpi`; omit for independent levels |
| `scale` | optional fixed multiplicative factor |
| `tex` | optional LaTeX token for this level in plot labels (e.g. `'2^+_1'`) |

Each width entry can carry its own `prior:` and an optional `scatter:` (the
per-parameter walker-ball 1σ; defaults are `0.001` for energies, `0.01`
otherwise).

## `reaction`

The measured reaction; maps onto a [`Reaction`](03-data-model.md#reaction). Use
`reaction:` for one, or `reactions:` (a list) for several sharing the level list.

```yaml
reaction:
  entrance: entrance          # a pair name from `pairs`
  exit: exit
  binding_energy: 2.225       # of the Trojan-Horse nucleus (deuteron here)
  sigma_res: 0.020            # Gaussian energy resolution (1 sigma, MeV)
  norm: {value: 1.0e4, prior: {normal: [1.0e4, 200.0]}}
  # smear_windows: [[lo, hi], ...]   # optional, summed
  # extrapolate: true                # extend the model linearly outside the grid
  # tex: ...                         # LaTeX token for the norm label N_<tex>
```

`binding_energy` enters the half-off-shell entrance momentum. `norm` is normally
a sampled parameter, anchored first with
[`mrmpy normalize`](06-fitting-and-postprocessing.md#normalization-anchoring).
`smear_windows` (declarative `smear_limits`) takes several integration windows,
summed; `extrapolate: true` sets `smear_extrapolate`.

## `model`

The grid and parametrization; maps onto the `MRMModel` constructor keywords.

```yaml
model:
  e_grid: [{start: -0.3, stop: 0.8, step: 1.0e-3}]   # segments are merged
  er_bounds: [-0.3, 0.8]
  energy_frame: cm            # cm | excitation
  parametrization: brune      # brune (recommended for MCMC) | formal
```

- `e_grid`: a list of `{start, stop, step}` (or `{start, n, step}`) segments.
  They are each expanded as `start + step·arange(n)`, concatenated, **rounded to
  `e_grid_decimals` (default 7) and deduplicated**. The rounding makes a
  YAML-declared grid reproducible across platforms — and it is part of the
  [cache-key story](08-numerical-internals.md#the-on-disk-cache), so two grids
  differing only in the last floating-point digit share a cache. The grid must
  cover the data padded by several `sigma_res`; add a second, finer segment
  across any resonance narrower than the spacing.
- `er_bounds`: `(lo, hi)` in `energy_frame`; must contain every sampled
  resonance energy.
- `energy_frame`, `parametrization`, and (optionally) `vertex_boundary`,
  `b_step` map straight onto the constructor.

## `data`

Either a CSV path (relative to the config file) with three columns `E, Y, DY`,
or inline lists.

```yaml
data:
  file: my_reaction.csv        # columns E, Y, DY
# --- or ---
data:
  E:  [0.02, 0.06, 0.10, ...]
  Y:  [1200, 3500, 8200, ...]
  DY: [ 300,  500,  900, ...]
# yield_scale: 1.0             # optional multiplier applied to Y and DY on load
```

## `fit`

Sampler and pipeline settings — all optional, all overridable by CLI flags. The
defaults are the single source of truth in `spec.FIT_DEFAULTS`.

```yaml
fit:
  e_plot: {start: -0.05, stop: 0.35, n: 400}   # grid for the posterior band
  walkers: 0            # 0 -> 4 * (number of sampled parameters)
  max_steps: 5000       # cap on stored steps per walker
  thin_by: 10           # store every thin_by-th proposal
  moves: stretch        # stretch | de | mix
  init: initial         # initial | trf | de   (starting point / global search)
  seed: 42
  central: median       # median | mode  (central estimate reported)
  widths: false         # also derive partial-width posteriors
  labels: plain         # plain (parameter names) | tex (publication LaTeX)
```

The choice sets are `MOVE_NAMES = (stretch, de, mix)`,
`INIT_NAMES = (initial, trf, de)`, `CENTRAL_NAMES = (median, mode)`,
`LABEL_NAMES = (plain, tex)`. See
[Fitting & post-processing](06-fitting-and-postprocessing.md) for what each does.

## `normalization_anchor`

Consumed by `mrmpy normalize`: the reference level(s) whose literature parameters
are trusted, and the energy window they dominate.

```yaml
normalization_anchor:
  ref_levels: [1]         # indices into the levels list (0-based)
  window: [0.20, 0.30]    # MeV
```

`ref_levels` also accepts the literal `all` — treat every declared level as a
reference (e.g. when every resonance is a trusted literature value and only the
overall scale `N` is being fit).

## Priors

A prior is one of two forms:

```yaml
prior: {normal: [mu, sigma]}    # informative: literature values, anchored norms
prior: {uniform: [lo, hi]}      # let the data decide
```

`normal` is a Gaussian; `uniform` is flat on `(lo, hi)`. A parameter **with** a
prior is sampled and contributes to the log-probability; a parameter **without**
one is held fixed. Under the hood, `uniform` priors are handled entirely by the
`(lo, hi)` support check (they add no shape to the likelihood), while `normal`
priors add a `logpdf` term — see [`FitSpec.log_prob`](06-fitting-and-postprocessing.md#the-fitspec).

---

[← The model engine](04-model-engine.md) · [Wiki home](HOME.md) · [Next: Fitting & post-processing →](06-fitting-and-postprocessing.md)
