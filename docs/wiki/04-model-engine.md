# 4. The model engine (`MRMModel`)

[← The data model](03-data-model.md) · [Wiki home](HOME.md) · [Next: The YAML configuration →](05-configuration.md)

`mrmpy.model.MRMModel` is the **only** model class in the package and *is* the
general **N-level / N-channel** engine. It assembles the `J^pi` level matrices,
inverts the full level matrix, sums over an arbitrary channel list per group,
applies the THM vertex, and smears. This page is the complete reference to its
construction and methods; the physics it evaluates is on
[The physics](01-physics.md).

**Contents**

- [Construction](#construction)
- [Constructor parameters](#constructor-parameters)
- [What happens at construction time](#what-happens-at-construction-time)
- [Evaluating the cross section](#evaluating-the-cross-section)
- [Addressing the parameter vector](#addressing-the-parameter-vector)
- [Formal ↔ Brune conversion](#formal--brune-conversion)
- [Derived quantities](#derived-quantities)
- [Method reference](#method-reference)

---

## Construction

```python
from mrmpy import MRMModel

model = MRMModel(
    levels,                     # list[Level]
    reactions,                  # list[Reaction] or a single Reaction
    e_grid,                     # 1-D strictly increasing array (entrance c.m., MeV)
    energy_frame="cm",          # "cm" | "excitation"
    er_bounds=(-1.0, 2.0),      # (lo, hi) in energy_frame
    b_step=0.002,               # boundary-spline node spacing (MeV)
    parametrization="formal",   # "formal" | "brune"
    vertex_boundary="per_level",# "per_level" | "ref"  (Brune only)
    validate_channels=True,
    cache=True, cache_dir=None,
)
```

## Constructor parameters

| parameter | meaning |
|-----------|---------|
| `levels` | the R-matrix levels; each carries its `J^pi`, energy, per-channel reduced widths and an optional interference `group` |
| `reactions` | the measured entrance→exit cross sections. A bare `Reaction` is wrapped in a list. **The first reaction's entrance pair defines the internal entrance-c.m. frame.** |
| `e_grid` | the entrance-c.m. energy grid for the *unsmeared* cross section. Must be strictly increasing with ≥ 2 points. It must cover the data padded by several `sigma_res`. |
| `energy_frame` | frame of `Level.energy` and `er_bounds`: `"cm"` (entrance c.m.) or `"excitation"` (compound-nucleus excitation). See [energy frames](03-data-model.md#energy-frames). |
| `er_bounds` | the `(lo, hi)` range, in `energy_frame`, over which the boundary-constant interpolants `B = S(E_R)` must be valid. **It must contain every sampled resonance energy** or the model raises when evaluating a boundary constant outside it. |
| `b_step` | node spacing (MeV) of the boundary-spline window used to interpolate `S_l(E_R)` at arbitrary resonance energies |
| `parametrization` | `"formal"` (default) or `"brune"` — see [The physics](01-physics.md#formal-vs-brune-parametrization) |
| `vertex_boundary` | Brune-only THM-vertex boundary: `"per_level"` (default, each vertex uses `B = S_i(er_mu)`) or `"ref"` (all vertices use the first level, making σ exactly equal to formal mode) |
| `validate_channels` | reject channels violating the angular-momentum/parity selection rules (active only when the pairs carry fragment spins) |
| `cache`, `cache_dir` | cache the expensive shift/penetrability tables on disk (default location `~/.cache/mrmpy`) |

Invalid `parametrization`, `vertex_boundary`, `energy_frame`, an empty reaction
list, or a non-increasing `e_grid` all raise `ValueError` at construction.

## What happens at construction time

The constructor does all the parameter-independent work up front so that later
`model(theta, E)` calls are cheap:

1. **Assembles the `J^pi` groups** from the flat level list (levels sharing
   `(group, J^pi)` interfere; see [interference groups](03-data-model.md#interference-groups)).
2. **Collects the pairs** from the levels' channels and the reactions, and their
   energy offsets (differences of separation energies).
3. **Builds/loads the per-pair shift and penetrability tables**
   (`ChannelTables`) on each pair's channel-frame grid, applying the
   `closed_channel="zero"` rule (P = 0 below threshold) where requested. This is
   the slow step on a first run; afterwards it loads the on-disk cache.
4. **Precomputes the THM form-factor ingredients** per reaction: the spherical
   Bessel functions `j_l(rho)` and `rho·dj_l/drho` at the half-off-shell
   momentum, the exit flux factor `k_f`, and the reduced mass `mu_f`. It raises
   if `E + binding_energy` is negative anywhere on the grid (the off-shell
   momentum would be undefined).

## Evaluating the cross section

Three methods, in increasing order of "finished-ness":

```python
raw   = model.unsmeared(theta, reaction=0)   # unsmeared, UN-normalised, on e_grid
y     = model.smeared(theta, e_out, reaction=0)  # smeared AND normalised, at e_out
y     = model(theta, e_out, reaction=0)      # __call__ == smeared()
```

- **`unsmeared(theta=None, reaction=0)`** returns the raw HOES cross section on
  the model's own `e_grid`, without the `norm` factor. With `theta=None` it uses
  `theta0()`. This is where the level matrix is inverted and the coherence sums
  are done.
- **`smeared(theta, e_out, reaction=0)`** convolves the unsmeared curve with the
  reaction's Gaussian resolution (over each `smear_limits` window, summed), then
  multiplies by the reaction's `norm`. If `sigma_res == 0` it simply
  interpolates the raw curve onto `e_out`. Returns the value(s) at `e_out`.
- **`__call__`** is an alias for `smeared` — this is what you pass data energies
  to, and what a likelihood calls.

`reaction` selects which reaction to evaluate: an integer index, a `Reaction`
object, or its `label` string.

## Addressing the parameter vector

See [the parameter vector](03-data-model.md#the-parameter-vector) for the layout.
The full set of accessors:

| method | returns |
|--------|---------|
| `theta0()` | the initial parameter vector from the declared level energies, widths and norms |
| `n_params` | length of `theta` (property) |
| `param_names` | list of human-readable names, one per `theta` entry (property) |
| `param_index(level, channel=None)` | flat index of a level parameter. `channel`: `None`/`"E"`/`"er"` → energy; an `int` → channel index; a `(pair, l[, s])` key → that width |
| `norm_index(reaction=0)` | flat index of a reaction's `norm` |
| `level_position(level)` | `(group_index, level_index)` of a `Level` (or pass an explicit tuple through) |
| `channel_index(level, channel)` | position of a channel in the level's group channel list — i.e. the column into an `observed_widths` row |

`level` is a user `Level` object *or* an explicit `(group_index, level_index)`
tuple; `channel` is an `int` index or a `(pair, l[, s])` key.

## Formal ↔ Brune conversion

```python
theta_phys   = model.to_physical(theta_formal)   # formal -> physical (Brune)
theta_formal = model.to_formal(theta_phys)        # the inverse
```

These convert an existing parameter vector between the two parametrizations
(see [The physics](01-physics.md#formal-vs-brune-parametrization)). Single-level
groups pass through unchanged; multi-level groups go through the Brune transform
in [`brune.py`](08-numerical-internals.md#the-brune-transform). The conversion
maps *declared frame → declared frame*, so you can convert a formal-mode fit's
output straight into physical parameters for reporting. The round trip is the
identity to numerical precision (checked in the test suite).

## Derived quantities

These are **post-processing** helpers — they use the exact (slow) mpmath Coulomb
primitives by default and are not meant to be called inside a likelihood.

### `observed_widths(theta=None, fast=False)`

The observed partial widths per `(group, level, channel)`, in MeV, with the full
all-channel **Thomas factor**:

```
Gamma_c = 2 P_c(E_R) gamma_c^2 / (1 + sum_c' gamma_c'^2 · dS_c'/dE)
```

Returns a nested list: over groups, then over levels, then a per-channel object
array (complex where the penetrability is the analytically continued
below-threshold one). With `fast=True` it uses the cached spline derivative and
interpolated penetrability instead of exact mpmath evaluations.

> **Why widths are derived by transforming samples, not summaries.** The width
> formula is a non-affine, multivariate function of correlated parameters, so
> posterior summaries do **not** commute with it: plugging the median of the
> amplitudes into the formula does *not* give the median width. The
> post-processing pipeline therefore pushes **every retained chain sample**
> through `observed_widths` and summarizes the transformed samples — see
> [Fitting & post-processing](06-fitting-and-postprocessing.md#partial-width-posteriors).

### `anc2(level, channel, theta=None)`

The squared asymptotic normalization coefficient (fm⁻¹) of a **sub-threshold**
level in a bound channel, computed from the exact Whittaker function:

```python
model.anc2(level, (pair, l), theta)   # -> float
```

`level` is a `Level` (or `(group_index, level_index)`); `channel` is the bound
channel's index or `(pair, l[, s])` key. It raises if the channel energy is not
negative (the ANC is only defined for a bound channel).

## Method reference

A compact index of the public surface of `MRMModel`:

| member | kind | one-line description |
|--------|------|----------------------|
| `unsmeared(theta=None, reaction=0)` | method | unsmeared, unnormalised cross section on `e_grid` |
| `smeared(theta, e_out, reaction=0)` | method | normalised, resolution-smeared cross section at `e_out` |
| `__call__(theta, e_out, reaction=0)` | method | alias for `smeared` |
| `theta0()` | method | initial parameter vector |
| `n_params` | property | length of `theta` |
| `param_names` | property | human-readable names for every `theta` entry |
| `param_index(level, channel=None)` | method | flat index of a level parameter |
| `norm_index(reaction=0)` | method | flat index of a reaction norm |
| `level_position(level)` | method | `(group_index, level_index)` of a level |
| `channel_index(level, channel)` | method | column of a channel in a group's channel list |
| `to_physical(theta)` | method | formal → Brune parameter conversion |
| `to_formal(theta)` | method | Brune → formal parameter conversion |
| `observed_widths(theta=None, fast=False)` | method | Thomas-corrected observed partial widths |
| `anc2(level, channel, theta=None)` | method | squared ANC of a sub-threshold bound channel |
| `groups` | attribute | the assembled `JGroup`s |
| `pairs` | attribute | the inferred `Pair`s |
| `reactions` | attribute | the `Reaction` list |
| `e_grid` | attribute | the entrance-c.m. grid |
| `parametrization`, `vertex_boundary`, `energy_frame` | attributes | the mode switches |

---

[← The data model](03-data-model.md) · [Wiki home](HOME.md) · [Next: The YAML configuration →](05-configuration.md)
