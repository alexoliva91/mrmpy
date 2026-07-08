# 3. The data model

[← Installation & quick start](02-installation-and-quickstart.md) · [Wiki home](HOME.md) · [Next: The model engine →](04-model-engine.md)

mrmpy's vocabulary is borrowed from AZURE2, so if you have used AZURE2 the
objects will feel familiar. There are four user-facing data classes, all defined
in [`mrmpy/channels.py`](../../src/mrmpy/channels.py), plus one flat parameter
vector. This page documents each in full.

**Contents**

- [Overview](#overview)
- [`Pair`](#pair) — a particle pair
- [`Channel`](#channel) — a partial channel
- [`Level`](#level) — an R-matrix level
- [`Reaction`](#reaction) — a measured cross section
- [The parameter vector `theta`](#the-parameter-vector)
- [Interference groups](#interference-groups)
- [Energy frames](#energy-frames)
- [Selection rules](#selection-rules-and-helpers)

---

## Overview

```
Pair(m1, m2, z1, z2, radius, spin/parity, separation_energy, closed_channel, name)
Channel(pair, l, s)               # one partial channel (assembled by the model)
Level(jpi, energy, widths={(pair, l): gamma, ...}, group, scale, label)
Reaction(entrance, exit, binding_energy, norm, sigma_res, ...)  # one measured reaction
MRMModel(levels, reactions, e_grid, energy_frame="cm"|"excitation", ...)
```

You declare **pairs**, **levels** and **reactions**; the model assembles the
`Channel`s and the `J^pi` level matrices for you. Pairs are **inferred** from the
levels' widths and the reactions — there is no separate pair registry to keep in
sync.

---

## `Pair`

A two-body particle pair `a = x + y` (AZURE2 `PPair`), carrying kinematics
**and** a threshold. It is a frozen dataclass.

```python
Pair(mass1, mass2, z1, z2, radius,
     spin1=None, parity1=None, spin2=None, parity2=None,
     separation_energy=0.0, excitation_energy=0.0,
     closed_channel="continue", name=None)
```

| field | meaning |
|-------|---------|
| `mass1`, `mass2` | fragment masses in amu |
| `z1`, `z2` | fragment charges in units of e (`0` for a neutron) |
| `radius` | channel radius in fm (a common choice is `r0 (A1^(1/3) + A2^(1/3))`, `r0 ≈ 1.3` fm) |
| `spin1/parity1/spin2/parity2` | *optional* fragment spins/parities; supplying both fragments' spins turns on selection-rule validation |
| `separation_energy` | places the pair's threshold; **only differences between pairs matter** (see below) |
| `excitation_energy` | optional residual excitation energy, added to `separation_energy` |
| `closed_channel` | below-threshold penetrability rule: `"continue"` (analytic continuation, default) or `"zero"` (P = 0 below threshold, the usual AZURE2 convention) |
| `name` | optional label used in parameter names and plots |

**Only differences between pairs enter a calculation.** For an entrance-c.m.
energy `E_in`, the channel energy of pair `p` is
`E_in + (S_in + X_in) − (S_p + X_p)`, and the reaction Q-value is `S_in − S_exit`.
The standard convention is `entrance.separation_energy = Q`,
`exit.separation_energy = 0`. Never pass an absolute separation energy expecting
it to matter on its own.

The fragment spins/parities/energies do **not** enter the Coulomb tables, so
setting them leaves the on-disk cache key unchanged.

**Derived quantities** (properties and methods):

| member | returns |
|--------|---------|
| `mu` | reduced mass in MeV/c² |
| `i1i2_factor` | spin statistical factor `(2 I1+1)(2 I2+1)`, or `None` if spins unset (exposed for documentation; it is folded into `norm`, not computed) |
| `k(e)` | wave number (fm⁻¹) at channel energy `e`, complex below threshold |
| `eta(e)` | Sommerfeld parameter, complex below threshold |
| `kappa(e)` | `|k|` for bound (negative) channel energy, fm⁻¹ |
| `eta_bound(e)` | bound-state Sommerfeld parameter `alpha Z1 Z2 mu / (hbar c kappa)` |

## `Channel`

One partial channel `c = (pair, l, s)` (AZURE2 `AChannel`). A frozen dataclass,
usually **assembled by the model** rather than built by hand.

```python
Channel(pair, l, s=0.0)
```

### Channel spin is a label

The channel spin `s` only *labels* otherwise-degenerate channels: the shift
function `S_l` and penetrability `P_l` depend on the pair kinematics and `l`
**alone, never on `s`**. Two channels differing only in `s` are distinct fit
parameters (a level can carry a different reduced width to each) but share the
same radial table. This is exactly what LS coupling requires — see
[`docs/SPIN_FORMALISM.md` §1](../SPIN_FORMALISM.md).

## `Level`

One R-matrix level (AZURE2 `ALevel`), tagged with its `J^pi`. A mutable
dataclass.

```python
Level(jpi, energy, widths, group=None, scale=1.0, label=None)
```

| field | meaning |
|-------|---------|
| `jpi` | `"3/2+"`, `"1-"`, … or a `(J, parity)` tuple (parse via [`parse_jpi`](#selection-rules-and-helpers)) |
| `energy` | resonance energy, interpreted in the model's [`energy_frame`](#energy-frames); negative = sub-threshold |
| `widths` | `{(pair, l): gamma}` or `{(pair, l, s): gamma}` — the reduced-width amplitude (MeV^½) in each channel the level couples to. Channels not listed have zero width. **The sign of the amplitude carries the interference phase.** |
| `group` | interference tag. `None` (default) → the level is independent (its own 1×1 matrix). Levels sharing a non-`None` tag interfere through one level matrix and must share `J^pi`. |
| `scale` | fixed multiplicative factor on this level's group contribution |
| `label` | optional name used for parameter labels |

## `Reaction`

One measured entrance→exit cross section (AZURE2 `ESegment`). A mutable
dataclass.

```python
Reaction(entrance, exit, binding_energy,
         norm=1.0, sigma_res=0.0,
         smear_limits=None, smear_extrapolate=False, label=None)
```

| field | meaning |
|-------|---------|
| `entrance`, `exit` | `Pair` objects. These are **roles**, not fixed identities — several reactions can share one level list, each with its own binding energy and normalization. |
| `binding_energy` | binding energy of the transferred particle in the Trojan Horse nucleus, entering the half-off-shell momentum `p = sqrt(2 mu_in (E_in + binding_energy))` |
| `norm` | overall yield normalization (a fit parameter; anchor it with [`mrmpy normalize`](06-fitting-and-postprocessing.md#normalization-anchoring)) |
| `sigma_res` | Gaussian energy resolution, 1σ in MeV (`0` → no smearing) |
| `smear_limits` | one `(lo, hi)` integration window, or a list of windows summed (e.g. to split the convolution around an excluded grid point). Default: the full grid. |
| `smear_extrapolate` | if `True`, the interpolant is extended linearly beyond the grid within the smearing window |
| `label` | optional name used in parameter names / to select the reaction |

## The parameter vector

`theta` is a flat numpy vector laid out as

```
[ per group, per level:  er, *gammas ]  +  [ one norm per reaction ]
```

with `er` in the declared [`energy_frame`](#energy-frames). This is exactly what
an emcee log-probability operates on. **Never index it by hand** — the layout is
an implementation detail and a change to it would break every saved MCMC chain.
Use the model's accessors:

| accessor | returns |
|----------|---------|
| `model.param_index(level, channel)` | flat index of a level parameter. `channel` is `None`/`"E"` for the energy, an `int` channel index, or a `(pair, l[, s])` width key |
| `model.norm_index(reaction)` | flat index of a reaction's normalization |
| `model.theta0()` | the initial vector from the declared values |
| `model.param_names` | the human-readable name of every entry (e.g. `2+@0.25.exit_l2`) |
| `model.n_params` | total length of `theta` |

## Interference groups

The model groups levels sharing `(group, J^pi)` into one level matrix; they
interfere coherently. Levels with no shared `group` tag are each independent.
This is assembled by `_assemble_groups` in
[`model.py`](../../src/mrmpy/model.py):

- Levels sharing an interference group **must** share `J^pi` (and `scale`) — a
  mismatch raises a clear error.
- The group's channel list is the **union** of every member level's `(pair, l, s)`
  channels, deterministically ordered by `(pair label, l, s)`.
- A level that lists a subset of the group's channels simply has zero width in
  the rest.

## Energy frames

`Level.energy` (and `er_bounds`) are interpreted in the model's `energy_frame`:

- `"cm"` (default): the entrance-c.m. resonance energy — the reference-notebook
  convention.
- `"excitation"`: the compound-nucleus excitation (absolute
  separation-/excitation-energy) convention used by AZURE2.

The `e_grid` and the data are **always** entrance c.m., regardless of frame. The
cross section is invariant under the frame choice; only the *meaning of the
numbers you type* changes. Internally the engine works in entrance c.m. and
shifts the declared energies by the reference pair's separation energy.

## Selection rules and helpers

Two module-level helpers (also exported from the top-level package) let you work
with `J^pi` and the angular-momentum/parity selection rules:

```python
from mrmpy import parse_jpi, channel_allowed, allowed_channels

parse_jpi("3/2+")                       # -> (1.5, 1)
channel_allowed(J, parity, pair, l, s)  # -> bool (True/validation-skipped if spins unset)
allowed_channels(J, parity, pair, l_max=6)  # -> list[Channel] of all allowed (l, s)
```

- `parse_jpi(jpi)` → `(J: float, parity: int | None)` from `"3/2+"`/`"1-"`/`(J, parity)`.
- `channel_allowed(jr, parity, pair, l, s)` applies the three rules from
  [the physics page](01-physics.md#coherence-rules-and-the-spin-weight); it
  returns `True` (validation skipped) if either fragment spin is unset.
- `allowed_channels(jr, parity, pair, l_max=6)` enumerates every allowed
  `Channel` of a pair for a given `J^pi`.

When a pair carries fragment spins, `MRMModel` validates every channel against
these rules at construction (unless `validate_channels=False`).

---

[← Installation & quick start](02-installation-and-quickstart.md) · [Wiki home](HOME.md) · [Next: The model engine →](04-model-engine.md)
