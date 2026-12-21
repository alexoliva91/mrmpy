# 3. The data model

You declare pairs, levels and reactions (the physics) and one dataset per
experiment. The model builds the channels and level matrices.

- [`Pair`](#pair)
- [`Channel`](#channel)
- [`Level`](#level)
- [`Reaction`](#reaction)
- [`DataSet`](#dataset)
- [The parameter vector](#the-parameter-vector)
- [Interference groups](#interference-groups)
- [Energy frames](#energy-frames)
- [Selection rules](#selection-rules)

## `Pair`

| field | meaning |
|-------|---------|
| `mass1`, `mass2` | masses (amu) |
| `z1`, `z2` | charges |
| `radius` | channel radius (fm) |
| `separation_energy` | threshold; only differences between pairs matter |
| `excitation_energy` | excitation of the residual nucleus, added to `separation_energy` |
| `spin1`, `parity1`, `spin2`, `parity2` | optional; they turn on the selection rules and are required for on-shell observables |
| `closed_channel` | `"zero"` only (`P_l = 0` below threshold), see [sub-threshold levels](01-physics.md#sub-threshold-levels-and-ancs) |
| `identical` | identical spin-0 fragments (`parity1 == parity2` required): odd `l` excluded unconditionally, Mott symmetrization in elastic `dsigma`, factor 2 in non-elastic reactions |
| `name` | used in parameter names |

The channel energy of pair `p` is `E + S_entrance - S_p`. The usual convention
is `separation_energy = Q` for the entrance pair and 0 for the exit.

Pairs are taken from the levels and reactions.
`Pair.i1i2_factor` is `(2I1+1)(2I2+1)`, the reciprocal of AZURE2's
`GetI1I2Factor`.

## `Channel`

`(pair, l, s)`, built by the model. `S` and `P` depend on the pair and `l`
only; channels that differ in `s` have independent widths.

## `Level`

| field | meaning |
|-------|---------|
| `jpi` | `"3/2+"`, `"1-"` or `(J, parity)` |
| `energy` | in the model's [energy frame](#energy-frames); negative c.m. energy = sub-threshold |
| `widths` | `{(pair, l): gamma}` or `{(pair, l, s): gamma}`, reduced-width amplitudes (MeV^1/2). The sign carries the interference phase |
| `label` | optional name |
| `boundary_level` | reference level for `M_boundary="ref-level"` |
| `interference`, `interference_group` | see [interference groups](#interference-groups) |

## `Reaction`

| field | meaning |
|-------|---------|
| `entrance`, `exit` | the two pairs |
| `binding_energy` | of the Trojan Horse nucleus (`> 0` MeV); required for `hoes`, not allowed otherwise |
| `observable` | `"hoes"` (default), `"sigma"`, `"sfactor"`, `"dsigma"`, see [the physics](01-physics.md#on-shell-observables) |
| `label` | name used by datasets |

Several reactions share one list of levels.

## `DataSet`

One measured curve (`from mrmpy.spec import DataSet`). Several datasets may
measure the same reaction; its curve is computed once and shared.

| field | meaning |
|-------|---------|
| `reaction` | index of the reaction |
| `E`, `Y`, `DY` | data and 1σ errors; all `None` for a curve that is only plotted |
| `label` | unique name |
| `norm` | scale factor applied to the model (AZURE2 scales the data) |
| `sigma_res` | Gaussian resolution, 1σ in MeV; or a list of `{window: [lo, hi], sigma: s}` |
| `de` | energy offset: the model is evaluated at `E + de` |
| `angle` | c.m. angle in degrees, for `dsigma` |
| `exit_momentum` | `False` (default; $k_f^0, \mu_f^0$) or `True` (opt-in convention multiplying by $k_f / \mu_f$; `hoes` only) |
| `likelihood` | `"gaussian"` (default) or `"poisson"`, for counts with `DY = sqrt(N)` up to a scale, within `poisson_gate` (0.03) |
| `smear_limits`, `smear_extrapolate` | convolution window(s); linear extension of the curve beyond the grid |
| `e_plot` | energies for the plotted band |

## The parameter vector

```
theta = [per J^pi group, per level: energy, *widths] + [per dataset: norm, and de if it has a prior]
```

The model owns the first part, `FitSpec` the whole vector. Use the accessors
instead of positions:

| accessor | returns |
|----------|---------|
| `model.param_index(level, channel)` | index of an energy (`"E"`) or of a width (`(pair, l[, s])`) |
| `spec.norm_index(dataset)`, `spec.de_index(dataset)` | index of a dataset's normalization or offset |
| `model.theta0()`, `spec.theta0()` | initial values |
| `model.param_names`, `spec.param_names` | names, e.g. `2+@0.25.exit_l2`, `run1.norm` |

## Interference groups

By default all levels with the same `J^pi` form one group and interfere.

- `interference=False` on the model makes every level independent; `True` or
  `False` on a level overrides the model setting.
- `interference_group="A"` makes a level interfere only with levels of the same
  `J^pi` and tag. A tag together with `interference=False` is an error.

Groups of the same `J^pi` add incoherently. See
[the level matrix](01-physics.md#the-level-matrix) for when this is justified.

## Energy frames

Level energies and `er_bounds` are entrance c.m. energies (`"cm"`, default) or
excitation energies of the compound nucleus (`"excitation"`, as in AZURE2).
The grid and the data are always entrance c.m.

## Selection rules

```python
from mrmpy import parse_jpi, channel_allowed, allowed_channels

parse_jpi("3/2+")                           # (1.5, 1)
channel_allowed(J, parity, pair, l, s)      # True if allowed, or if spins are not set
allowed_channels(J, parity, pair, l_max=6)  # all allowed channels of a pair
```
