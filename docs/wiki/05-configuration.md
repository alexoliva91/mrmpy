# 5. The YAML configuration

One file describes one analysis. The commented example is
[`examples/cases/template.yaml`](../../examples/cases/template.yaml).

A parameter with a `prior:` is sampled; a bare number, or a `value:` without a
prior, is fixed. Priors are `{normal: [mean, sigma]}` or `{uniform: [lo, hi]}`.

- [`pairs`](#pairs)
- [`levels`](#levels)
- [`reactions`](#reactions)
- [`datasets`](#datasets)
- [`model`](#model)
- [`fit`](#fit)
- [`normalization_anchor`](#normalization_anchor)
- [`predictions`](#predictions)

## `pairs`

```yaml
pairs:
  entrance: {mass1: 1.0, mass2: 12.0, z1: 1, z2: 6, radius: 4.278, separation_energy: 1.5, tex: p}
  exit:     {mass1: 4.0, mass2: 9.0, z1: 2, z2: 4, radius: 5.0, tex: '\alpha'}
```

The names are free and are used by the other sections. The keys are the
[`Pair` fields](03-data-model.md#pair), plus `tex`, the symbol for plot labels.

## `levels`

```yaml
levels:
  - jpi: 1-
    energy: {value: 0.10, prior: {normal: [0.10, 0.005]}}
    widths:
      - {pair: entrance, l: 1, value: 0.30, prior: {uniform: [0.0, 1.0]}}
      - {pair: exit,     l: 1, value: 0.20, prior: {uniform: [0.0, 1.0]}}
  - jpi: 1-
    energy: -0.05
    widths: [...]
```

| key | meaning |
|-----|---------|
| `jpi`, `energy` | spin-parity and energy, in the model's `energy_frame` |
| `widths` | one entry per channel: `pair`, `l`, optional `s`, `value` |
| `label`, `tex` | name and plot symbol |
| `boundary_level` | `true` on the reference level, only with `M_boundary: ref-level` |
| `interference`, `interference_group` | [interference groups](03-data-model.md#interference-groups) |

A sampled parameter may also have `scatter:`, the spread of the initial walkers
(default 0.001 for energies, 0.01 otherwise).

## `reactions`

```yaml
reactions:
  - {label: thm, entrance: entrance, exit: exit, binding_energy: 2.225}
  - {label: direct, entrance: entrance, exit: exit, observable: sfactor}
```

See the [`Reaction` fields](03-data-model.md#reaction).

## `datasets`

```yaml
datasets:
  - label: run1
    reaction: thm
    sigma_res: 0.020
    norm: {value: 1.2e4, prior: {normal: [1.2e4, 6.0e2]}}
    data: {file: data/thm.csv}          # columns E, Y, DY
  - label: direct1
    reaction: direct
    norm: {value: 1.0, prior: {normal: [1.0, 0.08]}}
    data: {file: data/direct.csv}
```

| key | meaning |
|-----|---------|
| `label`, `reaction` | unique name; label of the reaction measured |
| `data` | `{file: ...}`, relative to this file, with columns E, Y, DY and any header line starting with `#`; or inline `E:`, `Y:`, `DY:`; optional `yield_scale:`. Without `data` the curve is only plotted, and `norm` and `de` must be fixed |
| `norm` | scale of the model |
| `sigma_res` | resolution, 1σ in MeV, or a list of `{window: [lo, hi], sigma: s}` |
| `de` | energy offset, fixed (default 0) or with a prior |
| `angle` | c.m. angle in degrees, for `dsigma` |
| `exit_momentum` | `false` (default; $k_f^0, \mu_f^0$) or `true` (opt-in convention multiplying by $k_f / \mu_f$; `hoes` only) |
| `likelihood`, `poisson_gate` | `gaussian` (default) or `poisson` |
| `smear_windows`, `extrapolate` | convolution windows `[[lo, hi], ...]`; linear extension beyond the grid |
| `e_plot`, `tex` | plot energies `{start, stop, n}`; symbol for the normalization |

## `model`

```yaml
model:
  e_grid:
    - {start: -0.3, stop: 0.8, step: 1.0e-3}
    - {start: 0.24, stop: 0.26, step: 1.0e-4}    # finer, across a narrow level
  er_bounds: [-0.3, 0.8]
  parametrization: brune
```

| key | meaning |
|-----|---------|
| `e_grid` | segments, merged. One grid for all datasets: cover their range plus several `sigma_res`, with steps smaller than the narrowest level |
| `er_bounds` | range that contains every sampled level energy |
| `energy_frame` | `cm` (default) or `excitation` |
| `parametrization` | `formal` (default) or `brune` (recommended) |
| `interference` | `true` (default) or `false` |
| `M_boundary`, `M_penetrability`, `M_coulomb` | [transfer amplitude](01-physics.md#the-transfer-amplitude) |
| `e_grid_decimals` | rounding of the grid energies (7) |
| `b_step`, `cache`, `level_matrix`, `form_factor`, `form_factor_e_ref` | [engine options](04-model-engine.md#options), rarely needed |

Data outside the grid are an error. Too little padding for the resolution gives
a warning when it would change the fit.

## `fit`

All optional; command-line flags take precedence.

| key | default | meaning |
|-----|---------|---------|
| `e_plot` | | plot energies `{start, stop, n}` |
| `walkers` | 0 | 0 means 4 × number of parameters |
| `max_steps` | 5000 | maximum stored steps |
| `thin_by` | 10 | store every n-th step |
| `tau_factor` | 10 | converged when the stored steps exceed this many autocorrelation times |
| `burn_tau`, `thin_tau` | 3.0, 0.5 | burn-in and thinning, in autocorrelation times |
| `moves` | `stretch` | `stretch`, `de`, `mix` |
| `init` | `initial` | start from the declared values (`initial`), a least-squares fit (`trf`) or a global search (`de`) |
| `seed` | 42 | |
| `central` | `median` | `median` or `mode` |
| `widths` | `false` | also derive widths and ANCs |
| `anc` | `tilde` | `tilde` or `plain`, see [ANCs](01-physics.md#sub-threshold-levels-and-ancs) |
| `labels` | `plain` | `plain` or `tex` |
| `yscale` | `linear` | `linear` or `log`, for the band plot |
| `plot_frame` | `cm` | `cm` or `excitation`, energy axis of the band plot |
| `plot_levels` | `false` | show the level energies on the band plot |
| `skip_trf` | `false` | skip the initial least-squares fit |
| `M_coulomb_check`, `M_coulomb_warn` | `true`, 0.30 | report the ratio of `C_l` to `M_l`; warning threshold |

## `normalization_anchor`

```yaml
normalization_anchor:
  ref_levels: [1]         # positions in the levels list, from 0; or "all"
  window: [0.20, 0.30]    # MeV
```

Used by [`mrmpy normalize`](06-fitting-and-postprocessing.md#normalization).

## `predictions`

```yaml
predictions:
  - label: extrapolation
    entrance: entrance
    exit: exit
    observable: angle_integrated      # cross section and S-factor; or hoes, with binding_energy
    energy: {low: 0.0, high: 1.5, step: 0.005}
    sigma_res: 0.01                   # optional; also smear_windows, extrapolate
    frame: cm                         # or excitation
```

Curves without data, evaluated over the posterior by
[`mrmpy calculate`](06-fitting-and-postprocessing.md#predictions).
