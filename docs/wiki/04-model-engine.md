# 4. The model engine

`MRMModel` assembles and inverts the level matrices and returns the cross
section of each reaction. Resolution and normalization are applied by
[`FitSpec`](06-fitting-and-postprocessing.md#fitspec).

## Options

| argument | meaning |
|-----------|---------|
| `levels`, `reactions` | the entrance pair of the first reaction defines the c.m. frame |
| `e_grid` | increasing c.m. energy grid; must cover the data plus several `sigma_res` |
| `energy_frame` | `"cm"` or `"excitation"` |
| `er_bounds` | range that contains every sampled level energy |
| `parametrization` | `"formal"` (default) or `"brune"` |
| `interference` | default of the per-level flag (`True`) |
| `M_boundary`, `M_penetrability`, `M_coulomb` | [transfer amplitude](01-physics.md#the-transfer-amplitude) |
| `validate_channels` | apply the selection rules (`True`; even-`l` for `identical=True` is always enforced) |
| `cache`, `cache_dir` | table cache, default `~/.cache/mrmpy` |
| `b_step` | spacing of the shift-function spline (0.002 MeV) |
| `level_matrix` | `"invert"` (default) or `"solve"`, HOES-only models |
| `form_factor`, `form_factor_e_ref` | `"frozen"` and `"envelope"` are diagnostic-only test variants of `M_l` (emit a warning; never use for physical fits) |

The first construction for a set of pairs and grids computes the Coulomb
tables; later ones load them.

## Evaluation

```python
y   = model(theta, E, reaction=0)            # interpolated at E
ctx = model.eval_context(theta)              # level matrices, shared by all reactions
raw = model.raw(theta, reaction=0, ctx=ctx)  # curve on e_grid (Legendre coefficients for dsigma)
y   = model.unsmeared(theta, reaction=0, ctx=ctx, angle=None)   # as raw, at an angle for dsigma
```

`reaction` is an index, a label or a `Reaction`. Pass `ctx` to evaluate several
reactions without inverting the matrices again.

## Derived quantities

```python
model.to_physical(theta)                  # formal -> Brune parameters
model.to_formal(theta)                    # Brune -> formal
model.observed_widths(theta)              # [group][level][channel], MeV
model.anc2(level, (pair, l), theta)       # C~^2 of a bound channel, fm^-1
model.anc2(level, (pair, l), theta, convention="plain")    # C^2
model.domain_report()                     # validity of the formal conversion, per group
```

The widths and ANCs use exact Coulomb functions and are slow; do not call them
in a likelihood. `observed_widths(theta, fast=True)` uses the tables.

`help(mrmpy.MRMModel)` lists all methods.
