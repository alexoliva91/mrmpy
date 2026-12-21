# Architecture

For readers of the code. The formulas are in
[the physics](wiki/01-physics.md), the options in
[the configuration](wiki/05-configuration.md).

## Modules

| module | content |
|---|---|
| `channels.py` | `Pair`, `Channel`, `Level`, `Reaction`, selection rules, cached tables |
| `coulomb.py`, `angmom.py` | Coulomb functions and phases; angular-momentum coefficients |
| `brune.py` | formal/Brune parameter conversion |
| `model.py` | `MRMModel`: parameters to cross section |
| `smear.py` | Gaussian resolution |
| `spec.py` | `DataSet`, `FitSpec`: resolution, normalization, likelihood |
| `config.py` | YAML file to `FitSpec` |
| `fit.py`, `normalize.py`, `postprocess.py`, `calculate.py`, `labels.py` | the `mrmpy` commands |
| `azure2.py` | AZURE2 import |

`emcee`, `corner`, `matplotlib` and `h5py` are imported only when a fit needs
them.

## The level matrix and cross section

`_assemble_groups` collects the levels into groups, one level matrix each. The
channels of a group are the union of those of its levels; a level has zero
width in the channels it does not list. `_group_amat` builds and inverts the
matrices on the whole grid. HOES and on-shell reactions use the same inverses
and differ only in the factors at the channel surface.

In Brune mode the conversion to formal parameters requires a positive definite
mass matrix `M`, which implies `|M_ij| <= 1` for every pair of levels.
`MRMModel.domain_report()` gives the eigenvalues and the pairs that violate
this. `to_formal` refuses such a group. The cross section remains valid, but
the widths and ANCs of the levels involved are not physical quantities, and
they are flagged in the tables.

## Evaluation flow

For each parameter vector:

```
ctx = model.eval_context(theta)                 # level matrices, once
for each reaction:  raw = model.raw(theta, reaction, ctx)     # once per reaction
for each dataset:   contract the angle (dsigma)
                    smear at E + de
                    multiply by norm
                    residual = (Y - curve) / DY
```

Datasets that share a reaction share its curve. For direct-reaction `sfactor`
datasets with `sigma_res > 0`, `sigma(E)` is smeared before conversion to `S`,
as described below.

## On-shell observables

`sfactor` is evaluated in log space (`ln(sigma) + ln(E) + 2*pi*eta`), because
`exp(2*pi*eta)` overflows double precision near threshold. When `sigma_res > 0`,
a per-point local log-shift `M_k = max_{|E'-E_k| <= 8*sigma} ln sigma(E')`
stabilizes the Gaussian convolution of `sigma(E)` before converting to `S(E)`.
An S-factor that does not fit in double precision is an error; `S` is 0 where
the cross section itself has underflowed.

`dsigma` follows AZURE2's decomposition into Coulomb, interference and nuclear
terms. Its Legendre coefficients do not depend on the angle and are shared by
all the datasets of a reaction.

## Likelihood

- By default (`likelihood: gaussian`), `log_prob` is the prior plus `-chi2/2`,
  without the normalization constant: its values cannot be compared directly
  between different sets of data.
- `likelihood: poisson` (see [the physics](wiki/01-physics.md#energy-resolution-and-likelihood))
  evaluates `sum_k [N_k ln(w_k m_k) - w_k m_k]` for counts `N_k` and weights
  `w_k`, with `m_k` the model.
- A normal prior is truncated at 6 sigma.
- The errors are independent. A systematic shared by several datasets can only
  be given as separate `norm` priors.

## Grid checks

A query point outside `e_grid` is an error for data and a warning for plots. If
the grid ends too close to the data, the smeared curve is too low there; a
warning is given when the effect exceeds 10% of a data error. For a fitted `de`
the whole prior range is checked.

## Known limitations

- Configurations with several entrance channels have not been compared with
  another code.
- No radiative or external capture.
- The HOES branch is a plane-wave surface model (`r >= R`) without the interior
  (`r < R`) contribution from inside the channel radius.
