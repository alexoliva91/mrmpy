# 9. API reference

[← Numerical internals](08-numerical-internals.md) · [Wiki home](HOME.md)

A compact index of every public symbol, with its signature and a one-line
description. For the narrative explanations, follow the cross-links. Everything
listed under "top-level" is importable directly from `mrmpy`.

**Contents**

- [Top-level package (`mrmpy`)](#top-level-package)
- [Data model (`mrmpy.channels`)](#data-model)
- [The engine (`mrmpy.model`)](#the-engine)
- [Fit specification (`mrmpy.spec`)](#fit-specification)
- [Pipeline & post-processing](#pipeline--post-processing)
- [AZURE2 interop (`mrmpy.azure2`)](#azure2-interop)
- [Numerics](#numerics)

---

## Top-level package

Importable as `from mrmpy import …`:

```python
Pair, Channel, Level, Reaction          # the data model
MRMModel                                 # the engine
ChannelTables                            # cached shift/penetrability tables
channel_allowed, allowed_channels, parse_jpi   # selection-rule helpers
smear_gaussian                           # exact Gaussian smearing
FitSpec, load_config                     # the fit specification / YAML loader
flat, energy_name, width_name            # prior + name helpers
run_fit, anchor_normalization            # the pipeline
replot, compute_widths                   # post-processing
import_azure2_project, update_config_from_azure2, update_config_from_mcmc_chain
```

## Data model

See [The data model](03-data-model.md).

```python
Pair(mass1, mass2, z1, z2, radius, spin1=None, parity1=None,
     spin2=None, parity2=None, separation_energy=0.0,
     excitation_energy=0.0, closed_channel="continue", name=None)
    .mu            # reduced mass (MeV/c^2)
    .i1i2_factor   # (2I1+1)(2I2+1) or None
    .k(e) .eta(e) .kappa(e) .eta_bound(e)   # kinematic quantities at energy e

Channel(pair, l, s=0.0)

Level(jpi, energy, widths, group=None, scale=1.0, label=None)

Reaction(entrance, exit, binding_energy, norm=1.0, sigma_res=0.0,
         smear_limits=None, smear_extrapolate=False, label=None)

parse_jpi(jpi) -> (J, parity)
channel_allowed(jr, parity, pair, l, s) -> bool
allowed_channels(jr, parity, pair, l_max=6) -> list[Channel]
```

## The engine

See [The model engine](04-model-engine.md).

```python
MRMModel(levels, reactions, e_grid, energy_frame="cm",
         er_bounds=(-1.0, 2.0), b_step=0.002,
         parametrization="formal", vertex_boundary="per_level",
         validate_channels=True, cache=True, cache_dir=None)

    # evaluate
    unsmeared(theta=None, reaction=0) -> ndarray     # raw, on e_grid
    smeared(theta, e_out, reaction=0) -> ndarray     # normalised, smeared
    __call__(theta, e_out, reaction=0) -> ndarray    # == smeared

    # parameter vector
    theta0() -> ndarray
    n_params            # property
    param_names         # property
    param_index(level, channel=None) -> int
    norm_index(reaction=0) -> int
    level_position(level) -> (gi, li)
    channel_index(level, channel) -> int

    # parametrization conversion
    to_physical(theta) -> ndarray
    to_formal(theta) -> ndarray

    # derived (post-processing; exact by default)
    observed_widths(theta=None, fast=False) -> nested list
    anc2(level, channel, theta=None) -> float
```

## Fit specification

See [The FitSpec](06-fitting-and-postprocessing.md#the-fitspec).

```python
FitSpec(name, model, data, priors, e_plot, mask_overrides=None,
        curve=None, config_path=None, tag=None, fit_options=None,
        anchor=None, tex_labels=None)
    .FREE .FREE_IDX .LO .HI .INITIAL .MASK   # free-parameter plumbing
    .E .Y .DY                                 # the data
    full(theta_free) -> ndarray               # free -> full theta
    curve(theta, e_out) -> ndarray
    log_prior(theta_free) -> float
    log_prob(theta_free) -> float             # the emcee target
    tex_label_maps() -> dict

flat(lo, hi)                       # a uniform prior (scipy frozen dist)
energy_name(model, level) -> str
width_name(model, level, pair) -> str

load_config(path) -> FitSpec

# shared defaults (single source of truth)
FIT_DEFAULTS   # dict of pipeline option defaults
MOVE_NAMES = ("stretch", "de", "mix")
INIT_NAMES = ("initial", "trf", "de")
CENTRAL_NAMES = ("median", "mode")
LABEL_NAMES = ("plain", "tex")
```

## Pipeline & post-processing

See [Fitting & post-processing](06-fitting-and-postprocessing.md).

```python
run_fit(config, *, outdir=None, procs=None, quick=False, plot_only=False,
        walkers=None, max_steps=None, thin_by=None, moves=None, init=None,
        seed=None, central=None, widths=None, labels=None) -> dict

anchor_normalization(config, ref_levels=None, window=None,
                     plot_path=None, verbose=True) -> dict
    # -> {"n", "sigma_n", "chi2", "n_points"}

replot(config, *, outdir, procs=None, central=None, labels=None)

compute_widths(config, *, outdir, procs=None, central=None,
               exact=False, labels=None)
```

## AZURE2 interop

See [AZURE2 interoperability](07-azure2-interop.md).

```python
import_azure2_project(azr, out=None, overwrite=False)

update_config_from_azure2(parameters, config, *, out=None, tol=1e-3,
                          prior_frac=None, prior_floor=0.0,
                          energy_prior_sigma=None)

update_config_from_mcmc_chain(chain, config, *, out=None, azr=None,
                              parameters=None, labels=None,
                              discard=0, thin=1)
```

## Numerics

See [Numerical internals](08-numerical-internals.md).

```python
# mrmpy.smear
smear_gaussian(x_grid, y_grid, x_out, sigma, limits=None, extrapolate=False)

# mrmpy.coulomb  (arbitrary-precision, slow; table building only)
coulomb_F(l, k, eta, r)          coulomb_G(l, k, eta, r)
shift_open(l, k, eta, r)         penetration(l, k, eta, r)
whittaker_W(l, eta_b, rho)       whittaker_dW(l, eta_b, rho)
shift_bound(l, kappa, eta_b, r)
DPS = 30                          # working precision (part of the cache key)

# mrmpy.brune
formal_to_physical(ers, gammas, shifts, b_c, tol=1e-13, maxiter=200)
physical_to_formal(ers, gammas, shifts, b_c)

# mrmpy.channels.ChannelTables
ChannelTables(pair, ls, e_grid, b_grid, cache=True, cache_dir=None)
    shift_interp(l, e)           shift_interp_deriv(l, e)
    shift_exact(l, e)            penetration_exact(l, e)

# mrmpy.constants
HBARC = 197.3    AMU = 931.5    ALPHA_FS = 1/137
```

---

[← Numerical internals](08-numerical-internals.md) · [Wiki home](HOME.md)
