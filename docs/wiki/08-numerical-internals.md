# 8. Numerical internals

[← AZURE2 interoperability](07-azure2-interop.md) · [Wiki home](HOME.md) · [Next: API reference →](09-api-reference.md)

This page documents the low-level numerical machinery: the Coulomb functions,
the exact smearing, the Brune transform, the cached shift/penetrability tables,
and the physical constants. You do not need any of this to run a fit, but it is
where the physics of [page 1](01-physics.md) becomes floating-point.

**Contents**

- [Physical constants](#physical-constants)
- [Coulomb functions (`coulomb.py`)](#coulomb-functions)
- [Shift and penetrability tables (`channels.ChannelTables`)](#the-shift-and-penetrability-tables)
- [The on-disk cache](#the-on-disk-cache)
- [Smearing (`smear.py`)](#smearing)
- [The Brune transform (`brune.py`)](#the-brune-transform)

---

## Physical constants

`mrmpy.constants` holds three values, chosen to match the reference Mathematica
notebook so results are bit-comparable:

```python
HBARC    = 197.3          # MeV fm
AMU      = 931.5          # MeV / c^2
ALPHA_FS = 1.0 / 137.0    # fine-structure constant
```

Override at your own risk — they are baked into the validation.

## Coulomb functions

`mrmpy.coulomb` provides scalar, arbitrary-precision (`mpmath`) implementations
following exactly the reference-notebook expressions. These are **slow** and are
used only to precompute tables on a fixed grid — nothing here is called inside an
MCMC likelihood.

| function | returns |
|----------|---------|
| `coulomb_F(l, k, eta, r)` | regular Coulomb function `F_l(eta, k r)` from its ₁F₁ representation; `k` (and `eta`) may be complex |
| `coulomb_G(l, k, eta, r)` | irregular Coulomb function `G_l(eta, k r)` from the Tricomi U function; complex `k` allowed |
| `shift_open(l, k, eta, r)` | R-matrix shift function `S_l(E) = rho (F F' + G G') / (F² + G²)` for `E > 0` |
| `penetration(l, k, eta, r)` | penetrability `P_l(E) = k r / (F² + G²)`; purely imaginary for `E < 0` when passed `k = i·kappa` |
| `whittaker_W(l, eta_b, rho)` | Whittaker function `W(rho) = (2 rho)^{l+1} e^{-rho} U(1+l+eta_b, 2l+2, 2 rho)` |
| `whittaker_dW(l, eta_b, rho)` | its derivative `dW/drho` |
| `shift_bound(l, kappa, eta_b, r)` | below-threshold shift function `S_l(E<0) = kappa r · W'/W` |

**Complex wave numbers are how the below-threshold continuation works.** For
`E < 0` the principal branch `k = i·kappa` is passed through the *same* ₁F₁/U
expressions; `F` and `G` come out real and the penetrability comes out purely
imaginary, so the combination `S − B + i P` is real below threshold — exactly the
analytic continuation Mathematica performs.

Two numerical conventions are copied faithfully from the notebook: a small
epsilon `_EPS_B = 1e-7` is added to the `2(l+1)` parameter of the hypergeometric
functions, and the internal precision is `DPS = 30` decimal digits. `DPS` is part
of the [cache key](#the-on-disk-cache); any *other* numerical change here must be
accompanied by a bump of `_CACHE_VERSION` in `channels.py`, or stale cached
tables would be served silently.

## The shift and penetrability tables

`mrmpy.channels.ChannelTables` precomputes `S_l(E)` and `P_l(E)` for one pair on
two grids:

- `e_grid` — the channel-frame energy grid the cross section is evaluated on;
- `b_grid` — a wider grid for a smooth cubic-spline interpolant of `S_l`, used to
  evaluate boundary constants `B = S_l(E_R)` at arbitrary resonance energies.

```python
ChannelTables(pair, ls, e_grid, b_grid, cache=True, cache_dir=None)
```

Key methods:

| method | returns |
|--------|---------|
| `shift_interp(l, e)` | smooth interpolant of `S_l(E)` (raises if `e` is outside `b_grid` — a silent spline extrapolation would corrupt a likelihood) |
| `shift_interp_deriv(l, e)` | the derivative `dS_l/dE` of that interpolant |
| `shift_exact(l, e)` | exact (mpmath) `S_l(E)`, slow — post-processing only |
| `penetration_exact(l, e)` | exact (mpmath) `P_l(E)`, slow — post-processing only |

The arrays `S[l]` and `P[l]` hold the tabulated values on `e_grid`. Building
requires many mpmath evaluations (the slow first-run cost).

## The on-disk cache

Because building the tables is expensive, `ChannelTables` caches them at
`~/.cache/mrmpy/tables_<key>.npz` (or `$XDG_CACHE_HOME/mrmpy`, or an explicit
`cache_dir`). The cache is:

- **Keyed by** (`ChannelTables._cache_key`) the cache-format version, the mpmath
  precision `DPS`, the pair's mass/charge/radius, the orbital list, and the raw
  bytes of `e_grid` and `b_grid`. Crucially, pair spins/parities/energies do
  **not** enter the key — they don't affect the Coulomb tables — so setting them
  costs nothing.
- **Written atomically** (temp file + `os.replace`), so a concurrent reader — for
  example another pool worker building the same model — never sees a half-written
  archive.
- **Self-healing**: a corrupt or partially written archive is treated as a cache
  miss and rebuilt.

> `_cache_key` is load-bearing. Changing what feeds it (grid construction, pair
> fields) silently invalidates every user's on-disk cache and forces a slow
> rebuild with no error. This is why the config layer rounds grids to a fixed
> number of decimals — so a YAML-declared grid is reproducible to the byte.

## Smearing

`mrmpy.smear.smear_gaussian` convolves the piecewise-linear interpolant of a
gridded curve with a Gaussian — **exactly**, with no quadrature.

```python
smear_gaussian(x_grid, y_grid, x_out, sigma, limits=None, extrapolate=False)
```

The integral of a linear segment `(a + b·x)` times `Normal(x_out, sigma)` has a
closed form in terms of the normal CDF (`scipy.special.ndtr`) and PDF, so the
whole convolution is a couple of vectorised array operations. It reproduces
Mathematica's high-precision `NIntegrate` of the linear interpolant to machine
precision.

- `limits=(lo, hi)` sets the integration window (default: the grid extent).
- `extrapolate=True` extends the interpolant linearly beyond the grid using the
  edge segments' slopes (what Mathematica's order-1 interpolation does);
  otherwise the integrand is truncated at the grid edges.

`MRMModel.smeared` calls this once per `smear_limits` window and sums the results.

## The Brune transform

`mrmpy.brune` implements the parameter transformations of Brune (2002), used by
`MRMModel.to_physical` / `to_formal`.

| function | does |
|----------|------|
| `formal_to_physical(ers, gammas, shifts, b_c, tol=1e-13, maxiter=200)` | solves Brune's nonlinear eigenvalue problem (Eq. 13) by fixed-point iteration, tracking the eigenvalue closest to each level's previous iterate |
| `physical_to_formal(ers, gammas, shifts, b_c)` | builds the symmetric matrices M and N (Eqs. 20–21) and solves the generalized eigenproblem `N b = E M b` (Eq. 24) |

Channels are represented by callables `S_c(E)` returning the shift function as a
function of the entrance-frame energy (any constant offset such as the Q-value is
absorbed in the callable). Both routines fix the arbitrary eigenvector signs so
each transformed level resembles its input counterpart, keeping the widths
continuous. `physical_to_formal` refuses degenerate energies (the transform is
ill-conditioned there); the same pairwise algebra inside the model
(`_stilde`) instead takes the smooth `S'(E)` limit, because an MCMC likelihood
must stay continuous as two sampled energies cross.

---

[← AZURE2 interoperability](07-azure2-interop.md) · [Wiki home](HOME.md) · [Next: API reference →](09-api-reference.md)
