# 8. Numerical internals

## Constants

CODATA 2018 (Tiesinga et al., Rev. Mod. Phys., 2021), as in AZURE2:
`HBARC = 197.3269804` MeV fm, `AMU = 931.49410242` MeV,
`ALPHA_FS = 1/137.035999084`.

## Coulomb functions

`mrmpy.coulomb` computes `F_l`, `G_l`, the Whittaker function
$W_{-\eta_b, l+1/2}$, and from them `S_l` and `P_l`, with `mpmath` at 30
digits. `coulomb_term` computes the external Coulomb term `C_l`. These
functions are slow and are used only to fill the tables and for `--exact`
widths. The
Clebsch-Gordan and textbook Racah $W(abcd; ef)$ coefficients of `dsigma` are in
`mrmpy.angmom`.

## Tables and cache

`ChannelTables` stores `S_l` and `P_l` of a pair on the model grid, and a
spline of `S_l` for the level energies. Evaluating the spline outside
`er_bounds` is an error.

The tables are saved in `~/.cache/mrmpy` (or `$XDG_CACHE_HOME/mrmpy`). The file
name depends on masses, charges, radius, partial waves and grids, so changing
any of them computes new tables. Spins and level parameters do not matter. The
hard-sphere phases and the Coulomb term `C_l` are saved in separate files when
needed. The cache can be deleted at any time.

## Smearing

`smear_gaussian` integrates each linear segment of the curve times a Gaussian
in closed form using the normal CDF and PDF. The result is exact for the
piecewise-linear curve, so the only error is that of the grid: resolve narrow
levels with a finer segment. Outside
the grid the curve is cut, or extended linearly with `extrapolate=True`.

## Brune transform

- `formal_to_physical` solves Brune's eigenvalue problem (Brune 2002 Sec. V,
  Eqs. 42-46) by bracketed root-finding (`scipy.optimize.brentq`) for each
  eigenvalue, which gives all $n$ distinct roots even when
  $\sum \tilde{\gamma}^2 S' > 1$.
- `physical_to_formal` solves the generalized eigenproblem (Eqs. 20-24). It
  refuses degenerate energies and a mass matrix that is not positive definite,
  and checks the result by transforming back.
