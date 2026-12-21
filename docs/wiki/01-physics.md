# 1. The physics

- [THM in brief](#thm-in-brief)
- [The HOES cross section](#the-hoes-cross-section)
- [The level matrix](#the-level-matrix)
- [The transfer amplitude](#the-transfer-amplitude)
- [Coherence and spin weight](#coherence-and-spin-weight)
- [Sub-threshold levels and ANCs](#sub-threshold-levels-and-ancs)
- [Formal and Brune parametrizations](#formal-and-brune-parametrizations)
- [Observed widths](#observed-widths)
- [On-shell observables](#on-shell-observables)
- [Energy resolution and likelihood](#energy-resolution-and-likelihood)
- [Comparison with AZURE2](#comparison-with-azure2)
- [References](#references)

Short citations refer to the [references](#references) at the end.

## THM in brief

The reaction `A(x,y)B` is measured through the quasi-free three-body reaction
`A(a, yB)s`, where `a = x + s` and `s` is a spectator. The participant
`x` is released inside the Coulomb barrier, so the cross section is not
suppressed at low energy and is free of electron screening. The entrance
channel is then half off the energy shell (HOES): the relative momentum of `x`
and `A` is

```
p = sqrt(2 mu_xA (E + B_xs))
```

with `B_xs` the binding energy of `a` (`binding_energy` in mrmpy, which must
be positive). It does not vanish at `E = 0`.

## The HOES cross section

For each reaction, in arbitrary units:

```
sigma(E) = sum_J (2J+1) sum_f 2 P_f(E)
             sum_{(l,s)} | sum_{λμ} gamma_λf A_λμ(E) gamma_μ,(l,s) M_l(E) |^2
```

`A` is the level matrix, `M_l` the transfer amplitude, `P_f` the exit
penetrability and `gamma` the reduced-width amplitudes. `M_l` replaces the
entrance penetrability; nothing else differs from ordinary R-matrix theory.
Closed exit channels ($E_{\rm exit} \le 0$) give `0`.

The exit momentum $k_f$ and reduced mass $\mu_f$ do not appear, as in ApJ
**708**, 796 (2010) Eq. 6, Mukhamedzhanov (2011) Eq. 115, Tribble (2014)
Eq. 2.79 and MSB (2017) Eq. 34. `exit_momentum: true` (per dataset)
multiplies by $k_f/\mu_f$ instead, as in ApJ **777**, 143 (2013) Eq. 14 and
Tumino et al., Annu. Rev. Nucl. Part. Sci. **71**, 345 (2021) Eq. 50.

## The level matrix

```
(A^-1)_λμ = (E_λ - E) delta_λμ - sum_c gamma_λc gamma_μc [S_c(E) - B_c + i P_c(E)]
```

This is the Lane-Thomas form with shift function `S_c`, penetrability `P_c`
and boundary constant `B_c`, summed over all channels `c = (pair, l, s)`.

All levels with the same `J^pi` interfere through one matrix. With
`interference: false` (global or per level) or `interference_group`, a `J^pi`
is split into matrices that add incoherently: the isolated-resonance
approximation of ApJ **777**, 143 (2013), Eq. 14. Splitting one `J^pi` into
several `interference_group`s emits a warning, since it is valid only for
subgroups that do not interfere with each other (otherwise S-matrix
unitarity is violated). `dsigma` reactions refuse it.

## The transfer amplitude

```
M_l(E) = (B - 1) j_l(rho) - rho j_l'(rho),    rho = p R_xA / hbar
```

This is the plane-wave surface form; the interior ($r < R$) contribution is
neglected. `M_boundary` sets the boundary value `B`:

| `M_boundary` | `B` |
|---|---|
| `onshell` (default) | `S_l(E) + i Θ(E) P_l(E)`, Barker-invariant (Tribble (2014) Eq. 2.79) |
| `lowest-level` | `S_l` at the lowest level of the `J^pi` group; warns that it breaks Barker invariance |
| `ref-level` | `S_l` at the level flagged `boundary_level: true`; warns that it breaks Barker invariance |
| `per-level` | `S_l` at each level's own energy (ApJ **777**, 143 (2013), Eqs. 14-15), Brune only. Valid for isolated levels; on interfering groups it warns that the fitted parameters are not observable ones |

With `onshell`, formal and Brune modes give the same curve inside the physical
Brune domain, because the surface factor is level-independent (Brune (2002)
Eq. 28). The choice of `M_boundary` changes the energy dependence of the
cross section, which over a wide range the normalization cannot absorb.

Diagnostic options:

- `M_penetrability: false` drops `i P_l` (only with `onshell`). `MRMModel`
  warns; combining it with `M_coulomb: true` raises an error, and fits
  (`FitSpec`, `run_fit`) refuse it.
- `M_coulomb: true` adds the Coulomb external term `C_l` (Tribble (2014)
  Eq. 2.79; MSB (2017) Eqs. 26-28). It is off by default. `mrmpy fit` and
  `mrmpy normalize` report `|C_l/M_l|` and warn above `fit: M_coulomb_warn`;
  a large value puts the plane-wave approximation in question. Read the
  maximum together with the median, since the maximum can sit at a zero of
  `M_l`.
- `form_factor: "frozen"` and `"envelope"` are surrogates for testing the
  nodes of $M_l$. `MRMModel` warns never to use them for physical parameters.

`M = 0`, with a warning, where `E + binding_energy <= 0`.

## Coherence and spin weight

Levels of one `J^pi` add coherently. Entrance `(l, s)` combinations, exit
channels and different `J^pi` add incoherently, each with weight `2J+1`
(MSB (2017) Eq. 34). The constant spin factor of the incident particles is
part of the dataset normalization. Data integrated over part of the angular
range are treated as fully integrated and can only be combined with data over
the same range.

If the fragment spins are given, each channel must satisfy

```
|I1 - I2| <= s <= I1 + I2,    |l - s| <= J <= l + s,    pi1 pi2 (-1)^l = pi
```

and odd `l` is excluded for an identical spin-0 pair, whose fragments must
also have equal parity. The derivation is in
[the spin formalism](../SPIN_FORMALISM.md).

## Sub-threshold levels and ANCs

Below a channel's threshold `P_l = 0`, in the level matrix and in `M_l`, and
`S_l` is the logarithmic derivative of the Whittaker function
$W_{-\eta_b, l+1/2}$ (Lane & Thomas (1958) Eq. III.4.4).

For a bound channel the physical reduced width gives the asymptotic
normalization coefficient through the all-channel Thomas denominator (Brune
(2002) Eq. 15; MSB (2017) Eqs. 10, 13):

```
C_c^2 = 2 mu_c a_c / hbar^2 * [gamma_c^2 / (1 + sum_c' gamma_c'^2 dS_c'/dE)]
        / W_{-eta_b, l+1/2}(2 kappa_c a_c)^2
```

In multi-level `formal` mode the parameters are converted to physical ones
first. Two conventions are reported: `C^2` (Mukhamedzhanov & Tribble, Phys.
Rev. C **59**, 3418 (1999), Eqs. 55, 60) and `C~^2` with
`C~ = l! C / Gamma(l+1+eta_b)` (Tribble (2014) Eq. 2.16).

## Formal and Brune parametrizations

- `formal` (default): the levels of a group share the boundary constant
  `B_c = S_c(E_R)` of the lowest level, or of the one flagged
  `boundary_level`. Only that level's parameters are observable.
- `brune`: no boundary constants; every energy is an observed resonance energy
  and every width amplitude is physical (Brune (2002)), as in AZURE2.
  Recommended for fits, since priors then act on physical quantities.

`MRMModel.to_physical` and `to_formal` convert between the two (Brune (2002)
Sec. V, Eqs. 42-46). The conversion to formal parameters exists only where
Brune's mass matrix is positive definite. Very wide background levels can
violate this: `to_formal` then refuses and flags the affected levels, whose
individual widths and ANCs have no physical meaning. The cross section is not
affected.

## Observed widths

```
Gamma_c = 2 P_c(E_R) gamma_c^2 / (1 + sum_c' gamma_c'^2 dS_c'/dE)
```

`Gamma_c = 0` for a closed channel. For a level that shares its `J^pi` with
others this is approximate (Lane & Thomas (1958) Eqs. XII.3.3-3.6; Brune
(2002) Eq. 16), and the value is marked `~` in the tables.

## On-shell observables

`Reaction.observable` selects the quantity:

| `observable` | quantity | unit |
|---|---|---|
| `hoes` (default) | THM cross section | arbitrary |
| `sigma` | angle-integrated cross section | b |
| `sfactor` | `S(E) = sigma E exp(2 pi eta)` | MeV b |
| `dsigma` | differential cross section at a fixed c.m. angle; elastic if entrance = exit | b/sr |

All use the same levels and level matrix. The on-shell ones need the entrance
fragment spins, since the factor `1/((2I1+1)(2I2+1))` is computed explicitly.

- `sigma` and `sfactor` are incoherent over entrance and exit `(l, s)`. An
  identical spin-0 entrance pair gives a factor 2 (Hagino & Takigawa, Prog.
  Theor. Phys. **128**, 1061 (2012), Eq. 2.17 and Appendix B after Eq. B.9).
- `dsigma` is a Blatt-Biedenharn expansion in which different `J^pi`
  interfere. Non-elastic reactions follow the AZURE2 per-event convention:
  a factor 2 for an identical spin-0 entrance pair, so that
  $\int_{4\pi} (d\sigma/d\Omega)\,d\Omega = \sigma$, and no factor for an
  identical exit pair.
- Elastic scattering includes the Coulomb amplitude, with Mott symmetrization
  for identical spin-0 pairs. As in AZURE2, hard-sphere phase shifts enter
  only for partial waves that carry a declared level; at $ka \gtrsim 1$ mrmpy
  warns, and zero-width levels on the missing low-$l$ waves add their
  hard-sphere scattering.

## Energy resolution and likelihood

The model curve is piecewise-linear between grid points, and its Gaussian
convolution is done in closed form; `sigma_res` may be piecewise in the source
energy. For a direct `sfactor` reaction with $\sigma_{\rm res} > 0$, the cross
section is smeared first and then multiplied by $E e^{2\pi\eta(E)}$ (AZURE2
Manual Eq. 5), in log-shifted form so that deep sub-barrier values neither
underflow nor overflow. Details are in [the architecture notes](../ARCHITECTURE.md).

The default likelihood is Gaussian. `likelihood: poisson` is an opt-in counting
likelihood for purely statistical, count-scaled spectra: it reconstructs counts
$N_k = \operatorname{round}((Y_k / DY_k)^2)$ with weights $w_k = Y_k / DY_k^2$,
needs $N_k \ge 1$, and is invalid when background subtraction or systematic
errors are folded into $DY_k$.

## Comparison with AZURE2

| | AZURE2 | HOES branch | on-shell branch |
|---|---|---|---|
| level matrix | Lane-Thomas / Brune | same | same |
| entrance channel | `sqrt(P)` and phases | `M_l`, half off shell | `sqrt(P)`, phases in `dsigma` |
| exit channel | `sqrt(P)` and phases | `sqrt(P)` | `sqrt(P)`, phases in `dsigma` |
| flux factor | `1/k_in^2` | `1` (`k_f/mu_f` with `exit_momentum`) | `1/k_in^2` |

A HOES curve does not agree with AZURE2 output even when both are right: they
are different observables. Level energies, the level matrix and the observed
widths can be compared. The on-shell branch can be compared directly.

## References

- Brune (2002): C. R. Brune, Phys. Rev. C **66**, 044611 (2002).
- Lane & Thomas (1958): A. M. Lane & R. G. Thomas, Rev. Mod. Phys. **30**, 257 (1958).
- Mukhamedzhanov (2011): A. M. Mukhamedzhanov, Phys. Rev. C **84**, 044616 (2011).
- MSB (2017): A. M. Mukhamedzhanov, Shubhchintak & C. A. Bertulani, Phys. Rev. C **96**, 045804 (2017).
- Tribble (2014): R. E. Tribble et al., Rep. Prog. Phys. **77**, 106901 (2014).
- A. M. Mukhamedzhanov et al., J. Phys. G **35**, 014016 (2008).
- ApJ **708**, 796 (2010); ApJ **723**, 1512 (2010); ApJ **777**, 143 (2013).
