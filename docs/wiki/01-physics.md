# 1. The physics

[← Wiki home](HOME.md) · [Next: Installation & quick start →](02-installation-and-quickstart.md)

This page explains **what mrmpy computes and why**. It is written for an
experimental nuclear astrophysicist who knows R-matrix phenomenology but wants
to understand precisely how the Trojan Horse Method (THM) changes the cross
section, and how mrmpy implements that change. The equations here are the ones
in the code; the software that evaluates them is described from
[The data model](03-data-model.md) onwards.

**Contents**

- [The problem THM solves](#the-problem-thm-solves)
- [On-shell vs. half-off-shell](#on-shell-vs-half-off-shell)
- [The modified R-matrix cross section](#the-modified-r-matrix-cross-section)
- [The interior: the level matrix](#the-interior-the-level-matrix)
- [The channel surface: form factor vs. penetrability](#the-channel-surface-form-factor-vs-penetrability)
- [Coherence rules and the spin weight](#coherence-rules-and-the-spin-weight)
- [Sub-threshold levels and ANCs](#sub-threshold-levels-and-ancs)
- [Energy resolution smearing](#energy-resolution-smearing)
- [Formal vs. Brune parametrization](#formal-vs-brune-parametrization)
- [Relation to conventional R-matrix](#relation-to-conventional-r-matrix)
- [References](#references)

---

## The problem THM solves

Charged-particle reaction cross sections of astrophysical interest are
suppressed at low energy by the Coulomb barrier, often to the point of being
unmeasurable directly at the Gamow window. The **Trojan Horse Method** sidesteps
the barrier: instead of measuring `A(x, y)B` directly, one measures a
quasi-free three-body reaction `A + a → y + B + s`, in which the "Trojan Horse"
nucleus `a = x + s` carries the participant `x` into the nuclear interaction
region while the spectator `s` flies off carrying most of the entrance-channel
momentum. Because `x` is delivered by the break-up of `a` rather than by a beam
that must tunnel through the barrier, the two-body sub-reaction `A(x, y)B` is
sampled down to — and below — zero relative energy, free of Coulomb suppression
and of electron screening.

The price is that the `x + A` vertex is **half-off-energy-shell** (HOES): the
relative momentum `p` of `x` and `A` is fixed by the break-up kinematics of `a`,
not by the `x + A` relative energy `E`. mrmpy is a forward model for the HOES
cross section of the two-body sub-reaction as a function of `E`.

## On-shell vs. half-off-shell

In an on-shell resonant reaction, the entrance-channel radial wave function at
the channel surface is a combination of regular and irregular Coulomb functions,
and the observable penetrability is `P_l(E) = kr / (F_l^2 + G_l^2)`, evaluated
at the **on-shell** momentum `k = sqrt(2 mu E)/hbar`.

In THM the participant `x` is transferred from the bound state inside `a`, so
the entrance vertex is governed instead by the overlap of the `x + A` scattering
state with the `x + s` bound-state wave function of `a`. In the plane-wave
approximation used by the applications literature, that overlap is a **transfer
form factor** evaluated at the half-off-shell momentum

```
p = sqrt(2 mu_xA (E + B_xs))
```

where `B_xs` is the binding energy of `x` inside the Trojan Horse nucleus `a`
(mrmpy's `binding_energy`). This momentum does **not** vanish at `E = 0` — that
is exactly why THM reaches sub-Coulomb energies.

## The modified R-matrix cross section

For a measured entrance→exit reaction, mrmpy computes the angle-integrated HOES
cross section (arbitrary units)

```
sigma(E) = sum_groups  scale · (2J+1) · (k_f / mu_f)
             sum_{c_exit}  2 P_{c_exit}(E)
             sum_{s_in} | sum_{lm} gamma_{l,c_exit} A_{lm}(E)
                              sum_{c_in ∈ s_in} gamma_{m,c_in} M_{l(c_in)}(E) |^2
```

Reading this from the inside out:

- `A_{lm}(E)` is the **level matrix** (the interior R-matrix algebra, shared with
  conventional codes) — see [below](#the-interior-the-level-matrix).
- `M_{l(c_in)}(E)` is the **THM transfer form factor** in the entrance channel —
  the piece that *replaces* the entrance penetrability.
- `2 P_{c_exit}(E)` and `k_f / mu_f` are the ordinary exit-channel penetrability
  and flux factor.
- `gamma_{·,c}` are the reduced-width amplitudes — the fit parameters.
- `(2J+1)` is the statistical spin weight of the `J^pi` group; `scale` is a fixed
  per-level multiplier.

The sums encode the coherence structure (what interferes with what), covered
[below](#coherence-rules-and-the-spin-weight).

## The interior: the level matrix

For one `J^pi` interference group, the inverse level matrix in the **formal**
parametrization is the standard Lane–Thomas form

```
(A^-1)_{lm}(E) = (E_l - E) delta_{lm} - sum_c gamma_{lc} gamma_{mc} [ S_c(E) - B_c + i P_c(E) ]
```

summed over **every** channel `c = (pair, l, s)` of the group. Here:

- `E_l` is the (formal) energy of level `l`;
- `S_c(E)` is the R-matrix shift function and `P_c(E)` the penetrability, both
  functions of the pair kinematics and orbital `l` only (channel spin `s` is a
  label — see [the data model](03-data-model.md#channel-spin-is-a-label));
- `B_c` is the boundary constant.

This is *identical* to what a conventional R-matrix code assembles: mrmpy borrows
the interior algebra unchanged. In the Brune parametrization the bracket is
replaced by Brune's energy-dependent S-tilde matrices; see
[Formal vs. Brune](#formal-vs-brune-parametrization).

The level matrix `A` is obtained by inverting `A^-1` at every grid energy. Any
number of levels sharing a `(group, J^pi)` interfere coherently through this
matrix; a level with no shared group is its own 1×1 matrix.

## The channel surface: form factor vs. penetrability

The defining departure from ordinary R-matrix is at the **channel surface**.
For the entrance pair, the penetrability is replaced by the transfer form factor

```
M_l(E) = (B_xA - 1) j_l(rho) - rho · dj_l/drho ,   rho = p · r_xA / (hbar c)
```

where `j_l` is the spherical Bessel function, `p` is the half-off-shell momentum
above, `r_xA` is the entrance channel radius, and `B_xA` is the boundary
constant of the entrance channel. **Only entrance-pair channels get `M_l`.**
Every other channel — every exit channel — uses the ordinary R-matrix
`sqrt(2 P)`. The entrance vertex therefore carries *no* penetrability, and the
exit vertex carries the usual `sqrt(2 P_c) gamma_c`.

In the code, `M_l` is `MRMModel._form_factor`; the derivative `dj_l/drho` is
taken by a forward finite difference (step `1e-6`), matching the reference
notebook.

## Coherence rules and the spin weight

The sums in the cross section are not all of the same kind. The coherence
structure — derived in full in [`docs/SPIN_FORMALISM.md`](../SPIN_FORMALISM.md)
— is:

**Coherent** (summed *inside* the modulus, so they interfere):

- levels of one `J^pi` group, through the level matrix `A`;
- entrance partial waves `l` that share the same entrance channel spin `s`
  (each carries its own form factor `M_l`).

**Incoherent** (separate `|…|^2` terms, added):

- distinct entrance channel spins `s`;
- distinct exit channels `(l, s)`;
- distinct `J^pi` groups.

The per-group statistical weight is `(2J+1)` (`MRMModel._spin_weight`). The
reaction-constant spin-averaging denominator `1/(J_a J_A)` over the incident
Trojan Horse particle and target is **not** computed — because the cross section
is in arbitrary units, it is absorbed into the overall reaction normalization
`norm`.

A **channel is physical** for a group of spin/parity `J^pi` only if the three
selection rules hold (validated when a pair carries fragment spins/parities):

```
|I1 - I2| <= s <= I1 + I2            (channel-spin triangle)
|l - s|   <= J <= l + s              (total-J triangle)
pi1 · pi2 · (-1)^l = pi(J^pi)        (parity)
```

For the common single-entrance-channel-spin case, all of this collapses to a
single coherent entrance vertex weighted by `(2J+1)` — the textbook result.

## Sub-threshold levels and ANCs

A level can sit **below** a channel's threshold (negative channel energy). Two
things change there:

- **Penetrability.** Below threshold the penetrability can either be set to zero
  (`closed_channel="zero"`, the usual AZURE2/notebook convention) or analytically
  continued (`closed_channel="continue"`). The continuation passes an imaginary
  wave number `k = i·kappa` through the same Coulomb expressions, which makes the
  combination `S - B + i P` real below threshold.
- **Shift function.** Below threshold `S_l(E)` is the logarithmic derivative of
  the Whittaker function `W(kappa r)`, not of the Coulomb functions.

For a bound channel the reduced width relates to the **asymptotic normalization
coefficient** (ANC). mrmpy exposes the squared ANC through `MRMModel.anc2`,
computed from the exact Whittaker function:

```
gamma^2 = (hbar^2 / 2 mu a) · C^2 W(a)^2 / (1 - C^2 ∫_a^∞ W^2 dr)
```

(here `a` is the channel radius). The post-processing pipeline reports channels
that are bound for every posterior sample as squared ANCs rather than widths.

## Energy resolution smearing

The experimental yield is the model cross section convolved with the detector's
energy resolution. mrmpy does this **analytically**: the cross section is
computed on a fixed grid, the grid is interpreted as a piecewise-linear
function, and the convolution of each linear segment `(a + b·x)` with a Gaussian
of width `sigma` has a closed form in terms of the normal CDF and PDF. The
smearing is therefore **exact** (no quadrature error) and fully vectorised. See
[`smear.smear_gaussian`](08-numerical-internals.md#smearing). Non-standard
convolutions — several windows summed, or linear extrapolation beyond the grid —
are supported through the reaction's `smear_limits` / `smear_extrapolate`.

## Formal vs. Brune parametrization

mrmpy supports both parametrizations of R-matrix theory:

- **`"formal"`** (default): levels in an interference group share the boundary
  condition `B_c = S_c(E_R)` of the group's *first* level. Only that first
  level's `(E, gammas)` are physically meaningful; the others are formal
  R-matrix parameters.
- **`"brune"`**: the physical parametrization of Brune (2002), as used by
  AZURE2. There are no boundary constants; **every** level's declared energy is
  its observed resonance energy and every `gamma` is a physical reduced-width
  amplitude. This is the recommended mode for MCMC, because priors and posteriors
  then act on physical quantities.

`MRMModel.to_physical` / `to_formal` convert a parameter vector between the two
modes; the conversion is implemented in [`brune.py`](08-numerical-internals.md#the-brune-transform).
A secondary `vertex_boundary` switch (Brune only) chooses whether each level's
THM vertex gets its own boundary (`"per_level"`, default, symmetric) or all
vertices share the first level's (`"ref"`, which makes the Brune-mode cross
section exactly equal to formal mode — a useful cross-check).

## Relation to conventional R-matrix

mrmpy and a conventional R-matrix code (AZURE2) share the **interior** algebra —
the level matrix above is the same in both — but differ at the channel surface,
i.e. in how a channel connects to an observable:

|                         | conventional R-matrix (AZURE2)          | modified R-matrix (mrmpy, THM)                 |
|-------------------------|------------------------------------------|------------------------------------------------|
| entrance external fn    | `sqrt(P_in)` + hard-sphere/Coulomb phases | THM transfer form factor `M_l`                 |
| entrance kinematics     | on-shell                                 | half-off-shell (`p = sqrt(2 mu_in (E + B))`)   |
| exit external fn        | `sqrt(P_out)` + phases                   | `sqrt(P_out)` (on-shell)                        |
| amplitude               | collision matrix, `T = delta - U`        | direct, `T ~ sum gamma_f A gamma_i M`          |
| observable              | on-shell cross section, `1/k_in^2` flux  | HOES cross section (arb. units), `k_f/mu_f` flux |

> **Do not cross-check mrmpy against AZURE2 at the cross-section level.** The two
> codes compute different physical observables (on-shell vs. half-off-shell), so
> their output cross sections will not agree even when both are correct. What
> *is* comparable, because it is the shared interior piece, is the R-matrix
> machinery itself: pole positions, the inverted level matrix, and observed
> partial widths (with the Thomas correction). mrmpy is validated end to end
> against an independent, high-precision reference calculation of a real-world
> published THM data analysis, reproduced in both `formal` and `brune` mode.

## References

- A. M. Mukhamedzhanov et al., *Trojan Horse as an indirect technique in nuclear
  astrophysics*, J. Phys. G **35**, 014016 (2008) — the HOES cross section.
- A. M. Mukhamedzhanov, *Theory of deuteron stripping: from surface integrals to
  a generalized R-matrix approach*, Phys. Rev. C **84**, 044616 (2011) — the full
  spin/channel-spin generalized-R-matrix amplitude.
- M. La Cognata et al., *Trojan Horse applications in nuclear astrophysics*,
  ApJ **708**, 796 (2010) — an applications paper stating the operative
  cross-section formula with spins.
- C. R. Brune, *Alternative parametrization of R-matrix theory*, Phys. Rev. C
  **66**, 044611 (2002) — the physical parametrization behind `parametrization="brune"`.

For how these map onto the code, see [`docs/SPIN_FORMALISM.md`](../SPIN_FORMALISM.md)
(coherence rules and the `(2J+1)` weight, with equation numbers) and
[The model engine](04-model-engine.md).

---

[← Wiki home](HOME.md) · [Next: Installation & quick start →](02-installation-and-quickstart.md)
