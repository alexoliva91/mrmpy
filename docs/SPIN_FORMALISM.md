# Spin and channel-spin formalism for the modified-R-matrix THM cross section

This note fixes the spin conventions implemented by `MRMModel`
(`_spin_weight`, channel-spin enumeration, coherence rules) and derives them
from the underlying references. It complements
[`ARCHITECTURE.md`](ARCHITECTURE.md), which covers the rest of the engine
(level matrix, parameter vector, comparison with AZURE2) and treats channel
spin `s` as an opaque label; this document is where that label's physics
comes from.

It is distilled from three references, all read in full:

- **[M2007]** Mukhamedzhanov, Blokhintsev, Irgaziev, Kadyrov, La Cognata,
  Spitaleri, Tribble, *Trojan Horse as an indirect technique in nuclear
  astrophysics*, J. Phys. G **35**, 014016 (2008)
  ([arXiv:0708.0658](https://arxiv.org/abs/0708.0658)). The HOES cross
  section, spinless (Eqs. 11–14).
- **[M2011]** Mukhamedzhanov, *Theory of deuteron stripping: from surface
  integrals to a generalized R-matrix approach*, Phys. Rev. C **84**,
  044616 (2011). The **full spin/channel-spin** generalized-R-matrix
  amplitude, Eqs. (100)–(118) + Appendix A.
- **[LC2013]** La Cognata et al., *On the measurement of the 13C(α,n)16O
  S-factor at negative energies and its influence on the s-process*,
  ApJ **777**, 143 (2013). An application paper of the method — it states
  the operative cross-section formula with spins (Eqs. 13–15) and the
  angular-distribution treatment (Eq. 20), and is the authoritative source
  for the convention mrmpy matches.

Throughout, a **pair** is a two-body partition (e.g. `x+A`, `c+C`); a
**channel** is `c = (pair, l, s)` with orbital angular momentum `l` and
channel spin `s`; a **level** is an R-matrix level `ν` with spin/parity
`J^pi`; a **group** is the set of levels sharing `J^pi` (and the same
channel list) that interfere through the level matrix `D`.

---

## 1. How channel spin `s` enters the level matrix and the vertices

From [M2011] Appendix A (Eqs. A1–A22, A39–A45) the internal R-matrix wave
function is built in **LS coupling**: for total spin/parity `J^pi` and a
pair with fragment spins `(I1, I2)`, the channel-spin–angular function
couples

```
   I1 (x) I2 -> s        (channel spin)
   s  (x) l  -> J        (total)
```

via the Clebsch–Gordan chain `<I1 M1 I2 M2 | s ms> <s ms l ml | J M>`
([M2011] Eqs. A5–A6, A14–A15). The reduced-width amplitude carried by level
`ν` in channel `c = (pair, l, s)` is `γ_{ν,(pair) s l J}` ([M2011]
Eqs. A10, A19): **one independent reduced width per `(pair, l, s)`**.

**Selection rules.** A `Channel` is physical for a group of spin/parity
`J^pi` iff all three hold:

```
   |I1 - I2| <= s <= I1 + I2            (channel-spin triangle)
   |l - s|   <= J <= l + s              (total-J triangle)
   pi1 * pi2 * (-1)^l = pi(J^pi)        (parity)
```

**Level matrix.** The inverse level matrix is the standard Lane–Thomas form
([M2011] level matrix `D`; [LC2013] Eq. 13 calls it `D`, "the same level
matrix as in the conventional R-matrix method"):

```
   (D^-1)_{νμ}(E) = (E_ν - E) delta_νμ - sum_c γ_νc γ_μc [ S_c(E) - B_c + i P_c(E) ]
```

summed over **all** channels `c = (pair, l, s)` of the group. Channel spin
`s` enters the level matrix **only as a label**: the radial quantities
`S_c`, `P_c` depend on the pair kinematics and `l` alone, never on `s`. Two
channels differing only in `s` are distinct (independent reduced widths)
but share the same `S_l`, `P_l` radial table — this is exactly what
`mrmpy.model` implements: shift/penetrability tables keyed by `(pair, l)`,
with an independent reduced-width amplitude per `Channel`.

---

## 2. The spin-statistical prefactor of the HOES cross section

### A. The full triple-differential cross section ([LC2013] Eq. 13)

```
   d^3 sigma / (dE_cC dOmega_kcC dOmega_ksF)
      = [ mu_cC mu_sF mu_aA / (2 pi^5) ] * ( k_cC k_sF / k_aA ) * 1/(J_a J_A)
        * | sum_{ν,τ}  V_νcC(E_cC) [D^-1]_ντ M_τ(k_sF, k_aA) |^2
```

with `J_a`, `J_A` the total spins `2J+1` of the **Trojan-Horse projectile
`a` and target `A`** (for `13C(6Li,n16O)d`: `a = 6Li`, `A = 13C`). Here
`V_νcC` is the *exit*-channel decay form factor, with
`Γ_νcC = 2π|V_νcC|^2 = 2 P_l(E_cC) γ^2_νcC` ([LC2013] Eqs. 6–7), so
`|V_cC|^2 ~ P_cC`. `M_τ` is the transfer (THM) amplitude in the entrance
channel, **carrying no penetrability** ([LC2013] Eq. 9 and surrounding
text).

**Statistical denominator.** `1/(J_a J_A)` averages over the spins of the
*incident* Trojan-Horse particles, which are fixed for a given experiment —
this denominator is reaction-constant, and mrmpy absorbs it into the
overall THM normalization `norm` rather than computing it explicitly
([LC2013] Sec. 6 notes the value assumed by the normalization "is not
important, as the cross section is expressed in arbitrary units").

**Flux/energy factor.** Collecting the exit-channel energy dependence:
prefactor `k_cC` (the exit wave number `k_f`, first power) times
`|V_cC|^2 ~ P_cC` (first power) gives `k_f^1 * P_f^1` — exactly mrmpy's
`(k_f/mu_f) * 2P_f` outside the modulus. (The typeset [LC2013] Eq. 14
appears to enclose `k_f/mu_cC` inside the modulus, which would read as
`k_f^2`; comparing against Eq. 13 and the reference notebook shows this is
a typesetting artifact — both use `k_f^1 * P_f^1`, and mrmpy follows suit.)

### B. The practical isolated-resonance form ([LC2013] Eq. 14)

For isolated, non-interfering resonances in the plane-wave framework:

```
   d^2 sigma / (dE_xA dOmega_s) = N_F sum_i (2J_i + 1)
        | (k_f/mu_cC) sqrt(2 P_li(k_cC R_cC)) * M_i(p_xA R_xA) * gamma^i_cC * gamma^i_xA
          / D_i(E_xA) |^2
```

with `J_i` the resonance spin, the sum over `i` **incoherent** (one
`|...|^2` per non-interfering resonance), `γ^i_cC` the *exit* reduced width
(penetrability `sqrt(2P)` included), and `γ^i_xA` the *entrance* reduced
width (no penetrability — multiplied instead by the transfer form factor
`M_i`). For interfering levels of the same `J^pi`, this formula generalizes
in the same way as standard R-matrix theory (Lane & Thomas 1958): they sum
coherently through the level matrix `D`. This is, term for term, the
cross section mrmpy computes.

### C. The `(2J+1)` weight

```
   spin_weight(group) = 2 * group.J + 1
```

`(2J+1)` is the per-`J^pi`-group statistical weight in the incoherent sum
([LC2013] Eq. 14); the reaction-constant `1/(J_a J_A)` denominator ([LC2013]
Eq. 13) is folded into the reaction's `norm` rather than computed. For a
single-entrance-channel-spin reaction (every case shipped with mrmpy today)
this reduces exactly to the textbook `(2J+1)` weight with a single coherent
entrance vertex, and no additional normalization rescaling is needed beyond
the usual free-parameter `norm`.

### D. Coherence rules for genuinely multichannel cases

[LC2013]'s analysis has a single `(l, s)` per channel per resonance, so it
does not exercise multi-`l`/multi-`s` summation; the governing reference
for the general case is [M2011]. From the projection algebra of [M2011]
Eq. (117) and Blatt–Biedenharn, for the angle-integrated total cross
section:

- **Coherent** (interfere, summed inside `|...|^2`): levels of a group
  (through the level matrix `D`), and entrance partial waves `l` sharing
  the same entrance channel spin `s` (each with its own transfer form
  factor `M_l`).
- **Incoherent** (separate `|...|^2` terms, added): distinct `J^pi` groups,
  distinct entrance channel spins `s`, and every distinct exit channel
  `(l, s)`.

`MRMModel` implements this by summing all entrance channels into one
coherent vertex *per entrance channel spin* (`|sum_l ...|^2` for each `s`),
then adding distinct entrance channel spins and all exit channels
incoherently. For a single entrance channel spin this collapses to one
coherent vertex — the case exercised by the shipped, notebook-validated
reaction.

---

## 3. How the entrance transfer form factor couples to channel spin

The THM transfer form factor is mrmpy's `_form_factor` ([LC2013] Eq. 15,
citing [M2011]):

```
   M_l(E) = (B_xA - 1) j_l(rho) - rho dj_l(rho)/drho ,
            rho = p_xA R_xA ,   p_xA = sqrt(2 mu_xA (E_xA + B_xs))
```

where `B_xs` is the binding energy of the Trojan-Horse nucleus
`a = (x + s)` (mrmpy's `binding_energy`) and `B_xA` the boundary constant.
It depends on the entrance orbital `l` only (through the spherical Bessel
function `j_l`), not on channel spin `s`. The channel-spin coupling of the
entrance vertex follows the same LS chain as any reduced-width vertex
(Section 1); the form factor multiplies the bare reduced-width amplitude.
Per entrance channel `c = (in, l, s)`, level `ν`'s contribution to channel
spin `s` is `γ_νc * M_{l(c)}(E)`, summed coherently over `l` at fixed `s`
(Section 2D), with `M_l` shared across every channel spin that has the same
`l` — it is keyed by entrance `l` only.

## 4. Sub-threshold resonances

[LC2013] Sec. 3 / Eq. 16 describe mrmpy's sub-threshold handling:
penetrability can be set to zero at negative channel energy
(`closed_channel="zero"`), while the shift function below threshold is the
logarithmic derivative of the Whittaker function; the boundary condition is
chosen so the shift function vanishes at a chosen energy (the "natural
boundary condition"), and the reduced width relates to the asymptotic
normalization coefficient (ANC) via
`γ^2 = (hbar^2 / 2 mu a) C^2 W(a)^2 / (1 - C^2 integral_a^infinity W^2 dr)`.
This is what `MRMModel.anc2(...)` and the Brune/`vertex_boundary` machinery
implement.

## 5. Implementation summary

The channel-spin layer that `MRMModel` implements on top of the spinless
engine satisfies:

1. `spin_weight(group) = 2 * group.J + 1` (Section 2C); the reaction-constant
   `1/(J_a J_A)` denominator is *not* computed — it lives in the reaction's
   `norm`.
2. **Reduces exactly to the spinless case** when a pair's fragment
   spins/parities are left unset: a single implicit channel-spin label, the
   textbook `(2J+1)` weight, and a single coherent entrance vertex.
3. A **selection-rule validator** (active only when a pair carries fragment
   spins/parities) rejects any channel or group violating the three
   triangle/parity rules of Section 1, and can enumerate the allowed
   `(l, s)` for a given `(pair, J)`.
4. **Entrance coherence partitioned by channel spin** (Section 2D):
   coherent over entrance `l` within a fixed entrance `s`; incoherent over
   distinct entrance `s` and over all exit channels.
5. **Entrance/exit asymmetry** ([LC2013] Eq. 14): the exit vertex uses
   `sqrt(2P_c) γ_c`; the entrance vertex uses `γ_c * M_{l(c)}` with no
   penetrability.
6. **Flux factor `k_f^1 * P_f^1`** ([LC2013] Eq. 13), kept as
   `(k_f/mu_f) * 2P_f` outside the modulus.

**Out of scope:** full angular distributions. In [LC2013] the
Blatt–Biedenharn angular distribution (Eq. 20) is used only to compute
geometric detection-efficiency factors for angle integration — it is not
part of the cross-section shape model, which is angle-integrated. mrmpy
correctly omits it.
