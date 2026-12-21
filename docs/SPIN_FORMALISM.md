# Spin formalism

How channel spins, statistical factors and phases enter the cross sections of
mrmpy, with the equations they come from:

- [M2007] Mukhamedzhanov et al., J. Phys. G **35**, 014016 (2008).
- [ApJ2010] ApJ **708**, 796 (2010).
- [M2011] Mukhamedzhanov, Phys. Rev. C **84**, 044616 (2011).
- [ApJ2013] ApJ **777**, 143 (2013).
- [T2014] Tribble et al., Rep. Prog. Phys. **77**, 106901 (2014).
- [MSB2017] Mukhamedzhanov, Shubhchintak & Bertulani, Phys. Rev. C **96**, 045804 (2017).
- [T2021] Tumino et al., Annu. Rev. Nucl. Part. Sci. **71**, 345 (2021).

A channel is `c = (pair, l, s)`. A group is the set of levels that share a
level matrix: by default, all levels of one `J^pi`.

## 1. Channel spin

The internal wave function is built in LS coupling, `I1 ⊗ I2 → s`,
`s ⊗ l → J` ([M2011] Eqs. A5-A6, A14-A15), with one independent reduced width
per `(pair, l, s)` (Eqs. A10, A19). A channel is allowed if

```
|I1 - I2| <= s <= I1 + I2,   |l - s| <= J <= l + s,   pi1 pi2 (-1)^l = pi(J)
```

and, for an identical spin-0 pair, `l` is even. In the level matrix

```
(D^-1)_νμ = (E_ν - E) delta_νμ - sum_c γ_νc γ_μc [S_c(E) - B_c + i P_c(E)]
```

`S_c` and `P_c` depend on the pair and `l`, not on `s`.

## 2. HOES cross section

The triple-differential cross section is ([ApJ2013] Eq. 13)

```
d^3σ / (dE_cC dΩ_cC dΩ_sF) = [μ_cC μ_sF μ_aA / (2π^5)] (k_cC k_sF / k_aA) 1/(Ĵ_a Ĵ_A)
                              × | sum_{ν,τ} V_νcC [D^-1]_ντ M_τ |^2
```

with `Ĵ = 2J+1`, `2π|V_νcC|^2 = 2 P_l γ^2_νcC` (Eqs. 6-7) and `M_τ` the
transfer amplitude, which contains no penetrability (Eq. 9). Integrating out
the kinematic phase-space factor gives the HOES cross section (default
`exit_momentum=False`):

```
σ_HOES(E) = sum_J (2J+1) sum_f 2 P_f(E) sum_{(l,s)} | sum_{λμ} γ_λf A_λμ(E) γ_μ,(l,s) M_l(E) |^2
```

Closed exit channels (`E_exit <= 0`) give `0`. Three conventions apply:

- `exit_momentum=False` (default) drops both `k_f` and `1/μ_f`, as in
  [ApJ2010] Eq. 6, [M2011] Eq. 115, [T2014] Eq. 2.79 and [MSB2017] Eq. 34.
  `exit_momentum=True` multiplies by `k_f / μ_f` ([ApJ2013] Eq. 14; [T2021]
  Eq. 50).
- Each group has the weight `2J+1`.
- `1/(Ĵ_a Ĵ_A)` is constant and is part of the dataset's `norm`.

## 3. Coherence of the HOES cross section

From [MSB2017] Eq. 34, for the angle-integrated cross section:

- coherent: levels of one group;
- incoherent, each with weight `2J+1`: entrance `(l, s)`, exit `(l, s)`,
  different `J^pi`, and the groups of a `J^pi` split by the interference
  options.

## 4. Transfer amplitude

Level `ν` contributes `γ_νc M_l(E)` in the entrance channel `c = (l, s)`, with
([ApJ2013] Eq. 15)

```
M_l = (B - 1) j_l(ρ) - ρ j_l'(ρ),   ρ = p R / ħ,   p = sqrt(2 μ_xA (E + B_xs))
```

`M_l` depends on `l` but not on `s`. The choices of `B` are listed in
[the physics](wiki/01-physics.md#the-transfer-amplitude).

## 5. Sub-threshold levels

Below threshold `P = 0` and `S` is the logarithmic derivative of the Whittaker
function (Lane & Thomas, Rev. Mod. Phys., 1958, Eq. III.4.4; [ApJ2013] Sec. 3).
The relation between the reduced width and the ANC is given in
[the physics](wiki/01-physics.md#sub-threshold-levels-and-ancs).

## 6. On-shell cross section

```
σ(E) = (π/k_in^2) 1/((2I1+1)(2I2+1)) sum_J (2J+1) sum_{(l,s),(l',s')} |U_c'c|^2
U_c'c = 2i sqrt(P_c' P_c) sum_{λμ} γ_λc' A_λμ γ_μc
```

(Lane & Thomas, Rev. Mod. Phys. **30**, 257 (1958)). The spin factor is
explicit here, because `norm` is meant to be close to 1 for direct data. For an
identical spin-0 entrance pair `σ` and `S` are multiplied by 2 (Hagino &
Takigawa, Prog. Theor. Phys. **128**, 1061 (2012), Eq. 2.17 & Appendix B after
Eq. B.9).

## 7. Differential cross section

```
dσ/dΩ = (1 + δ_12) / ((2I1+1)(2I2+1)) 1/(4 k_in^2) sum_L P_L(cos θ) B_L

B_L = sum_{1,2} (-1)^(s'-s) Z̄(l1 J1 l2 J2; s L) Z̄(l1' J1 l2' J2; s' L) Re[T_1 T_2*]

Z̄ = sqrt((2l1+1)(2l2+1)(2J1+1)(2J2+1)) (l1 0 l2 0 | L 0) W(l1 J1 l2 J2; s L)
```

(Blatt & Biedenharn, Rev. Mod. Phys. **24**, 258 (1952)). For non-elastic
reactions with an identical spin-0 entrance pair (`ent != ex`), mrmpy adopts
the AZURE2 reaction (event) convention (`1 + δ_12 = 2` when `ent.identical`
is true, matching `∫_{4π} (dσ/dΩ) dΩ = σ` and AZURE2; Paneru et al., 2024/2025).
For identical-exit reactions `dσ/dΩ` is per reaction event. The sum runs over
pairs of pathways `(J^pi, l s, l' s')`, so different `J^pi` interfere. The
integral over the angle gives `σ` of Section 6.

## 8. Phases

- Coulomb: `ω_l = sum_{j=1..l} atan(η/j)`. The common phase `σ_0` is omitted
  everywhere, as in AZURE2; it cancels in all the observables.
- Hard sphere: `φ_l = atan2(F_l, G_l)`.

```
reaction:          T = -e^{i(ω_c + ω_c')} e^{-i(φ_c + φ_c')} U_c'c
elastic diagonal:  T = e^{2iω_l} - e^{i(ω_c + ω_c')} e^{-i(φ_c + φ_c')} (δ_cc' + U_cc')
```

## 9. Elastic scattering

Following AZURE2, `dσ/dΩ` is the sum of the Coulomb term `|f_C|^2`, the nuclear
term of Section 7 and their interference, with

```
f_C(θ) = (1/(2 sqrt(π))) (η / sin^2(θ/2)) exp(-2iη ln sin(θ/2))
```

For identical spin-0 particles the amplitude is symmetrized (Mott). The
symmetrization is limited to spin 0, where only even `l` contribute, and a pair
with spin declared `identical` is refused. Angle-integrated elastic scattering
diverges and is not available.
