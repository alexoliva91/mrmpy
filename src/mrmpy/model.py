"""Modified R-matrix model of the THM half-off-energy-shell cross section.

Implements the modified R-matrix formalism of Mukhamedzhanov et al. for
resonant sub-Coulomb transfer reactions measured with the Trojan Horse
Method (THM).  The user declares :class:`~mrmpy.channels.Pair`s,
:class:`~mrmpy.channels.Level`s (each tagged with its J^pi and the reduced
widths of the channels it couples to) and :class:`~mrmpy.channels.Reaction`s
(measured entrance->exit cross sections); ``MRMModel`` assembles the J^pi
level matrices (AZURE2-style ``JGroup``).  Interference membership is
automatic: **all levels sharing the same J^pi form one level matrix**;
levels with distinct J^pi never interfere.

For one J^pi group the level matrix is

    (A^-1)_{lm}(E) = (E_l - E) delta_{lm}
        - sum_c gamma_{lc} gamma_{mc} (S_c(E) - B_c + i P_c(E))

(formal; the Brune form replaces the bracket by Brune's energy-dependent
S-tilde matrices).  For a measured entrance -> exit reaction the THM HOES
cross section is

    sigma(E) = sum_groups (2J+1)
                 sum_{c_exit} 2 P_{c_exit}(E)
                 sum_{(l_in, s_in)} | sum_{lm} gamma_{l c_exit} A_{lm}(E)
                       gamma_{m c_in} M_{l_in}(E) |^2

by default (``exit_momentum=False``: ``k_f^0, mu_f^0``, matching
Mukhamedzhanov et al., ApJ 708, 1 (2010), Eq. 6; Mukhamedzhanov, Phys. Rev.
C 84, 044616 (2011), Eq. 115; Tribble et al., Rep. Prog. Phys. 77, 106901
(2014), Eq. 2.79; Mukhamedzhanov, Shubhchintak & Bertulani, Phys. Rev. C 96,
024623 (2017), Eq. 34; closed exit channels ``E_exit <= 0`` masked to 0).
Passing ``exit_momentum=True`` multiplies by ``k_f / mu_f`` (opt-in
for ApJ 777, 143 (2013), Eq. 14 / Tumino et al., Annu.
Rev. Nucl. Part. Sci. 71, 209 (2021), Eq. 50).
Coherent over levels (through A), incoherent over entrance (l, s)
combinations (each carrying its own transfer amplitude M_l), exit
channels and J^pi groups.  See ``docs/SPIN_FORMALISM.md`` for the spin conventions.

The entrance penetrability of conventional R-matrix is *replaced* by the
THM transfer amplitude M_l(E) = (B-1) j_l(rho) - rho dj_l/drho with
rho = sqrt(2 mu_in (E_in + binding_energy)) r_in / hbar c; the boundary
value B is chosen by ``MRMModel(M_boundary=...)`` (default ``"onshell"``,
B = S(E) + i P(E)), and M = 0 where E_in + binding_energy <= 0.

``MRMModel.unsmeared`` dispatches per reaction on ``Reaction.observable``:
``"hoes"`` (default, the algebra above) computes ``_sigma_hoes``; the
on-shell ``"sigma"``/``"sfactor"`` branch computes ``_sigma_integrated``
(via the resonant collision-matrix elements in ``_resonant_T``) and, for
``"sfactor"``, converts the unsmeared sigma to S on the grid
(``sfactor_grid``; when ``sigma_res > 0``, ``FitSpec`` smears ``sigma(E)``
first and multiplies by ``E exp(2 pi eta(E))`` at the evaluation energy per
AZURE2 Manual Eq. 5); ``"dsigma"``
computes ``dsigma_at_angle``, the AZURE2-style Blatt-Biedenharn Legendre
expansion at an explicit c.m. angle (a per-dataset quantity, not declared
on ``Reaction`` -- see ``mrmpy.spec.DataSet``), with inter-J^pi pathway
interference (``docs/SPIN_FORMALISM.md``).
``entrance != exit`` is the ordinary reaction branch; ``entrance == exit``
is elastic scattering, which additionally adds the Coulomb (Rutherford)
amplitude and its interference with the nuclear amplitude (AZURE2's
CT/IT/RT decomposition, ``GenMatrixFunc.cpp:280-309`` -- see
``dsigma_at_angle``'s docstring) and, for identical spin-0 pairs
(``Pair.identical``), the Mott symmetrization.  All branches share the
same per-J^pi interior level matrix (``_group_amat``) -- only the channel
surface (THM transfer amplitude M vs. ordinary penetrability/statistical factors)
differs.

Energy frames (AZURE2): each pair carries a ``separation_energy`` S_p
(+ optional residual ``excitation_energy`` X_p); for an entrance-c.m.
energy E_in the channel energy of pair p is
``E_in + (S_in + X_in) - (S_p + X_p)`` and the reaction Q-value is
``S_in - S_exit``.  ``e_grid`` and the data are always entrance c.m.;
``energy_frame`` chooses whether ``Level.energy`` is the entrance-c.m.
resonance energy (``"cm"``) or the compound-nucleus excitation energy
(``"excitation"``).

All parameter-independent quantities are precomputed on a fixed grid so a
model evaluation is pure vectorised numpy -- suitable inside an emcee
log-probability.
"""

from __future__ import annotations

import math
import warnings

import mpmath as mp
import numpy as np
from scipy.special import eval_legendre, spherical_jn

from . import brune as _brune
from . import coulomb
from .angmom import _HALF_INT_TOL, zbar
from .channels import (Channel, ChannelTables, JGroup, Level, Pair, Reaction,
                       _E_ZERO, _GLevel, channel_allowed, level_interferes,
                       parse_jpi)
from .constants import HBARC

#: fm^2 -> barn conversion shared by the on-shell sigma/dsigma prefactors
#: (AZURE2's GenMatrixFunc.cpp ``/100.``)
_FM2_TO_BARN = 0.01

#: allowed values of ``MRMModel(M_boundary=...)`` (see its docstring)
_M_BOUNDARY_VALUES = ("onshell", "lowest-level", "ref-level", "per-level")

_COULOMB_PWIA_ONLY = ("the Coulomb term C_l is defined with the plane-wave "
                      "j_l only: M_coulomb / coulomb_term require "
                      "form_factor='pwia'")

#: elastic ``dsigma`` partial-wave truncation warning threshold: warn when
#: ``max(k * a) >= _ELASTIC_KA_WARN`` on omitted low-``l`` waves (AZURE2
#: truncation convention; zero-width dummy levels are needed there).
_ELASTIC_KA_WARN = 1.0

#: neutral (Z1*Z2 = 0) s-wave (l = 0) channels within this many MeV of
#: their own threshold: refuse to report an observed width/ANC there.
#: dS_0/dE = d(-kappa a)/dE ~ 1/sqrt(|E|) genuinely diverges as E -> 0-
#: and the Thomas-factor-suppressed Gamma_obs genuinely -> 0 as E -> 0+
#: -- no differentiation scheme (spline or FD) fixes
#: a divergence that is physical, not numerical.
_NEUTRAL_SWAVE_GUARD = 1e-3  # MeV (~1 keV)


def _check_neutral_swave_threshold(pair: Pair, l: int, ec: float) -> None:
    """Refuse an observed-width/ANC evaluation too close to threshold for a
    neutral s-wave channel -- see ``_NEUTRAL_SWAVE_GUARD`` above."""
    if pair.z1 * pair.z2 == 0 and l == 0 and abs(ec) < _NEUTRAL_SWAVE_GUARD:
        raise ValueError(
            f"channel energy {ec * 1e3:.3f} keV is within "
            f"{_NEUTRAL_SWAVE_GUARD * 1e3:.0f} keV of threshold for a "
            f"neutral (Z1*Z2=0) l=0 channel ({_pair_label(pair)}): "
            "dS_0/dE diverges as E -> 0- and the observed width genuinely "
            "-> 0 as E -> 0+, so no finite observed width/ANC can be "
            "reported this close to threshold -- this reflects the "
            "physics, not a numerical limitation")


#: exact (mpmath) dS/dE for observed_widths(fast=False)/anc2:
#: a guarded central difference, following AZURE2's convention
#: (gsl_deriv_central), but guarded at thresholds, where AZURE2's
#: unguarded stencil silently returns NaN.  A spline derivative is less
#: accurate than this finite difference for a level close to a threshold
#: (e.g. a neutral l=0 channel near its own threshold), so the central
#: difference is used unconditionally.
_CDIFF_STEP = 1e-5  # MeV
#: below this distance from threshold, a centred stencil would straddle
#: the S_l(E) branch discontinuity at E=0 (Whittaker for E<0 vs
#: open-channel Coulomb/Bessel for E>=0) -- 100*_CDIFF_STEP.
_CDIFF_GUARD = 100 * _CDIFF_STEP  # MeV


def _shift_deriv_guarded(tab, l: int, ec: float) -> float:
    """``dS_l/dE`` at channel energy ``ec`` via a threshold-guarded central
    difference (see ``_CDIFF_STEP``/``_CDIFF_GUARD``).

    Guard: ``|ec| > _CDIFF_GUARD`` *and* the stencil ``ec +/- _CDIFF_STEP``
    stays on one side of ``E = 0`` (AZURE2's unguarded version flips
    sign when a stencil straddles the ``_E_ZERO`` clamp).  On guard
    failure, falls back to a one-sided difference on the side ``ec`` sits,
    with both the base point and the offset point clamped the same way
    and sized to stay on that side and clear of ``channels._E_ZERO`` --
    ``channels._clamp_e`` clamps ``|e| < _E_ZERO`` to ``+/-_E_ZERO``
    (preserving sign), creating a flat clamp plateau where ``S(e)`` is
    constant; keeping both stencil points outside ``[-_E_ZERO, +_E_ZERO]``
    avoids differencing across that plateau or the ``E = 0`` branch point."""
    lo, hi = ec - _CDIFF_STEP, ec + _CDIFF_STEP
    if abs(ec) > _CDIFF_GUARD and (lo > 0) == (hi > 0):
        return (tab.shift_exact(l, hi) - tab.shift_exact(l, lo)) \
            / (2 * _CDIFF_STEP)
    side = 1.0 if ec >= 0 else -1.0
    ec_safe = side * max(abs(ec), 50 * _E_ZERO)
    step = side * max(min(_CDIFF_STEP, abs(ec) * 0.5), 50 * _E_ZERO)
    return (tab.shift_exact(l, ec_safe + step) - tab.shift_exact(l, ec_safe)) \
        / step


def _norm_wkey(wkey):
    """Normalise a width-dict key to ``(pair, l, s)`` (s default 0.0)."""
    if len(wkey) == 2:
        pair, l = wkey
        s = 0.0
    else:
        pair, l, s = wkey
    return pair, int(l), float(s)


def _jpi_str(J: float, parity) -> str:
    body = f"{int(round(2 * J))}/2" if abs(2 * J - round(2 * J)) < _HALF_INT_TOL and \
        round(2 * J) % 2 else f"{int(round(J))}"
    suff = "" if parity is None else ("+" if parity > 0 else "-")
    return body + suff


def _pair_label(pair: Pair) -> str:
    return pair.name if pair.name is not None else f"z{pair.z1}-{pair.z2}"


def _m_surface(b, jl, rho_djl):
    """THM transfer amplitude M_l = (B - 1) j_l - rho j_l' (without C_l)
    for a boundary value ``b`` (real, or complex S + iP)."""
    return (b - 1.0) * jl - rho_djl


# ---------------------------------------------------------------------------
# Fast conditioning-safe linear-algebra kernels for batched level matrices
# ---------------------------------------------------------------------------
#: relative determinant threshold for the closed-form symmetric 3x3 inverse:
#: rows with ``|det| <= _INV3X3_DET_TOL * r0 * r1 * r2`` (or non-finite
#: det/bound) fall back to ``np.linalg.inv``, keeping relative error < 2e-14
#: across condition numbers up to 1e12.
_INV3X3_DET_TOL = 1e-3

#: grid-size / matrix-size thresholds where vectorized partial-pivoting LU in
#: ``(nl, nl, nE)`` layout beats LAPACK's per-slice batched ``np.linalg.solve``
#: for a single RHS column (eliminates per-slice LAPACK call overhead on large
#: grids such as nE=19000, nl=6); ``_VEC_LU_MIN_N`` is also the smallest level
#: count above the exact closed-form 1x1/2x2/3x3 inverses.
_VEC_LU_MIN_GRID = 4096
_VEC_LU_MIN_N = 4
_VEC_LU_MAX_N = 8


class _SolvedCols:
    """Internal channel-space solve payload stored in ``_eval_context_channel``:
    holds ``Y = A(E) @ G[:, rhs_cols]`` (shape ``(nE, nl, len(rhs_cols))``) and
    a ``{channel_index: col_position}`` lookup so downstream consumers project
    ``G[:, c_out]^T @ Y[:, :, pos]`` without forming the full ``(nE, nl, nl)``
    inverse."""

    __slots__ = ("rhs_cols", "col_pos", "Y")

    def __init__(self, rhs_cols: tuple[int, ...], Y: np.ndarray):
        self.rhs_cols = rhs_cols
        self.col_pos = {c: i for i, c in enumerate(rhs_cols)}
        self.Y = Y


def _inv2x2_sym(a: np.ndarray) -> np.ndarray:
    """Exact closed-form inverse for a batch ``(nE, 2, 2)`` of complex
    symmetric matrices, with clean fallback to ``np.linalg.inv`` on any row
    where the determinant overflows, underflows, or vanishes."""
    a00 = a[:, 0, 0]
    a01 = a[:, 0, 1]
    a11 = a[:, 1, 1]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        det = a00 * a11 - a01 * a01
        inv_det = 1.0 / det
        bad = (~np.isfinite(det)) | (~np.isfinite(inv_det))
        if np.any(bad):
            inv_det = np.where(bad, 0.0, inv_det)
        out = np.empty_like(a)
        out[:, 0, 0] = a11 * inv_det
        out[:, 0, 1] = out[:, 1, 0] = -a01 * inv_det
        out[:, 1, 1] = a00 * inv_det
    if np.any(bad):
        out[bad] = np.linalg.inv(a[bad])
    return out


def _inv3x3_sym(a: np.ndarray) -> np.ndarray:
    """Conditioning-guarded closed-form inverse for a batch ``(nE, 3, 3)`` of
    complex symmetric matrices.  Rows whose determinant is non-finite or
    smaller than ``_INV3X3_DET_TOL * r0 * r1 * r2`` fall back to
    ``np.linalg.inv`` so cofactor cancellation never degrades accuracy even
    at high condition numbers."""
    a00 = a[:, 0, 0]
    a01 = a[:, 0, 1]
    a02 = a[:, 0, 2]
    a11 = a[:, 1, 1]
    a12 = a[:, 1, 2]
    a22 = a[:, 2, 2]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        c00 = a11 * a22 - a12 * a12
        c01 = a02 * a12 - a01 * a22
        c02 = a01 * a12 - a02 * a11
        c11 = a00 * a22 - a02 * a02
        c12 = a01 * a02 - a00 * a12
        c22 = a00 * a11 - a01 * a01
        det = a00 * c00 + a01 * c01 + a02 * c02
        r0 = np.abs(a00) + np.abs(a01) + np.abs(a02)
        r1 = np.abs(a01) + np.abs(a11) + np.abs(a12)
        r2 = np.abs(a02) + np.abs(a12) + np.abs(a22)
        bound = r0 * r1 * r2
        bad = ((~np.isfinite(det)) | (~np.isfinite(bound))
               | (np.abs(det) <= _INV3X3_DET_TOL * bound))
        inv_det = np.where(bad, 0.0, 1.0 / det)
        bad = bad | (~np.isfinite(inv_det))
        if np.any(bad):
            inv_det = np.where(bad, 0.0, inv_det)
        out = np.empty_like(a)
        out[:, 0, 0] = c00 * inv_det
        out[:, 0, 1] = out[:, 1, 0] = c01 * inv_det
        out[:, 0, 2] = out[:, 2, 0] = c02 * inv_det
        out[:, 1, 1] = c11 * inv_det
        out[:, 1, 2] = out[:, 2, 1] = c12 * inv_det
        out[:, 2, 2] = c22 * inv_det
    if np.any(bad):
        out[bad] = np.linalg.inv(a[bad])
    return out


def _vec_lu_solve_1(A: np.ndarray, b_vec: np.ndarray) -> np.ndarray | None:
    """In-place partial-pivoting Gaussian elimination for ``A[:, :, e] x = b``
    with ``A`` shape ``(nl, nl, nE)`` complex128 and real RHS ``b_vec`` shape
    ``(nl,)``.  Returns ``(nE, nl, 1)`` complex128, or ``None`` if any exact
    zero pivot is encountered (caller falls back to ``np.linalg.solve``)."""
    nl, _, nE = A.shape
    B = np.broadcast_to(b_vec[:, None], (nl, nE)).astype(
        np.complex128, copy=True)
    idx_e = np.arange(nE)
    for k in range(nl - 1):
        col = A[k:, k, :]
        # Overflow-free LAPACK izamax L1 norm (safe even at |A| ~ 1e170).
        piv = k + np.argmax(np.abs(col.real) + np.abs(col.imag), axis=0)
        mask = piv != k
        if np.any(mask):
            em = idx_e[mask]
            pm = piv[mask]
            tmp = A[k, k:, em].copy()
            A[k, k:, em] = A[pm, k:, em]
            A[pm, k:, em] = tmp
            tmpb = B[k, em].copy()
            B[k, em] = B[pm, em]
            B[pm, em] = tmpb
        piv_val = A[k, k, :]
        if np.any(piv_val == 0.0):
            return None
        L = A[k + 1:, k, :] / piv_val
        A[k + 1:, k + 1:, :] -= L[:, None, :] * A[k, k + 1:, :][None, :, :]
        B[k + 1:, :] -= L * B[k, :][None, :]
    if np.any(A[nl - 1, nl - 1, :] == 0.0):
        return None
    for k in range(nl - 1, -1, -1):
        for j in range(k + 1, nl):
            B[k] -= A[k, j] * B[j]
        B[k] /= A[k, k]
    return np.ascontiguousarray(B.T)[:, :, None]


# ---------------------------------------------------------------------------
# Brune S-tilde (per channel)
# ---------------------------------------------------------------------------
#: near-degenerate-energy threshold for the smooth S'(E) Taylor-limit branch
#: below (see _stilde's docstring for why this policy differs from
#: brune.physical_to_formal's _DEGENERACY_TOL: an MCMC likelihood must stay
#: continuous, so this branch is a smooth limit, not a refusal).  Absolute,
#: not scaled to the case's energy range -- a case with resonances spaced
#: much closer than 1e-6 MeV would not get the benefit of this branch.
_STILDE_DEGENERACY_TOL = 1e-6


def _open_eta(pair, e_c):
    """``(open, e_safe, eta)`` at channel energies ``e_c``: ``open = e_c >
    0``, ``e_safe`` = ``e_c`` with closed points set to 1.0 (so ``eta`` is
    finite there), ``eta`` = real Sommerfeld parameter at ``e_safe``."""
    open_c = e_c > 0
    e_safe = np.where(open_c, e_c, 1.0)
    return open_c, e_safe, np.real(pair.eta(e_safe))


def _stilde_neutral_swave(ers: np.ndarray, c0: float):
    """Exact Brune S-tilde ``(const, slope)`` for a neutral (``Z1*Z2 = 0``)
    ``l = 0`` channel, where ``S_0(E) = -c0 * sqrt(-E)`` for ``E < 0`` and
    ``0`` for ``E >= 0`` (``c0 = sqrt(2 mu) R / hbar c``).

    Avoids both spline Gibbs ringing across the ``E = 0`` square-root cusp
    and the diverging Taylor derivative ``S_0'(E_m) = c0 / (2 sqrt(-E_m))``
    as ``E_m -> 0-`` or when ``(E_i, E_j)`` straddles ``E = 0``:

    * Diagonal (``i == j``): ``const = S_0(E_i)``, ``slope = 0``.
    * Both open (``E_i >= 0, E_j >= 0``): ``const = 0``, ``slope = 0``.
    * Both closed (``E_i < 0, E_j < 0``, ``r = sqrt(-E)``): the ``(r_i - r_j)``
      factor cancels analytically in Brune Eq. (33), giving
      ``slope = c0 / (r_i + r_j)`` and ``const = -c0 * r_i * r_j / (r_i + r_j)``
      with zero subtractive cancellation even at ``E_i == E_j``.  Clamping
      ``r_sum = max(r_i + r_j, 2 * sqrt(_E_ZERO))`` prevents divergence when
      both levels approach ``0-`` simultaneously while staying exact wherever
      ``r_i + r_j >= 2 * sqrt(_E_ZERO)``.
    * Straddling (``e_neg < 0 <= e_pos``, ``r_neg = sqrt(-e_neg)``,
      ``d = e_pos - e_neg``): exact Brune secant ``slope = c0 * r_neg / d``
      and ``const = -e_pos * slope``, with the same continuous slope ceiling
      ``d_eff = max(d, 2 * r_neg * sqrt(_E_ZERO))`` as both energies approach
      threshold.
    """
    n = len(ers)
    r = np.sqrt(np.maximum(-ers, 0.0))
    const = np.diag(-c0 * r).astype(float)
    slope = np.zeros((n, n), dtype=float)
    r_floor = 2.0 * math.sqrt(_E_ZERO)
    for i in range(n):
        for j in range(i + 1, n):
            ei, ej = ers[i], ers[j]
            if ei >= 0.0 and ej >= 0.0:
                sl, cn = 0.0, 0.0
            elif ei < 0.0 and ej < 0.0:
                rsum = max(r[i] + r[j], r_floor)
                sl = c0 / rsum
                cn = -c0 * r[i] * r[j] / rsum
            else:
                if ei < 0.0:
                    r_neg, e_pos, d = r[i], ej, ej - ei
                else:
                    r_neg, e_pos, d = r[j], ei, ei - ej
                d_eff = max(d, r_neg * r_floor)
                sl = c0 * r_neg / d_eff
                cn = -e_pos * sl
            slope[i, j] = slope[j, i] = sl
            const[i, j] = const[j, i] = cn
    return const, slope


def _stilde(svals, ers, shift_interp, shift_interp_deriv,
            neutral_swave_c0: float | None = None):
    """Brune S-tilde matrix split as (const, slope): S~_ij(E)=const+slope*E.

    (Brune, Phys. Rev. C, 2002) Eq. 33.  ``shift_interp``/``shift_interp_deriv``
    are S(E), S'(E) callables used only on the degenerate off-diagonal limit.
    When ``neutral_swave_c0`` (``sqrt(2 mu) R / hbar c``) is given for a
    neutral (``Z1*Z2 = 0``) ``l = 0`` channel, delegates to the exact
    threshold-guarded closed form :func:`_stilde_neutral_swave`.

    The same pairwise algebra appears in :func:`mrmpy.brune.physical_to_formal`
    (Eqs. 20-21) with a different degenerate-energy policy: here near-equal
    ``ers`` take the smooth S'(E) Taylor limit (an MCMC likelihood must stay
    continuous as two sampled energies cross), while the one-off parameter
    conversion refuses degenerate energies outright.
    """
    ers = np.asarray(ers, dtype=float)
    if neutral_swave_c0 is not None:
        return _stilde_neutral_swave(ers, float(neutral_swave_c0))
    svals = np.asarray(svals, dtype=float)
    n = len(ers)
    const = np.diag(svals).astype(float).copy()
    slope = np.zeros((n, n))
    slope_o, const_o, deg = _brune._divided_differences(
        ers, svals, _STILDE_DEGENERACY_TOL)       # deg includes the diagonal
    off = ~deg
    slope[off] = slope_o[off]
    const[off] = const_o[off]
    for i, j in zip(*np.nonzero(deg & ~np.eye(n, dtype=bool))):
        mid = 0.5 * (ers[i] + ers[j])
        sp = float(shift_interp_deriv(mid))
        sm = float(shift_interp(mid))
        slope[i, j] = sp
        const[i, j] = sm - mid * sp
    return const, slope


class MRMModel:
    """Modified R-matrix forward model: theta -> cross section.

    Each reaction's ``observable`` selects the branch: ``"hoes"`` (default)
    -- the THM half-off-energy-shell cross section, via ``_sigma_hoes``;
    ``"sigma"``/``"sfactor"`` -- the ordinary on-shell angle-integrated
    cross section / astrophysical S-factor, via ``_sigma_integrated`` and
    the resonant collision-matrix elements ``_resonant_T``; ``"dsigma"``
    (differential) -- via ``dsigma_at_angle`` at an explicit c.m. angle
    (a per-dataset quantity, not declared on ``Reaction``), entrance !=
    exit is the reaction branch and entrance == exit is elastic
    scattering (Coulomb amplitude + Rutherford interference + Mott for
    identical spin-0 pairs).
    All branches share one interior per-J^pi level matrix
    (``_group_amat``); only the channel surface differs.

    Parameters
    ----------
    levels : list[Level]
        The R-matrix levels; each carries its J^pi, energy and per-channel
        reduced widths.  Interference membership is automatic: all levels
        sharing the same J^pi form one level matrix (AZURE2 ``JGroup``
        semantics), unless ``Level.interference``/``interference_group``
        or the global ``interference`` option say otherwise.
    reactions : list[Reaction] or Reaction
        The measured entrance->exit cross sections (a bare Reaction is
        wrapped).  The first reaction's entrance pair defines the internal
        entrance-c.m. energy frame.
    e_grid : array
        Entrance-c.m. energy grid (MeV) for the unsmeared cross section.
    energy_frame : "cm" or "excitation"
        Frame of ``Level.energy`` (and ``er_bounds``): entrance c.m. or
        compound-nucleus excitation.  ``e_grid``/data are always c.m.
    er_bounds : (lo, hi)
        Range (in ``energy_frame``) over which the boundary-constant
        interpolants B = S(E_R) must be valid.
    b_step : float
        Node spacing (MeV) of the boundary spline window.
    parametrization : "formal" or "brune"
    M_boundary : "onshell", "lowest-level", "ref-level" or "per-level"
        Boundary value B in the transfer amplitude
        M_l = (B - 1) j_l(rho) - rho j_l'(rho) of the HOES branch.
        ``"onshell"`` (default, both modes): B = S(E) + i P(E) at the actual
        entrance energy, common to all levels, with P = 0 below the
        entrance threshold (Tribble et al.,
        Rep. Prog. Phys., 2014, Eq. 2.79; strictly Barker-invariant).
        ``"lowest-level"``: the real S(E_R) of the lowest-energy level of
        each J^pi group (fixed at construction from the declared energies);
        emits a warning on HOES models because it breaks Barker invariance.
        ``"ref-level"``: S(E_R) of the level flagged ``boundary_level=True``
        (exactly one per multi-level group); emits a warning on HOES models
        because it breaks Barker invariance.  ``"per-level"`` (Brune only):
        each level its own S(E_R) (ApJ 777, 143 (2013), Eqs. 14-15); in
        formal mode it warns and falls back to ``"lowest-level"``.
        ``"per-level"`` is meant for non-interfering levels only; on
        interfering groups (N >= 2) the model warns that the obtained
        parameters are not observable ones.  In formal mode
        the level-matrix boundary constant B_c is taken at the same
        reference level (the flagged one with ``"ref-level"``, otherwise
        the lowest-energy one).
    M_penetrability : bool
        Diagnostic-only knob: ``False`` drops the i P term from B in M
        (only valid with ``M_boundary="onshell"`` and ``M_coulomb=False``;
        emits a diagnostic-only ``UserWarning`` and is refused by
        :class:`~mrmpy.spec.FitSpec` / :func:`~mrmpy.fit.run_fit`).
    M_coulomb : bool
        ``True`` adds the Coulomb external term C_l
        (:func:`mrmpy.coulomb.coulomb_term`) to M, M_l + C_l, with every
        ``M_boundary`` value; computed once per HOES reaction here (0 for a
        neutral entrance).  Default ``False``, and it stays off in
        calculations: it is a diagnostic, to
        check that C_l is small compared with M, which the factorised form
        of the cross section and the plane-wave approximation rely on.
        :meth:`coulomb_term` returns C_l and M_l whatever this flag is.
    level_matrix : "invert" or "solve"
        ``"invert"`` (default) inverts each level matrix.  ``"solve"``
        (HOES-only models) solves for each entrance vector instead of
        inverting; results agree with the default to round-off.  Do not
        use it when several reactions share one model: each reaction then
        solves separately instead of reusing one inverse, which is slower.
        Predictions evaluated by
        ``mrmpy calculate`` count as reactions of the model, so a
        ``"solve"`` model with an on-shell prediction is refused there.
    validate_channels : bool
        Reject channels violating the angular-momentum/parity selection
        rules (active when the pairs carry fragment spins).
    interference : bool
        Global default of the per-level ``Level.interference`` flag
        (``True``: levels sharing a J^pi interfere through one level
        matrix).  A non-interfering level is its own single-level group,
        so the J^pi terms add incoherently (isolated-resonance
        approximation, ApJ 777, 143 (2013), Eq. 14; not unitary
        for overlapping levels).  Refused for ``dsigma`` reactions.
    cache, cache_dir :
        Cache the (expensive) shift/penetrability tables on disk.
    """

    def __init__(self, levels, reactions, e_grid, energy_frame="cm",
                 er_bounds=(-1.0, 2.0), b_step=0.002,
                 parametrization="formal", M_boundary="onshell",
                 M_penetrability=True, M_coulomb=False,
                 validate_channels=True, cache=True, cache_dir=None,
                 form_factor="pwia", form_factor_e_ref=None,
                 level_matrix="invert", interference=True):
        if level_matrix not in ("invert", "solve"):
            raise ValueError("level_matrix must be 'invert' or 'solve'")
        if form_factor not in ("pwia", "frozen", "envelope"):
            raise ValueError("form_factor must be 'pwia', 'frozen' or "
                             "'envelope'")
        if parametrization not in ("formal", "brune"):
            raise ValueError("parametrization must be 'formal' or 'brune'")
        if M_boundary not in _M_BOUNDARY_VALUES:
            raise ValueError(f"M_boundary must be one of "
                             f"{list(_M_BOUNDARY_VALUES)}, got {M_boundary!r}")
        if not M_penetrability and M_boundary != "onshell":
            raise ValueError("M_penetrability=False is only valid with "
                             "M_boundary='onshell'")
        if not M_penetrability and M_coulomb:
            raise ValueError(
                "M_penetrability=False cannot be combined with "
                "M_coulomb=True: M_penetrability=False is a diagnostic-only "
                "option for testing the boundary without penetrability or "
                "Coulomb terms (both P and C must be off)")
        if M_boundary == "per-level" and parametrization == "formal":
            warnings.warn("M_boundary='per-level' is defined only for "
                          "parametrization='brune'; falling back to "
                          "'lowest-level' in formal mode", stacklevel=2)
            M_boundary = "lowest-level"
        if M_coulomb and form_factor != "pwia":
            raise ValueError(_COULOMB_PWIA_ONLY)
        if energy_frame not in ("cm", "excitation"):
            raise ValueError("energy_frame must be 'cm' or 'excitation'")

        if isinstance(reactions, Reaction):
            reactions = [reactions]
        self.reactions = list(reactions)
        if not self.reactions:
            raise ValueError("at least one Reaction is required")
        if level_matrix == "solve" and any(r.observable != "hoes"
                                           for r in self.reactions):
            raise ValueError("level_matrix='solve' is available only for "
                             "HOES-only models (every reaction "
                             "observable 'hoes'; predictions evaluated by "
                             "'mrmpy calculate' count as reactions of the "
                             "model, so an on-shell prediction is refused "
                             "there)")
        self.level_matrix = level_matrix
        self.user_levels = list(levels)
        self.e_grid = np.asarray(e_grid, dtype=float)
        if self.e_grid.ndim != 1 or self.e_grid.size < 2 or \
                np.any(np.diff(self.e_grid) <= 0):
            raise ValueError("e_grid must be a strictly increasing 1-D array")
        self.parametrization = parametrization
        self.M_boundary = M_boundary
        self.M_penetrability = bool(M_penetrability)
        self.M_coulomb = bool(M_coulomb)
        # kept for the on-demand C_l tables (coulomb_term)
        self._cache, self._cache_dir = cache, cache_dir
        #: THM transfer-amplitude variant -- a DIAGNOSTIC knob, see
        #: ``_form_factor_variant``.  "pwia" (default) is the published
        #: (ApJ 777, 143 (2013)) Eq. 15 expression and the only one to use for
        #: physics results; "frozen" and "envelope" are diagnostic-only
        #: surrogates (for testing the nodes of M_l) and must never be used to
        #: obtain physical fit parameters.
        self.form_factor = form_factor
        self.form_factor_e_ref = form_factor_e_ref
        self.energy_frame = energy_frame

        # reference entrance pair defines the internal entrance-c.m. frame
        ref = self.reactions[0].entrance
        ref_shift = ref.separation_energy + ref.excitation_energy

        # level energies (and er_bounds) are given in ``energy_frame``; the
        # engine works in entrance c.m.  The parameter vector keeps the
        # declared frame; ``_scatter`` subtracts this shift for the engine.
        self._eshift = 0.0 if energy_frame == "cm" else ref_shift
        #: compound-nucleus excitation energy minus entrance-c.m. energy,
        #: ``E_x = E_cm + excitation_shift`` -- independent of
        #: ``energy_frame`` (always the reference entrance pair's own
        #: threshold), so plotting code can offer both x-axes regardless
        #: of which frame the levels were declared in.
        self.excitation_shift = ref_shift

        # --- assemble J^pi groups (auto: one level matrix per J^pi) -----
        self.groups, self._level_pos = _assemble_groups(
            self.user_levels, validate_channels, bool(interference))
        if any(r.observable == "dsigma" for r in self.reactions):
            jp = [(g.jr, g.parity) for g in self.groups]
            if len(set(jp)) < len(jp) or any(
                    not level_interferes(lv.interference,
                                         lv.interference_group,
                                         bool(interference))
                    for lv in self.user_levels):
                raise ValueError(
                    "dsigma reactions need one level matrix per J^pi: "
                    "non-interfering levels and interference_group tags "
                    "split a J^pi, but the Z-bar angular combination and "
                    "the hard-sphere/Coulomb term are defined per J^pi")
        #: per group, ``(start, n_levels, n_channels)``: the group's block
        #: of the physics theta is ``theta[start:start + n_levels*(1 + n_channels)]``
        self._gslices = []
        start = 0
        for g in self.groups:
            nlev, nc = len(g.levels), len(g.channels)
            self._gslices.append((start, nlev, nc))
            start += nlev * (1 + nc)
        #: per group, index of the level whose S_c(E_R) is the formal
        #: level-matrix boundary constant and, for "lowest-level"/
        #: "ref-level", the boundary value in M -- fixed once here from the
        #: declared energies (re-choosing it per theta would make the
        #: likelihood discontinuous where two sampled energies cross)
        self._ref_level = _reference_levels(
            self.groups, self.user_levels, self._level_pos, M_boundary)
        # Single-entry cache for formal -> physical group conversion in
        # observed_widths / _anc2_both (keyed by (gi, ers bytes, G bytes))
        self._phys_cache = None

        # --- diagnostic / non-standard-physics warnings --------
        has_hoes = any(r.observable == "hoes" for r in self.reactions)
        if not self.M_penetrability:
            warnings.warn(
                "M_penetrability=False is a diagnostic-only option "
                "(drops i*P(E) from the THM transfer-amplitude boundary "
                "B = S(E) + i*P(E)) and must not be used for production "
                "fits.",
                UserWarning, stacklevel=2)
        if self.form_factor in ("frozen", "envelope"):
            warnings.warn(
                f"form_factor={self.form_factor!r} is a diagnostic-only "
                "surrogate (for testing the nodes of the THM transfer "
                "amplitude M_l) and must NEVER be used to obtain physical "
                "fit parameters; use form_factor='pwia' for physics "
                "results.",
                UserWarning, stacklevel=2)
        if has_hoes and M_boundary in ("lowest-level", "ref-level"):
            warnings.warn(
                f"M_boundary={M_boundary!r} fixes B = S(E_ref) in the "
                "THM transfer amplitude M_l and breaks Barker "
                "boundary-condition invariance (unlike the default "
                "M_boundary='onshell', which is strictly Barker-invariant); "
                "keep only for Lane-Thomas comparisons.",
                UserWarning, stacklevel=2)
        if M_boundary == "per-level":
            multi = [g.label for g in self.groups if len(g.levels) > 1]
            if multi:
                warnings.warn(
                    "M_boundary='per-level' is defined only for isolated, "
                    "non-interfering levels (ApJ 777, 143 (2013), "
                    f"Eqs. 14-15); the J^pi group(s) {', '.join(multi)} "
                    "contain several interfering levels, a combination with "
                    "no literature basis -- the obtained parameters are NOT "
                    "observable ones; use it only as a diagnostic model "
                    "variation.",
                    UserWarning, stacklevel=2)
        jp_counts: dict = {}
        for g in self.groups:
            jp = (g.jr, g.parity)
            jp_counts[jp] = jp_counts.get(jp, 0) + 1
        tagged_jps = {parse_jpi(lv.jpi) for lv in self.user_levels
                      if lv.interference_group is not None}
        split_jps = [_jpi_str(*jp) for jp in jp_counts
                     if jp_counts[jp] > 1 and jp in tagged_jps]
        if split_jps:
            warnings.warn(
                f"interference_group splits J^pi {', '.join(split_jps)} "
                "into multiple mutually incoherent subgroups; use only "
                "for isolated subgroups that can be considered "
                "non-interfering with each other (violates S-matrix "
                "unitarity otherwise).",
                UserWarning, stacklevel=2)

        ls_by_pair = self._build_tables(er_bounds, b_step, cache, cache_dir)

        # --- per-(reaction, angle) cache for the dsigma angle-dependent
        # scalars (P_L(cos theta), P_l(cos theta), f_C) -- see
        # ``_dsigma_angle_data``/``dsigma_at_angle``; keyed by
        # ``(reaction_index, angle)`` so repeated calls at the reaction's
        # own fixed angle (or any other) don't recompute.
        self._angle_cache = {}

        # --- per-reaction ingredients: THM transfer amplitude/flux (hoes) or the
        # on-shell flux/statistical factors (sigma/sfactor/dsigma) --------
        # (a plain loop, not a comprehension: before Python 3.12 a
        # comprehension is its own frame and would shift the warning's
        # ``stacklevel`` in ``_hoes_data`` off the caller)
        self._rxn_data = []
        for r in self.reactions:
            self._rxn_data.append(self._hoes_data(r, ls_by_pair)
                                  if r.observable == "hoes"
                                  else self._onshell_data(r))
        if self.M_coulomb:
            for ri, r in enumerate(self.reactions):
                if r.observable == "hoes":
                    self._coulomb_C(ri)
        self._build_eval_plans()

    def _pair_offset(self, pair: Pair) -> float:
        return self.excitation_shift - (pair.separation_energy
                                        + pair.excitation_energy)

    def _build_tables(self, er_bounds, b_step, cache, cache_dir):
        """Collect the pairs and build their S/P tables and the
        theta-independent level-matrix pieces; returns the entrance
        ``l`` sets per pair."""
        # --- collect pairs, offsets ------------------------------------
        pairs = []
        for g in self.groups:
            for ch in g.channels:
                if ch.pair not in pairs:
                    pairs.append(ch.pair)
        for r in self.reactions:
            for p in (r.entrance, r.exit):
                if p not in pairs:
                    pairs.append(p)
        self.pairs = pairs
        self.offsets = {p: self._pair_offset(p) for p in pairs}

        # --- per-pair S/P tables on each pair's channel-frame grid ------
        ls_by_pair = {p: set() for p in pairs}
        for g in self.groups:
            for ch in g.channels:
                ls_by_pair[ch.pair].add(int(ch.l))

        self.tab, self.P = {}, {}
        bwin = np.arange(er_bounds[0] - self._eshift,
                         er_bounds[1] - self._eshift + b_step, b_step)
        for p in pairs:
            ls = ls_by_pair[p] or {0}
            off = self.offsets[p]
            eg = self.e_grid + off
            bg = bwin + off
            tab = ChannelTables(p, ls, eg, bg, cache=cache, cache_dir=cache_dir)
            self.tab[p] = tab
            self.P[p] = {l: tab.P[l].copy() for l in ls}

        # --- pre-stacked per-group channel tables on each JGroup and
        # deduplicated (pair, l) metadata for _group_amat (eliminates
        # per-channel (nE, nl, nl) temporaries in the MCMC hot loop) ----
        e = self.e_grid
        nE = e.size
        brune = self.parametrization == "brune"
        self._group_chan_meta = []
        for g in self.groups:
            chans = g.channels
            nc = len(chans)
            nl = len(g.levels)
            if nc:
                S_stack = np.ascontiguousarray(
                    np.column_stack([self.tab[ch.pair].S[ch.l]
                                     for ch in chans]),
                    dtype=float)
                P_stack = np.ascontiguousarray(
                    np.column_stack([np.real(self.P[ch.pair][ch.l])
                                     for ch in chans]),
                    dtype=float)
                L_stack = np.ascontiguousarray(
                    S_stack + 1j * P_stack, dtype=np.complex128)
            else:
                S_stack = np.empty((nE, 0), dtype=float)
                P_stack = np.empty((nE, 0), dtype=float)
                L_stack = np.empty((nE, 0), dtype=np.complex128)
            g.S_stack = S_stack
            g.P_stack = P_stack
            g.L_stack = L_stack
            if nl >= 2 and nc:
                L_aug = np.empty((nE, nc + 2), dtype=np.complex128)
                L_aug[:, :nc] = -L_stack
                L_aug[:, nc] = e if brune else -e
                L_aug[:, nc + 1] = 1.0
                g.L_aug_base = L_aug
                if nE >= _VEC_LU_MIN_GRID and _VEC_LU_MIN_N <= nl <= _VEC_LU_MAX_N:
                    g.L_aug_T_base = np.ascontiguousarray(L_aug.T)
                else:
                    g.L_aug_T_base = None
            else:
                g.L_aug_base = None
                g.L_aug_T_base = None

            # Group channels by unique (pair, l) so Brune _stilde and formal
            # shift_interp are evaluated once per distinct (pair, l).
            key_order: list = []
            by_key: dict = {}
            for c, ch in enumerate(chans):
                key = (ch.pair, ch.l)
                if key not in by_key:
                    key_order.append(key)
                    by_key[key] = []
                by_key[key].append(c)
            meta = []
            for pair, l in key_order:
                tab = self.tab[pair]
                off = self.offsets[pair]
                neutral_c0 = (
                    math.sqrt(2.0 * pair.mu) * pair.radius / HBARC
                    if pair.z1 * pair.z2 == 0 and l == 0
                    else None
                )
                def _s_fn(x, _l=l, _t=tab):
                    return float(_t.shift_interp(_l, x))

                def _ds_fn(x, _l=l, _t=tab):
                    return float(_t.shift_interp_deriv(_l, x))

                meta.append((tab, off, l, neutral_c0, _s_fn, _ds_fn,
                             tuple(by_key[(pair, l)])))
            self._group_chan_meta.append(tuple(meta))

        # --- per-group sqrt(P) surface (on-shell branch only): theta-
        # independent (depends only on e_grid/offsets/P), so precompute it
        # once per J^pi group here instead of rebuilding it on every
        # ``_resonant_T`` call.  P = 0 at/below threshold (Lane & Thomas
        # 1958, Eq. II.4.4a).
        self._group_sqrtP = []
        for g in self.groups:
            chans = g.channels
            nc = len(chans)
            sqrtP = np.empty((self.e_grid.size, nc))
            for c, ch in enumerate(chans):
                ec = self.tab[ch.pair].e_grid
                pf = np.where(ec > 0, np.real(self.P[ch.pair][ch.l]), 0.0)
                sqrtP[:, c] = np.sqrt(np.clip(pf, 0.0, None))
            self._group_sqrtP.append(sqrtP)
        return ls_by_pair

    def _build_eval_plans(self) -> None:
        """Precompute per-(reaction, group) channel index maps, masked exit
        penetrabilities, and the minimal channel-solve RHS column sets used
        by :meth:`_eval_context_channel`."""
        # Per-reaction, per-group channel indices & masked exit weights
        self._hoes_plan: list[list | None] = []
        self._onshell_plan: list[list | None] = []
        for ri, r in enumerate(self.reactions):
            rd = self._rxn_data[ri]
            if r.observable == "hoes":
                open_exit = rd["open_exit"]
                gplans = []
                for g in self.groups:
                    chans = g.channels
                    ent_idx = tuple(c for c, ch in enumerate(chans)
                                    if ch.pair == r.entrance)
                    exit_idx = tuple(c for c, ch in enumerate(chans)
                                     if ch.pair == r.exit)
                    w = self._spin_weight(g)
                    exit_w = tuple(
                        (w * 2.0) * np.where(
                            open_exit, np.real(self.P[chans[c].pair][chans[c].l]),
                            0.0)
                        for c in exit_idx)
                    gplans.append((ent_idx, exit_idx, exit_w))
                self._hoes_plan.append(gplans)
                self._onshell_plan.append(None)
                # Precompute |M_onshell|^2 when M_boundary == "onshell"
                if self.M_boundary == "onshell":
                    c_map = rd.get("C") if self.M_coulomb else None
                    m_abs2 = {}
                    for l, mval in rd["m_onshell"].items():
                        ff = mval + c_map[l] if c_map is not None else mval
                        m_abs2[l] = ff.real * ff.real + ff.imag * ff.imag
                    rd["m_onshell_abs2"] = m_abs2
            else:
                gplans = []
                for g in self.groups:
                    chans = g.channels
                    ent_idx = [c for c, ch in enumerate(chans)
                               if ch.pair == r.entrance]
                    exit_idx = [c for c, ch in enumerate(chans)
                                if ch.pair == r.exit]
                    gplans.append((ent_idx, exit_idx, 2.0 * g.jr + 1.0))
                self._onshell_plan.append(gplans)
                self._hoes_plan.append(None)

        # Minimal RHS columns per group for channel-space solve when nl >= 4
        # (M_boundary="per-level" requires per-level energy-dependent vertices
        # so it stays on full amat / level_matrix="solve").
        all_hoes = all(r.observable == "hoes" for r in self.reactions)
        rhs_cols_list: list[tuple[int, ...] | None] = []
        for gi, g in enumerate(self.groups):
            nl, nc = len(g.levels), len(g.channels)
            if nl < _VEC_LU_MIN_N or self.M_boundary == "per-level":
                rhs_cols_list.append(None)
                continue
            if all_hoes:
                ent_set: set[int] = set()
                exit_set: set[int] = set()
                for gplans in self._hoes_plan:
                    ent_idx, exit_idx, _ = gplans[gi]
                    if ent_idx and exit_idx:
                        ent_set.update(ent_idx)
                        exit_set.update(exit_idx)
                if not ent_set or not exit_set:
                    rhs_cols_list.append(())
                    continue
                cols = tuple(sorted(
                    ent_set if len(ent_set) <= len(exit_set) else exit_set))
                rhs_cols_list.append(cols if len(cols) < nl else None)
            else:
                # On-shell (_resonant_T) needs all nc columns of A @ G;
                # solving for nc < nl columns is faster than full nl x nl inv.
                rhs_cols_list.append(tuple(range(nc)) if 0 < nc < nl else None)
        self._channel_rhs_cols = tuple(rhs_cols_list)

    def _hoes_data(self, r: Reaction, ls_by_pair) -> dict:
        """THM transfer-amplitude and flux ingredients of a HOES reaction."""
        ent, ex = r.entrance, r.exit
        e_ent = self.tab[ent].e_grid
        # no half-off-shell momentum where E + binding_energy <= 0:
        # M = 0 there (HOES curve 0), one warning per reaction
        ok = e_ent + r.binding_energy > 0
        if not ok.all():
            warnings.warn(
                f"reaction {r.label!r}: entrance channel energy + "
                "binding_energy <= 0 on part of e_grid; the "
                "transfer amplitude M is set to 0 there (HOES "
                "curve 0)", stacklevel=3)
        rho = (np.sqrt(2 * ent.mu * np.where(
            ok, e_ent + r.binding_energy, 0.0))
               * ent.radius / HBARC)
        ent_ls = ls_by_pair[ent] or {0}
        jl = {l: spherical_jn(l, rho) for l in ent_ls}
        rho_djl = {l: rho * spherical_jn(l, rho, derivative=True)
                   for l in ent_ls}
        if self.form_factor != "pwia":
            with np.errstate(divide="ignore"):
                jl, rho_djl = self._form_factor_variant(
                    rho, jl, rho_djl, ent_ls)
        if not ok.all():
            jl = {l: np.where(ok, v, 0.0) for l, v in jl.items()}
            rho_djl = {l: np.where(ok, v, 0.0)
                       for l, v in rho_djl.items()}
        # M_boundary="onshell": B = S(E) + i P(E) at the actual
        # entrance energy (Tribble et al., Rep. Prog. Phys., 2014,
        # Eq. 2.79); P = 0 below the entrance threshold.  theta-independent,
        # so precomputed.
        pen = 1.0 if self.M_penetrability else 0.0
        m_onshell = {
            l: _m_surface(self.tab[ent].S[l] + 1j * pen * np.where(
                e_ent > 0, np.real(self.P[ent][l]), 0.0), jl[l], rho_djl[l])
            for l in ent_ls}
        # no flux below the exit threshold: mask closed exit channels
        # (E_exit <= 0) explicitly so both exit_momentum=False and
        # exit_momentum=True vanish cleanly without NaNs
        e_ex = self.tab[ex].e_grid
        open_exit = e_ex > 0
        kf = np.sqrt(2 * ex.mu * np.where(open_exit, e_ex, 0.0)) / HBARC
        return {"jl": jl, "rho_djl": rho_djl, "m_onshell": m_onshell,
                "kf": kf, "mu_f": ex.mu, "open_exit": open_exit}

    def _onshell_data(self, r: Reaction) -> dict:
        """On-shell flux/statistical factors (and, for ``dsigma``, the
        angular precompute) of a sigma/sfactor/dsigma reaction."""
        ent, ex = r.entrance, r.exit
        # on-shell (sigma/sfactor/dsigma): k_in^2(E) and
        # exp(2 pi eta_in(E)) masked to 0 below the entrance
        # threshold (no NaN), and the explicit statistical factor
        # 1/((2I1+1)(2I2+1)) -- unlike the hoes branch, which folds
        # Pair.i1i2_factor into the dataset's norm instead.
        e_ent = self.tab[ent].e_grid
        open_ent, e_ent_safe, eta_in = _open_eta(ent, e_ent)
        k_in2 = 2 * ent.mu * e_ent_safe / HBARC ** 2
        # AZURE2's GetI1I2Factor is the reciprocal of i1i2_factor.
        i1i2 = 1.0 / ent.i1i2_factor
        # (1 + delta_12), (Hagino & Takigawa, Prog. Theor. Phys., 2012) App. B
        # (text after Eq. B.9, applied to Eq. 2.17): factor (1 + (-1)^l) in
        # the l-sum; only even l survive, so it is an overall 2.
        sym = 2.0 if ent.identical else 1.0
        sigma_pref = np.where(
            open_ent, sym * _FM2_TO_BARN * np.pi / k_in2 * i1i2, 0.0)
        sfactor_log_grid = np.where(
            open_ent, np.log(e_ent_safe) + 2.0 * np.pi * eta_in, -np.inf)
        d = {"open_ent": open_ent, "k_in2": k_in2, "i1i2": i1i2,
             "sigma_pref": sigma_pref, "sfactor_log_grid": sfactor_log_grid}
        # differential cross section: pathway/Z-bar/phase
        # precompute, all theta-independent.  entrance != exit is
        # the reaction branch; entrance == exit additionally builds
        # the elastic (Coulomb amplitude + diagonal-pathway)
        # ingredients inside ``_dsigma_precompute``.
        if r.observable == "dsigma":
            d.update(self._dsigma_precompute(ent, ex, self._cache,
                                             self._cache_dir))
        return d

    # ------------------------------------------------------------------
    # parameter vector: [ per group, per level: er, *gammas ] -- physics
    # only.  Norms/de live in ``mrmpy.spec.DataSet``/``FitSpec``, which
    # appends its own per-dataset nuisance tail after this physics prefix.
    # ------------------------------------------------------------------
    @property
    def n_params(self) -> int:
        return sum(nlev * (1 + nc) for _, nlev, nc in self._gslices)

    def _chan_tag(self, g: JGroup, ci: int) -> str:
        ch = g.channels[ci]
        base = f"{_pair_label(ch.pair)}_l{ch.l}"
        dup = sum(1 for c in g.channels
                  if f"{_pair_label(c.pair)}_l{c.l}" == base) > 1
        return base + (f"_s{ch.s:g}" if dup else "")

    @property
    def param_names(self):
        names = []
        for g in self.groups:
            for lv in g.levels:
                names.append(f"{lv.name}.E")
                names += [f"{lv.name}.{self._chan_tag(g, ci)}"
                          for ci in range(len(g.channels))]
        return names

    def theta0(self) -> np.ndarray:
        theta = []
        for g in self.groups:
            for lv in g.levels:
                theta += [lv.er, *lv.gammas]
        return np.array(theta, dtype=float)

    def _base(self, gi: int, li: int) -> int:
        start, _, nc = self._gslices[gi]
        return start + li * (1 + nc)

    def _resolve_level(self, level):
        """Return (gi, li, {(pair,l,s): channel_index}) for a Level object
        or an explicit (group_index, level_index) tuple."""
        if isinstance(level, Level):
            gi, li, cidx = self._level_pos[id(level)]
            return gi, li, cidx
        gi, li = level
        g = self.groups[gi]
        cidx = {(c.pair, c.l, c.s): i for i, c in enumerate(g.channels)}
        return gi, li, cidx

    def level_position(self, level):
        """``(group_index, level_index)`` of a user :class:`Level` (or pass
        an explicit tuple through).  Useful for indexing
        :meth:`observed_widths`."""
        gi, li, _ = self._resolve_level(level)
        return gi, li

    def channel_index(self, level, channel) -> int:
        """Position of ``channel`` (``(pair, l[, s])`` key or int) in the
        channel list of ``level``'s group -- i.e. the index into a
        :meth:`observed_widths` row."""
        _, _, cidx = self._resolve_level(level)
        return channel if isinstance(channel, int) else cidx[_norm_wkey(channel)]

    def param_index(self, level, channel=None) -> int:
        """Flat theta index of a level parameter.

        ``level`` is a user :class:`Level` (or ``(group_index,
        level_index)``); ``channel`` is ``None``/``"E"`` for the energy, an
        ``int`` channel index, or a ``(pair, l[, s])`` width key.
        """
        gi, li, cidx = self._resolve_level(level)
        base = self._base(gi, li)
        if channel is None or channel == "E" or channel == "er":
            return base
        if isinstance(channel, int):
            c = channel
        else:
            c = cidx[_norm_wkey(channel)]
        return base + 1 + c

    def _scatter(self, theta):
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (self.n_params,):
            raise ValueError(f"theta must have shape ({self.n_params},)")
        ers, gam = [], []
        for start, nlev, nc in self._gslices:
            blk = theta[start:start + nlev * (1 + nc)].reshape(nlev, 1 + nc)
            ers.append(blk[:, 0] - self._eshift)   # declared frame -> c.m.
            gam.append(blk[:, 1:])
        return ers, gam

    def _resolve_reaction(self, reaction):
        if isinstance(reaction, Reaction):
            return self.reactions.index(reaction)
        if isinstance(reaction, str):
            for i, r in enumerate(self.reactions):
                if r.label == reaction:
                    return i
            raise KeyError(f"no reaction with label {reaction!r}")
        return int(reaction)

    # ------------------------------------------------------------------
    # physics
    # ------------------------------------------------------------------
    def _spin_weight(self, group: JGroup) -> float:
        """Statistical weight (2J+1) (see spin note 2C). The reaction-
        constant 1/(J_a J_A) denominator is folded into the dataset's
        ``norm`` instead."""
        return 2 * group.jr + 1

    def _form_factor_variant(self, rho, jl, rho_djl, ent_ls):
        """DIAGNOSTIC ONLY -- replace the PWIA spherical-Bessel pieces of
        the THM transfer amplitude M_l with a node-free surrogate (for
        testing the nodes/sensitivity of M_l).  NEVER use either surrogate
        to obtain physical fit parameters.

        ``"pwia"`` (the default, handled by the caller) is the published
        expression -- (ApJ 777, 143 (2013)) Eq. 15, the PWIA limit
        of (Mukhamedzhanov, Phys. Rev. C, 2011) Eq. 115 -- and the ONLY
        setting valid for a physics result.  The two surrogates here are
        deliberately unphysical diagnostics:

        ``"frozen"``   freezes ONLY the spherical-Bessel evaluation point
                       ``rho(E) = p(E) R / hbar`` at ``form_factor_e_ref``
                       (default: the low edge of ``e_grid``), holding
                       ``j_l`` and ``rho j_l'`` constant.  Under the
                       default ``M_boundary="onshell"``, the boundary
                       ``B = S_l(E) + i P_l(E)`` in
                       ``M_l(E) = (B - 1) j_l - rho j_l'`` STILL varies
                       with energy ``E`` (``M_l`` is constant in energy
                       only when ``B`` is also energy-independent).
        ``"envelope"`` j_l is replaced by 1/rho and rho j_l'(rho) (the
                       leading O(1) term at large rho) by -1/rho, giving
                       M = B/rho, independent of l.  It does not keep the
                       plane-wave fall-off and is not closer to a
                       distorted-wave transfer amplitude than ``frozen``.

        Both variants are diagnostic-only (for testing M_l nodes) and must
        never be used to obtain physical fit parameters.
        """
        if self.form_factor == "frozen":
            e_ref = (self.form_factor_e_ref if self.form_factor_e_ref
                     is not None else float(self.e_grid[0]))
            i = int(np.argmin(np.abs(self.e_grid - e_ref)))
            return ({l: np.full_like(rho, jl[l][i]) for l in ent_ls},
                    {l: np.full_like(rho, rho_djl[l][i]) for l in ent_ls})
        # "envelope": j_l -> 1/rho (the large-rho amplitude of
        # sin(rho - l pi/2)/rho), rho dj_l/drho -> rho d(1/rho)/drho = -1/rho
        return ({l: 1.0 / rho for l in ent_ls},
                {l: -1.0 / rho for l in ent_ls})

    def _transfer_amplitude(self, rd, ch: Channel, er: float) -> np.ndarray:
        """Entrance transfer amplitude M_l on ``e_grid`` for channel ``ch``
        of the HOES reaction data ``rd``: the precomputed ``"onshell"``
        value, else B = S(er) at level energy ``er``; plus C_l when
        ``M_coulomb`` (in every ``M_boundary`` mode)."""
        if self.M_boundary == "onshell":
            ff = rd["m_onshell"][ch.l]
        else:
            ff = _m_surface(self._shift_at_er(ch.pair, ch.l, er),
                            rd["jl"][ch.l], rd["rho_djl"][ch.l])
        if self.M_coulomb:
            ff = ff + rd["C"][ch.l]
        return ff

    def _coulomb_C(self, ri: int) -> dict:
        """``{l: C_l}`` on ``e_grid`` for HOES reaction ``ri``, built on
        first use and kept in ``_rxn_data[ri]["C"]``."""
        rd = self._rxn_data[ri]
        if "C" not in rd:
            r = self.reactions[ri]
            rd["C"] = self.tab[r.entrance].coulomb_term(
                r.binding_energy, cache=self._cache,
                cache_dir=self._cache_dir)
        return rd["C"]

    def coulomb_term(self, reaction=0) -> dict:
        """``{l: (C_l, M_l)}`` on ``e_grid`` for a HOES reaction, per
        entrance l: the Coulomb external term C_l
        (:func:`mrmpy.coulomb.coulomb_term`) and the ``"onshell"``
        transfer amplitude M_l = (S + iP - 1) j_l - rho j_l' (iP dropped
        with ``M_penetrability=False``), without C_l.

        For checking that C_l is small compared with M (the factorised
        form of the cross section and the plane-wave approximation rely on
        that); C_l is computed on first call (and cached) whatever
        ``M_coulomb`` is, so model construction is not slowed when it is
        not requested.
        """
        ri = self._resolve_reaction(reaction)
        if self.reactions[ri].observable != "hoes":
            raise ValueError("coulomb_term is defined only for "
                             "observable='hoes' reactions")
        if self.form_factor != "pwia":
            raise ValueError(_COULOMB_PWIA_ONLY)
        cl = self._coulomb_C(ri)
        m = self._rxn_data[ri]["m_onshell"]
        return {l: (cl[l], m[l]) for l in m}

    def _shift_at_er(self, pair: Pair, l: int, er: float) -> float:
        return float(self.tab[pair].shift_interp(l, er + self.offsets[pair]))

    # -- shared interior: one J^pi level matrix, identical for hoes and
    # on-shell (formal and Brune) -----------------------------------------
    def _group_weights(self, gi: int, ers, G: np.ndarray):
        """Return ``(b_shift, W)`` for a multi-level group (``nl >= 2, nc >= 1``)
        such that ``ainv = (L_aug @ W).reshape(nE, nl, nl)`` where
        ``L_aug = L_aug_base`` with ``b_shift`` added to the first ``nc``
        columns.  All per-channel formal shifts and Brune affine S-tilde terms
        are collapsed into tiny ``(nl, nl)`` matrices before the single BLAS
        ``matmul``."""
        nl, nc = G.shape
        GG = (G[:, None, :] * G[None, :, :]).transpose(2, 0, 1).reshape(
            nc, nl * nl)
        b = np.empty(nc, dtype=float)
        if self.parametrization == "brune":
            C_tot = np.zeros((nl, nl), dtype=float)
            M_tot = np.zeros((nl, nl), dtype=float)
            for (tab, off, l, neutral_c0, s_fn, ds_fn,
                 c_idxs) in self._group_chan_meta[gi]:
                const, slope = _stilde(
                    tab.shift_interp(l, ers + off), ers + off,
                    s_fn, ds_fn, neutral_swave_c0=neutral_c0)
                b_ref = float(np.mean(np.diag(const)))
                c_shifted = (const - b_ref) + off * slope
                if len(c_idxs) == 1:
                    c0 = c_idxs[0]
                    gg_sum = np.outer(G[:, c0], G[:, c0])
                    b[c0] = b_ref
                else:
                    G_sub = G[:, list(c_idxs)]
                    gg_sum = G_sub @ G_sub.T
                    for c in c_idxs:
                        b[c] = b_ref
                C_tot += c_shifted * gg_sum
                M_tot += slope * gg_sum
            M_tot.flat[::nl + 1] -= 1.0
            C_tot.flat[::nl + 1] += ers
            W = np.empty((nc + 2, nl * nl), dtype=np.complex128)
            W[:nc] = GG
            W[nc] = M_tot.ravel()
            W[nc + 1] = C_tot.ravel()
        else:
            er_ref = ers[self._ref_level[gi]]
            for (tab, off, l, _c0, _sf, _dsf,
                 c_idxs) in self._group_chan_meta[gi]:
                b_c = float(tab.shift_interp(l, er_ref + off))
                for c in c_idxs:
                    b[c] = b_c
            W = np.zeros((nc + 2, nl * nl), dtype=np.complex128)
            W[:nc] = GG
            W[nc, ::nl + 1] = 1.0
            W[nc + 1, ::nl + 1] = ers
        return b, W

    def _group_amat(self, gi: int, ers, G: np.ndarray, *,
                    _rhs_cols: tuple[int, ...] | None = None) -> np.ndarray:
        """Batch-inverted level matrix ``amat[e, l, m]`` (nE, nl, nl) for
        one J^pi group: ``(A^-1)_lm(E) = (E_l - E) delta_lm - sum_c
        gamma_lc gamma_mc (S_c(E) - B_c + i P_c(E))`` (formal) or the
        Brune S-tilde form.  Pure extraction of the shared interior -- the
        hoes and on-shell branches call this identically.  With
        ``level_matrix="solve"`` a multi-level group returns the
        un-inverted matrix (``_sigma_hoes`` then solves).
        That output is meant only for ``_sigma_hoes``: reactions must not
        be added to a solve-mode model after construction.

        When internal ``_rhs_cols`` is given (used by
        :meth:`_eval_context_channel` for large groups with ``n_rhs < nl``),
        solves ``A^-1(E) Y(E) = G[:, _rhs_cols]`` directly instead of forming
        the full ``(nE, nl, nl)`` inverse and returns ``Y`` of shape
        ``(nE, nl, len(_rhs_cols))``."""
        g = self.groups[gi]
        nl, nc = G.shape
        e = self.e_grid
        nE = e.size

        if nl == 1:
            # A standalone level with every width exactly 0.0 (legal --
            # e.g. import-azure2's scaffold, and normalize.py's reference
            # levels) has no coupling term at all, so ainv[e, 0, 0] is
            # exactly (er - e) with nothing added, and is exactly 0.0 at
            # e == er. 1.0 / ainv would be inf there, and that inf then
            # multiplies the same zero coupling on both sides downstream
            # (_sigma_hoes, _resonant_T's einsum), producing NaN. Since the
            # coupling is zero there anyway, the correct amat entry
            # for that node is 0.0, not inf -- mask it instead of dividing.
            if nc == 0:
                re = ers[0] - e
                im = np.zeros(nE, dtype=float)
            else:
                b = np.empty(nc, dtype=float)
                for (tab, off, l, _c0, _sf, _dsf,
                     c_idxs) in self._group_chan_meta[gi]:
                    b_c = float(tab.shift_interp(l, ers[0] + off))
                    for c in c_idxs:
                        b[c] = b_c
                g2 = G[0] * G[0]
                re = (ers[0] - e) - ((g.S_stack - b[None, :]) @ g2)
                im = -(g.P_stack @ g2)
            amat = np.zeros((nE, 1, 1), dtype=np.complex128)
            nz = (re != 0.0) | (im != 0.0)
            if np.all(nz):
                amat[:, 0, 0] = 1.0 / (re + 1j * im)
            else:
                amat[nz, 0, 0] = 1.0 / (re[nz] + 1j * im[nz])
            return amat

        if _rhs_cols is not None and len(_rhs_cols) == 0:
            return np.empty((nE, nl, 0), dtype=np.complex128)

        if nc == 0:
            ainv = np.zeros((nE, nl, nl), dtype=np.complex128)
            ainv.reshape(nE, nl * nl)[:, ::nl + 1] = ers[None, :] - e[:, None]
            if _rhs_cols is not None:
                rhs = np.broadcast_to(G[:, list(_rhs_cols)],
                                      (nE, nl, len(_rhs_cols)))
                return np.linalg.solve(ainv, rhs)
        else:
            b, W = self._group_weights(gi, ers, G)
            # Fast single-RHS vectorized partial-pivoting LU on large grids
            # (eliminates per-slice LAPACK call overhead on e.g. nE=19000, nl=6).
            if (_rhs_cols is not None and len(_rhs_cols) == 1
                    and g.L_aug_T_base is not None):
                L_aug_T = g.L_aug_T_base.copy()
                L_aug_T[:nc, :] += b[:, None]
                ainv_T = (np.ascontiguousarray(W.T) @ L_aug_T).reshape(
                    nl, nl, nE)
                Y = _vec_lu_solve_1(ainv_T, G[:, _rhs_cols[0]])
                if Y is not None:
                    return Y
            L_aug = g.L_aug_base.copy()
            L_aug[:, :nc] += b[None, :]
            ainv = (L_aug @ W).reshape(nE, nl, nl)
            if _rhs_cols is not None:
                rhs = np.broadcast_to(G[:, list(_rhs_cols)],
                                      (nE, nl, len(_rhs_cols)))
                return np.linalg.solve(ainv, rhs)

        if self.level_matrix == "solve":
            return ainv
        if nl == 2:
            return _inv2x2_sym(ainv)
        if nl == 3:
            return _inv3x3_sym(ainv)
        return np.linalg.inv(ainv)

    def eval_context(self, theta):
        """Per-theta interior, shared by every observable branch/reaction
        (module docstring): one ``(amat, G, ers)`` triple per J^pi group,
        built ONCE via :meth:`_group_amat`.  Entrance-independent --
        formal-mode boundaries and Brune S-tilde are group properties, not
        reaction properties, so nothing reaction-specific is computed
        here.  ``_sigma_hoes``/``_resonant_T`` (and, through the latter,
        ``_sigma_integrated``/``_dsigma_Tfull``/``_dsigma_BL``/
        ``dsigma_at_angle``) accept this as an optional ``ctx`` argument
        and reuse it instead of rebuilding ``amat``; when omitted they
        build one internally, so every existing call site (``unsmeared``,
        ``__call__``, direct ``_sigma_hoes``/``_resonant_T`` calls) keeps
        working unchanged.  A caller evaluating several reactions at one
        theta (e.g. ``FitSpec``'s per-dataset orchestrator)
        should build one context
        and pass it to each reaction's branch instead.

        ``ctx`` must be rebuilt whenever ``theta`` changes; passing a
        ``ctx`` built from a different theta is NOT detected and silently
        returns the physics of the theta it was built from.  There is no
        runtime check for this (an emcee step cannot afford a per-call
        equality check against the theta that produced ``ctx``); the
        orchestrator owns the assemble-and-consume pattern (build once per
        theta, consume within that same theta) and is responsible for not
        stashing a stale context across steps.

        Returns
        -------
        list[tuple[np.ndarray, np.ndarray, np.ndarray]]
            One ``(amat, G, ers)`` triple per group, in ``self.groups``
            order.  With ``level_matrix="solve"`` the ``amat`` slot of a
            multi-level group holds the un-inverted level matrix.
        """
        ers_all, gam_all = self._scatter(theta)
        ctx = []
        for gi, (ers, G) in enumerate(zip(ers_all, gam_all)):
            amat = self._group_amat(gi, ers, G)
            ctx.append((amat, G, ers))
        return ctx

    def _eval_context_channel(self, theta):
        """Internal MCMC fast-path context used by :class:`~mrmpy.spec.FitSpec`:
        identical physics to :meth:`eval_context`, calling :meth:`_group_amat`
        once per group, but solving ``A^-1 Y = G[:, rhs_cols]`` directly for
        large groups (``nl >= 4`` with ``n_rhs < nl``) instead of forming the
        full ``(nE, nl, nl)`` inverse."""
        ers_all, gam_all = self._scatter(theta)
        ctx = []
        for gi, (ers, G) in enumerate(zip(ers_all, gam_all)):
            rhs_cols = self._channel_rhs_cols[gi]
            if rhs_cols is None:
                amat = self._group_amat(gi, ers, G)
                ctx.append((amat, G, ers))
            else:
                Y = self._group_amat(gi, ers, G, _rhs_cols=rhs_cols)
                ctx.append((_SolvedCols(rhs_cols, Y), G, ers))
        return ctx

    # -- HOES branch (amat shared via ``ctx``) ------------------------------
    def _sigma_hoes(self, theta, ri: int, ctx=None, *,
                    exit_momentum: bool = False) -> np.ndarray:
        """Unsmeared, unnormalised THM HOES cross section (module
        docstring); see also ``docs/SPIN_FORMALISM.md``.

        By default (``exit_momentum=False``), omits both ``k_f`` and
        ``1/mu_f`` (``k_f^0, mu_f^0``, matching ApJ 708 Eq. 6,
        Mukhamedzhanov 2011 Eq. 115, Tribble 2014 Eq. 2.79, MSB 2017 Eq. 34)
        while still masking closed exit channels (``E_exit <= 0``) to 0.0.
        Pass ``exit_momentum=True`` to multiply by ``k_f / mu_f`` (opt-in
        matching ApJ 777, 143 (2013), Eq. 14 / Tumino et al. 2021
        Eq. 50).  ``ctx``, if given, is a shared :meth:`eval_context` result
        reused instead of rebuilding the interior ``amat``."""
        rd = self._rxn_data[ri]
        if ctx is None:
            ctx = self.eval_context(theta)
        nE = self.e_grid.size
        mb = self.M_boundary
        open_exit = rd["open_exit"]
        sigma = np.zeros(nE)
        gplans = self._hoes_plan[ri]
        m_abs2 = rd.get("m_onshell_abs2") if mb == "onshell" else None

        for gi, (g, (amat, G, ers), (ent_idx, exit_idx, exit_w)) in enumerate(
                zip(self.groups, ctx, gplans)):
            if not ent_idx or not exit_idx:
                continue
            chans = g.channels
            nl, _ = G.shape

            if mb == "per-level":
                # Per-level boundary: the boundary depends on both level index mu
                # and energy E, so transfer amplitudes cannot be factored out.
                n_ent = len(ent_idx)
                V = np.empty((nl, n_ent, nE), dtype=np.complex128)
                for k_in, c_in in enumerate(ent_idx):
                    ch = chans[c_in]
                    for mu in range(nl):
                        V[mu, k_in] = G[mu, c_in] * self._transfer_amplitude(
                            rd, ch, ers[mu])
                G_exit = G[:, list(exit_idx)]  # (nl, n_exit)
                if self.level_matrix == "solve" and nl > 1:
                    # One batched solve for all entrance vectors, reused across
                    # every exit channel.
                    Y = np.linalg.solve(amat, V.transpose(2, 0, 1))
                    # Y: (nE, nl, n_ent) -> T: (nE, n_exit, n_ent)
                    T = np.einsum("lo,eli->eoi", G_exit, Y, optimize=True)
                elif nl == 1:
                    T = (G_exit[0, None, :, None]
                         * amat[:, 0, 0][:, None, None]
                         * V[0].T[:, None, :])
                else:
                    T = np.einsum("lo,elm,mie->eoi", G_exit, amat, V,
                                  optimize=True)
                T_abs2 = T.real * T.real + T.imag * T.imag
                for k_out, ew in enumerate(exit_w):
                    sigma += ew * np.sum(T_abs2[:, k_out, :], axis=1)
                continue

            # Level-independent transfer amplitude M_l(E): factor |M_l(E)|^2
            # out of the matrix product!  (Each (pair, l, s) channel in
            # g.channels is unique, so entrance channels are mutually
            # incoherent.)
            er_ref = ers[self._ref_level[gi]]
            ff_abs2 = []
            for c_in in ent_idx:
                ch = chans[c_in]
                if m_abs2 is not None:
                    ff_abs2.append(m_abs2[ch.l])
                else:
                    ff = self._transfer_amplitude(rd, ch, er_ref)
                    ff_abs2.append(ff.real * ff.real + ff.imag * ff.imag)

            if isinstance(amat, _SolvedCols):
                col_pos = amat.col_pos
                Y = amat.Y  # (nE, nl, nrhs)
                for k_out, (c_out, ew) in enumerate(zip(exit_idx, exit_w)):
                    term = np.zeros(nE)
                    g_out = G[:, c_out]
                    for k_in, c_in in enumerate(ent_idx):
                        pos = col_pos.get(c_in)
                        if pos is not None:
                            t = Y[:, :, pos] @ g_out
                        else:
                            t = Y[:, :, col_pos[c_out]] @ G[:, c_in]
                        term += (t.real * t.real + t.imag * t.imag) * ff_abs2[k_in]
                    sigma += ew * term
            elif nl == 1:
                a0 = amat[:, 0, 0]
                a0_abs2 = a0.real * a0.real + a0.imag * a0.imag
                for c_out, ew in zip(exit_idx, exit_w):
                    g_out2 = G[0, c_out] * G[0, c_out]
                    term = np.zeros(nE)
                    for k_in, c_in in enumerate(ent_idx):
                        term += (G[0, c_in] * G[0, c_in]) * ff_abs2[k_in]
                    sigma += (g_out2 * ew) * a0_abs2 * term
            else:
                G_ent = G[:, list(ent_idx)]    # (nl, n_ent)
                G_exit = G[:, list(exit_idx)]  # (nl, n_exit)
                n_exit, n_ent = len(exit_idx), len(ent_idx)
                if self.level_matrix == "solve":
                    rhs = np.broadcast_to(G_ent, (nE, nl, n_ent))
                    Y = np.linalg.solve(amat, rhs)  # (nE, nl, n_ent)
                    # T_mat[e, k_out, k_in] = G_exit[:, k_out]^T @ Y[e, :, k_in]
                    T_mat = np.matmul(G_exit.T, Y)
                else:
                    # Direct BLAS matmul: T[e, k_out, k_in] = sum_{l,m} amat[e,l,m]
                    # G_exit[l, k_out] G_ent[m, k_in] without einsum_path overhead.
                    GG_pairs = (
                        G_exit[:, None, :, None] * G_ent[None, :, None, :]
                    ).reshape(nl * nl, n_exit * n_ent)
                    T_mat = (amat.reshape(nE, nl * nl) @ GG_pairs).reshape(
                        nE, n_exit, n_ent)
                T_abs2 = T_mat.real * T_mat.real + T_mat.imag * T_mat.imag
                for k_out, ew in enumerate(exit_w):
                    term = np.zeros(nE)
                    for k_in in range(n_ent):
                        term += T_abs2[:, k_out, k_in] * ff_abs2[k_in]
                    sigma += ew * term

        sigma = np.where(open_exit, sigma, 0.0)
        if exit_momentum:
            sigma = sigma * (rd["kf"] / rd["mu_f"])
        return sigma

    # -- on-shell branch ----------------------------------------------------
    def _resonant_T(self, theta, ctx=None):
        """Per J^pi group, the resonant collision-matrix elements (AZURE2
        ``RMatrixFunc.cpp:228-233``)::

            Ures[c',c](E) = 2i sqrt(P_c'(E)) sqrt(P_c(E))
                              sum_{lm} gamma_lc' amat_lm(E) gamma_mc

        vectorized as ``X = einsum("lc,elm,md->ecd", G, amat, G)``.
        ``sqrt(P)`` is 0 where the channel energy <= 0 (Lane & Thomas
        1958, Eq. II.4.4a).  Reaction-independent (only depends on the level
        parameters); returns a list of ``(group, channels, Ures)`` with
        ``Ures`` shape (nE, nc, nc).  ``ctx``, if given, is a shared
        :meth:`eval_context` result reused instead of rebuilding the
        interior ``amat`` (see module docstring)."""
        if ctx is None:
            ctx = self.eval_context(theta)
        nE = self.e_grid.size
        out = []
        for g, (amat, G, _ers), sqrtP in zip(self.groups, ctx,
                                             self._group_sqrtP):
            chans = g.channels
            nl, nc = G.shape
            if isinstance(amat, _SolvedCols):
                # Y = A @ G (nE, nl, nc) -> X = G^T @ Y (nE, nc, nc)
                X = np.matmul(G.T, amat.Y)
            elif nl == 1:
                X = amat[:, 0, 0][:, None, None] * np.outer(G[0], G[0])[None]
            else:
                AG = (amat.reshape(nE * nl, nl) @ G).reshape(nE, nl, nc)
                X = np.matmul(G.T, AG)
            Ures = 2j * sqrtP[:, :, None] * sqrtP[:, None, :] * X
            out.append((g, chans, Ures))
        return out

    def _sigma_integrated(self, theta, ri: int, ctx=None) -> np.ndarray:
        """Angle-integrated on-shell reaction cross section sigma(E), in
        barn::

            sigma(E) = 0.01 (1+delta_12) (pi/k_in^2) 1/((2I1+1)(2I2+1))
                         sum_J (2J+1) sum_{(l,s)_in,(l',s')_out} |Ures|^2

        Entrance (l,s) combinations are INCOHERENT separate Ures elements
        (the hoes branch is also incoherent over entrance (l,s); it differs
        in using the transfer amplitude M_l in place of sqrt(2P) and in
        leaving the spin factor 1/((2I1+1)(2I2+1)) to the dataset's
        ``norm``; here that factor is explicit).  Masked to 0 below the
        entrance threshold without NaN.  ``ctx``, if given, is a shared
        :meth:`eval_context` result forwarded to :meth:`_resonant_T`.
        """
        rd = self._rxn_data[ri]
        nE = self.e_grid.size
        total = np.zeros(nE)
        for (_, _, Ures), (ent_idx, exit_idx, w) in zip(
                self._resonant_T(theta, ctx), self._onshell_plan[ri]):
            if not ent_idx or not exit_idx:
                continue
            block = Ures[:, exit_idx, :][:, :, ent_idx]
            total += w * np.sum(
                block.real * block.real + block.imag * block.imag, axis=(1, 2))
        return rd["sigma_pref"] * total

    def sfactor_log_factor(self, ri: int, e) -> np.ndarray:
        """``ln(E_cm) + 2*pi*eta`` -- the S-factor conversion in LOG space.

        Finite wherever ``eta`` is finite, unlike the linear-space
        ``exp(2*pi*eta)``, which overflows double precision at ``2*pi*eta >
        709`` (only ~31 keV above threshold for a Z1*Z2 = 48 entrance pair)
        exactly where ``sigma`` has underflowed to 0, producing NaN.
        ``-inf`` below the entrance threshold (so ``exp`` of it is 0).
        """
        rxn = self.reactions[ri]
        ent = rxn.entrance
        e = np.atleast_1d(np.asarray(e, dtype=float))
        e_ent = e + self.offsets[ent]
        open_ent, e_ent_safe, eta = _open_eta(ent, e_ent)
        return np.where(open_ent, np.log(e_ent_safe) + 2 * np.pi * eta,
                        -np.inf)

    def sfactor_grid(self, ri: int, sigma) -> np.ndarray:
        """S(E) on ``e_grid`` from the UNSMEARED cross section ``sigma``
        (on ``e_grid``), via the log-space conversion
        ``exp(log sigma + sfactor_log_factor)`` (never forms
        ``exp(2*pi*eta)`` directly) -- exact wherever sigma > 0, and 0.0
        (never NaN/inf) where sigma has underflowed near threshold.
        For ``sigma_res > 0``, ``FitSpec`` smears ``sigma(E)`` first (via
        log-shift-stabilised convolution) and multiplies by
        ``E exp(2 pi eta(E))`` at the evaluation energy (AZURE2 Manual Eq. 5)."""
        rd = self._rxn_data[ri]
        log_grid = rd.get("sfactor_log_grid")
        if log_grid is None:
            log_grid = self.sfactor_log_factor(ri, self.e_grid)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return np.exp(np.log(sigma) + log_grid)

    # -- differential (dsigma: reaction, entrance != exit; elastic,
    # entrance == exit) ------------------------------------------------
    def _uphase_on_grid(self, pair: Pair, l: int) -> np.ndarray:
        """``uphase_c(E) = exp(i(omega_l(E) - phi_l(E)))`` on ``e_grid``
        (AZURE2 ``coulombPhase*hardSpherePhase``, ``AMatrixFunc.cpp:262``):
        ``omega_l`` the relative Coulomb phase (cheap, vectorised) and
        ``phi_l`` the tabulated hard-sphere phase (``ensure_phases``, 0 at
        or below threshold).  0 below the channel threshold (Ures is
        already 0 there via the pair's surface ``sqrt(P)`` mask; this is an
        extra belt-and-braces guard against a spurious finite value)."""
        tab = self.tab[pair]
        e_loc = self.tab[pair].e_grid
        open_c, _, eta = _open_eta(pair, e_loc)
        omega = coulomb.coulomb_phase_rel(l, eta)
        return np.where(open_c, np.exp(1j * (omega - tab.PHI[l])), 0.0)

    def _coulomb_phase2_on_grid(self, pair: Pair, l: int) -> np.ndarray:
        """``exp(2 i omega_l(E))`` on ``e_grid`` (AZURE2's ``tphase =
        coulombPhase * coulombPhase``, ``AMatrixFunc.cpp:290``) -- the
        elastic diagonal-pathway Coulomb-phase-squared term (no hard-sphere
        phase, unlike ``_uphase_on_grid``).  0 below threshold (same guard
        as ``_uphase_on_grid``)."""
        e_loc = self.tab[pair].e_grid
        open_c, _, eta = _open_eta(pair, e_loc)
        omega = coulomb.coulomb_phase_rel(l, eta)
        return np.where(open_c, np.exp(2j * omega), 0.0)

    def _coulomb_amplitude_on_grid(self, pair: Pair, angle: float) -> np.ndarray:
        """Coulomb (Rutherford) scattering amplitude f_C(E) at a fixed c.m.
        ``angle`` (degrees) (AZURE2 ``EPoint::CalcCoulombAmplitude``,
        ``EPoint.cpp:1339-1362``, ported verbatim -- do not re-derive from a
        textbook convention)::

            cal = eta(E) / (2 sqrt(pi) sin^2(theta/2))
            cex = 2 eta(E) ln(sin(theta/2))
            f_C = cal * exp(-i cex)

        positive sign, no ``exp(2 i sigma_0)`` (consistent with the nuclear
        phases, which also omit sigma_0 -- ``_uphase_on_grid``).  For
        ``pair.identical`` (Mott, spin-0 only -- gated in ``Pair``), adds
        the ``+f_C(pi - theta)`` term (sign ``(-1)**(2*j) = +1`` for
        spin 0; ``sin((pi-theta)/2) = cos(theta/2)``).  0 below the
        entrance threshold; ``angle`` is strictly inside (0, 180) degrees
        (:meth:`dsigma_at_angle` callers -- via :meth:`_dsigma_angle_data`
        -- are responsible for this, since ``angle`` is caller/dataset
        -supplied, not a ``Reaction`` field any more), so
        ``sin(theta/2)``/``cos(theta/2)`` never vanish -- no separate
        eta==0 (neutral pair) guard is needed, the formula is simply 0
        there.  Angle-parameterized (not baked to any fixed angle) so
        every query angle a dataset declares shares this one
        implementation, called from :meth:`_dsigma_angle_data`.
        """
        e_loc = self.tab[pair].e_grid
        open_c, _, eta = _open_eta(pair, e_loc)
        theta = np.deg2rad(angle)

        def _term(half_angle: float) -> np.ndarray:
            s = np.sin(half_angle)
            cal = eta / (2.0 * np.sqrt(np.pi)) / s ** 2
            cex = 2.0 * eta * np.log(s)
            return cal * np.exp(-1j * cex)

        f_c = _term(theta / 2.0)
        if pair.identical:
            f_c = f_c + _term(np.pi / 2.0 - theta / 2.0)  # f_C(pi - theta)
        return np.where(open_c, f_c, 0.0)

    def _dsigma_precompute(self, ent: Pair, ex: Pair,
                           cache: bool, cache_dir) -> dict:
        """Theta-independent precompute for one ``dsigma`` reaction (AZURE2
        ``CNuc::CalcAngularDists``/``GenMatrixFunc.cpp:169-309`` differential
        branch): the RR term, common to the reaction (entrance != exit) and
        elastic (entrance == exit) branches, plus (elastic only) the
        Coulomb-amplitude/diagonal-pathway ingredients for CT/IT.

        A *pathway* ``m = (J^pi group, entrance channel, exit channel)`` is
        enumerated over **all** J^pi groups (AZURE2 groups these pathways
        into ``KGroup``s by (entrance, exit) channel spin ``(s, s')``
        across groups -- inter-J^pi interference lives only here, unlike
        ``_sigma_integrated``'s incoherent-across-J^pi sum).  For elastic
        reactions ``ent == ex``, so the entrance and exit channel lists are
        the *same* list and pathways include both ``a == b`` (diagonal,
        literally the same channel) and ``a != b`` (off-diagonal, e.g.
        different l or channel spin of the same pair) ordered pairs, as in
        AZURE2's ``AMatrixFunc::CalculateTMatrix`` MGroup loop.  Precomputes,
        once, indexed by pathway:

        - ``path_group``/``path_a``/``path_b``: the pathway's group index
          and its entrance/exit channel indices within that group (for
          gathering ``Ures`` elements in ``_dsigma_Tfull``).
        - ``ZZ[L, m1, m2]``: the AZURE2 Z-bar interference coefficient
          ``(-1)^(s'-s) Zbar(l1,J1,l2,J2,s,L) Zbar(l1',J1,l2',J2,s',L)``,
          zero unless pathways m1, m2 share the same entrance channel spin
          s and the same exit channel spin s' (the ``(-1)^(s'-s)/4``
          normalisation's ``/4`` is folded into ``_dsigma_from_BL``'s
          ``1/(4 k^2)`` prefactor instead of here, so there is no double
          factor of 1/4).
        - ``uphase[m, e]``: the pathway's ``uphase_a(E) * uphase_b(E)``
          product (``_uphase_on_grid``), so ``T_full(m) = -uphase[m] *
          Ures[gi][:, b, a]`` (plus the elastic diagonal correction below).

        Elastic-only (``ent == ex``) additions:

        - ``diag_mask``: boolean, true for pathways with ``path_a ==
          path_b`` (the entrance and exit channel are literally the same
          channel).
        - ``elastic_diag_extra[m, e]``: for diagonal pathways, the extra
          term ``exp(2 i omega_l(E)) - uphase[m, e]`` (``uphase[m]`` for a
          diagonal pathway, ``a == b``, already equals ``uphase_a *
          uphase_b == uphase_l**2`` -- not squared again here) that
          ``_dsigma_Tfull`` adds to ``-uphase*Ures`` there, so that
          ``T_full`` becomes AZURE2's ``tphase - uphase*(1 + Ures)``
          (``AMatrixFunc.cpp:294-296``) rather than plain ``-uphase*Ures``.
        - ``diag_weight[m]``/``diag_l[m]``: ``(2J+1)`` and the entrance/exit
          orbital l for each diagonal pathway (AZURE2's ``statspin = (2J+1)
          i1i2`` -- the ``i1i2`` factor is applied once, globally, in
          ``dsigma_at_angle``, not here), used by the IT term.  ``diag_l``
          is angle-independent (there is no reaction-level angle any more,
          see ``Reaction``'s docstring) and lets ``_dsigma_angle_data``
          compute ``diag_Pl`` (``P_l(cos theta)``) at whatever angle a
          caller (a dataset) queries, without rebuilding the pathway table.
        - ``rt_factor``/``it_factor``: 4.0/2.0 for identical spin-0 pairs
          (Mott), else 1.0/1.0 (AZURE2 ``GenMatrixFunc.cpp:280-285``).
        """
        self.tab[ent].ensure_phases(cache=cache, cache_dir=cache_dir)
        self.tab[ex].ensure_phases(cache=cache, cache_dir=cache_dir)

        path_group, path_a, path_b = [], [], []
        path_l, path_s, path_lp, path_sp, path_J = [], [], [], [], []
        for gi, g in enumerate(self.groups):
            ent_idx = [c for c, ch in enumerate(g.channels) if ch.pair == ent]
            exit_idx = [c for c, ch in enumerate(g.channels) if ch.pair == ex]
            for a in ent_idx:
                cha = g.channels[a]
                for b in exit_idx:
                    chb = g.channels[b]
                    path_group.append(gi)
                    path_a.append(a)
                    path_b.append(b)
                    path_l.append(cha.l)
                    path_s.append(cha.s)
                    path_lp.append(chb.l)
                    path_sp.append(chb.s)
                    path_J.append(g.jr)

        npath = len(path_group)
        nE = self.e_grid.size
        path_group = np.array(path_group, dtype=int)
        path_a = np.array(path_a, dtype=int)
        path_b = np.array(path_b, dtype=int)
        used_groups = sorted(set(path_group.tolist()))

        l_max = max(path_l + path_lp) if npath else 0
        nL = 2 * l_max + 1

        # Z-bar interference table: nonzero only for pathway pairs sharing
        # the same entrance channel spin s AND the same exit channel spin
        # s' (AZURE2's KGroup(s, s') bucketing -- CNuc.cpp:1250-1259).
        ZZ = np.zeros((nL, npath, npath))
        for m1 in range(npath):
            for m2 in range(npath):
                if path_s[m1] != path_s[m2] or path_sp[m1] != path_sp[m2]:
                    continue
                # sp - s must be an integer for (-1)^(sp-s) to be a real
                # sign -- true for any physical channel-spin pair within
                # one compound nucleus (they share half-integrality), so a
                # violation means inconsistent channel spins were declared
                # rather than a value 'round()' should silently absorb.
                ds = path_sp[m1] - path_s[m1]
                if abs(ds - round(ds)) > _HALF_INT_TOL:
                    raise ValueError(
                        f"_dsigma_precompute: exit channel spin {path_sp[m1]!r} "
                        f"minus entrance channel spin {path_s[m1]!r} is not "
                        "an integer -- inconsistent channel-spin "
                        "half-integrality")
                sign = -1.0 if int(round(ds)) % 2 else 1.0
                for L in range(nL):
                    z1 = zbar(path_l[m1], path_J[m1], path_l[m2],
                             path_J[m2], path_s[m1], L)
                    if z1 == 0.0:
                        continue
                    z2 = zbar(path_lp[m1], path_J[m1], path_lp[m2],
                             path_J[m2], path_sp[m1], L)
                    if z2 == 0.0:
                        continue
                    ZZ[L, m1, m2] = sign * z1 * z2

        uphase_ent = {l: self._uphase_on_grid(ent, l) for l in set(path_l)}
        uphase_exit = {l: self._uphase_on_grid(ex, l) for l in set(path_lp)}
        if npath:
            uphase = np.array([uphase_ent[path_l[m]] * uphase_exit[path_lp[m]]
                              for m in range(npath)])
        else:
            uphase = np.empty((0, nE), dtype=complex)

        out = {"path_group": path_group, "path_a": path_a,
              "path_b": path_b, "used_groups": used_groups,
              "ZZ": ZZ, "uphase": uphase}

        if ent == ex:
            diag_mask = path_a == path_b
            diag_idx = np.where(diag_mask)[0]
            if diag_idx.size:
                diag_ls = sorted({path_l[m] for m in diag_idx})
                phase2 = {l: self._coulomb_phase2_on_grid(ent, l)
                         for l in diag_ls}
                tphase = np.array([phase2[path_l[m]] for m in diag_idx])
                # ``uphase[m]`` (for a==b) is already uphase_a*uphase_b ==
                # uphase_l**2 (the per-pathway product built above) -- do
                # NOT square it again here.
                elastic_diag_extra = tphase - uphase[diag_idx]
                diag_weight = np.array([2 * path_J[m] + 1 for m in diag_idx])
                diag_l = np.array([path_l[m] for m in diag_idx])
            else:
                elastic_diag_extra = np.empty((0, nE), dtype=complex)
                diag_weight = np.empty(0)
                diag_l = np.empty(0, dtype=int)
            rt_factor, it_factor = (4.0, 2.0) if ent.identical else (1.0, 1.0)
            # AZURE2 truncation convention -- hard-sphere phase shifts
            # phi_l are included only on partial waves with declared Level(s).
            # Warn when any omitted low-l partial wave has max(k*a) >= 1.0
            # (zero-width dummy levels are needed on omitted waves there).
            e_loc = self.tab[ent].e_grid
            open_c = e_loc > 0
            if open_c.any():
                ka_max = float(np.max(
                    np.real(ent.k(e_loc[open_c])) * ent.radius))
                if ka_max >= _ELASTIC_KA_WARN:
                    populated_ls = {int(l) for l in diag_l}
                    step = 2 if ent.identical else 1
                    expected_ls = range(0, int(math.floor(ka_max)) + 1, step)
                    missing_ls = [l for l in expected_ls
                                  if l not in populated_ls]
                    if missing_ls:
                        warnings.warn(
                            f"elastic dsigma ({_pair_label(ent)}): partial "
                            f"wave(s) l={missing_ls} have no declared Level "
                            f"(max(k*a) = {ka_max:.2f} >= "
                            f"{_ELASTIC_KA_WARN:.1f}); following "
                            "AZURE2's truncation convention, hard-sphere "
                            "phase shifts phi_l are only included on partial "
                            "waves with declared levels -- add zero-width "
                            "dummy Level(s) for omitted low-l waves when "
                            f"k*a >= {_ELASTIC_KA_WARN:g}",
                            UserWarning, stacklevel=4)
            out.update({
                "diag_mask": diag_mask,
                "elastic_diag_extra": elastic_diag_extra,
                "diag_weight": diag_weight, "diag_l": diag_l,
                "rt_factor": rt_factor, "it_factor": it_factor})
        return out

    def _dsigma_Tfull(self, theta, ri: int, ctx=None) -> np.ndarray:
        """The (npath, nE) complex T_full pathway matrix (AZURE2
        ``AMatrixFunc::CalculateTMatrix``, ``AMatrixFunc.cpp:262-296``)::

            T_full(m) = -uphase(m) Ures[gi(m)][:, b(m), a(m)]

        for entrance != exit (reaction) pathways, plus, for elastic
        (entrance == exit) diagonal pathways (``a == b``, the entrance and
        exit channel are literally the same channel), the extra term
        ``elastic_diag_extra = exp(2 i omega_l) - uphase**2`` (precomputed
        in ``_dsigma_precompute``) so that ``T_full`` becomes AZURE2's
        ``tphase - uphase*(1 + Ures)`` there.  ``Ures`` (via
        ``_resonant_T``, shared with ``sigma``/``sfactor``) is the only
        theta-dependent ingredient.  ``ctx``, if given, is a shared
        :meth:`eval_context` result forwarded to :meth:`_resonant_T`.
        """
        rxn = self.reactions[ri]
        rd = self._rxn_data[ri]
        nE = self.e_grid.size
        npath = rd["path_group"].size
        if npath == 0:
            return np.empty((0, nE), dtype=complex)

        ures_by_group = self._resonant_T(theta, ctx)
        Tfull = np.empty((npath, nE), dtype=complex)
        for gi in rd["used_groups"]:
            mask = rd["path_group"] == gi
            _, _, Ures = ures_by_group[gi]
            a = rd["path_a"][mask]
            b = rd["path_b"][mask]
            Tfull[mask, :] = Ures[:, b, a].T
        Tfull = -rd["uphase"] * Tfull

        if rxn.entrance == rxn.exit:
            diag = rd["diag_mask"]
            if diag.any():
                Tfull[diag, :] += rd["elastic_diag_extra"]
        return Tfull

    @staticmethod
    def _dsigma_BL_from_Tfull(ZZ: np.ndarray, Tfull: np.ndarray) -> np.ndarray:
        """``B_L(E) = Re[ sum_{m1,m2} ZZ[L,m1,m2] T1(E) conj(T2(E)) ]``,
        vectorised over energy via einsum (no python loop over E) -- shared
        by ``_dsigma_BL`` and ``dsigma_at_angle`` (which builds ``Tfull``
        once via ``_dsigma_Tfull`` and reuses it here and, for elastic, in
        the IT term, rather than rebuilding ``Ures`` twice)."""
        nE = Tfull.shape[1] if Tfull.ndim == 2 else 0
        if Tfull.shape[0] == 0:
            return np.zeros((ZZ.shape[0], nE))
        S = np.einsum("Lmn,me,ne->Le", ZZ, Tfull, Tfull.conj(), optimize=True)
        return S.real

    def _dsigma_BL(self, theta, ri: int, ctx=None) -> np.ndarray:
        """Angle-INDEPENDENT Legendre coefficients ``B_L(E)`` (shape
        ``(nL, nE)``) of the differential cross section (AZURE2
        ``GenMatrixFunc.cpp:169-309``, RR term): ``_dsigma_BL_from_Tfull``
        applied to ``_dsigma_Tfull``'s ``T_full`` (for elastic reactions,
        already including the diagonal correction).

        Summed over ALL pathways m = (J^pi group, entrance channel, exit
        channel) -- inter-J^pi interference enters only here, unlike
        ``_sigma_integrated``'s incoherent-across-J^pi sum.  No angle
        enters here at all -- only in the final ``P_L(cos theta)``
        contraction (``dsigma_at_angle``) -- so a quadrature over many
        angles at fixed theta needs exactly one call to this method
        (an angle-integration identity check can reuse one model's ``B_L``
        across all Gauss-Legendre nodes instead of rebuilding a model per
        angle).  ``ctx``, if given, is a
        shared :meth:`eval_context` result forwarded to
        :meth:`_dsigma_Tfull`.
        """
        Tfull = self._dsigma_Tfull(theta, ri, ctx)
        rd = self._rxn_data[ri]
        return self._dsigma_BL_from_Tfull(rd["ZZ"], Tfull)

    @staticmethod
    def _dsigma_from_BL(i1i2: float, k_in2: np.ndarray, PL: np.ndarray,
                        B: np.ndarray) -> np.ndarray:
        """The dsigma/dOmega RT-term prefactor contraction, shared by
        ``dsigma_at_angle`` and any angle-integration identity check (so
        that such a quadrature exercises this exact production arithmetic
        at every quadrature angle, rather than a hand-copied twin)::

            dsigma/dOmega|_RT = _FM2_TO_BARN/((2I1+1)(2I2+1)) (1/(4 k_in^2))
                                  sum_L P_L(cos theta) B_L(E)

        For elastic reactions this is the RT term only (before the
        ``rt_factor`` Mott multiplier and the CT/IT terms, added in
        ``dsigma_at_angle``); for non-elastic reaction (entrance != exit)
        ``dsigma`` it is the base expansion before the identical-entrance
        reaction factor (``2.0 if entrance.identical else 1.0``, applied in
        ``dsigma_at_angle``).  Unmasked -- the entrance-threshold mask is
        theta-independent (precomputed once in ``_rxn_data["open_ent"]``)
        and applied by the caller, not here.
        """
        return (_FM2_TO_BARN * i1i2 / (4.0 * k_in2)
               * np.tensordot(PL, B, axes=(0, 0)))

    def _dsigma_angle_data(self, ri: int, angle: float) -> dict:
        """Angle-dependent scalars for one ``dsigma`` reaction at an
        arbitrary c.m. ``angle`` (degrees): ``PL[L] = P_L(cos angle)`` up
        to the reaction's precomputed ``nL`` (``_rxn_data[ri]["ZZ"]``'s
        first axis), and, for elastic (entrance == exit) reactions, the
        Coulomb amplitude ``f_C(angle)`` (:meth:`_coulomb_amplitude_on_grid`)
        and ``diag_Pl[m] = P_l(cos angle)`` for each diagonal pathway
        (``_rxn_data[ri]["diag_l"]``, angle-independent).  Cached per
        ``(reaction_index, angle)`` (:meth:`dsigma_at_angle`) so repeated
        calls at the same angle don't recompute; the underlying pathway/
        Z-bar/uphase arrays are the reaction's theta- AND angle-independent
        precompute (``_rxn_data``), built once in ``__init__`` regardless
        of how many angles are later queried (angle itself is never baked
        into ``_rxn_data`` -- it is caller/dataset-supplied, not a
        ``Reaction`` field).

        The cache assumes a small, FIXED set of angles per reaction (one
        per dataset that references it, as in the evaluation flow's
        per-dataset ``P_L(cos theta)`` contraction) -- not a quadrature
        sweep: an angle-integration loop over many nodes should instead
        call :meth:`_dsigma_BL` ONCE and contract locally with
        ``eval_legendre`` at each node (as an angle-integration identity
        check does), rather than route every
        node through this per-angle cache.  The key is the plain
        ``float(angle)`` -- no rounding/tolerance -- so two angles that
        differ only in floating-point noise (e.g. ``45.0`` vs.
        ``45.00000000000001``) are distinct cache entries; a recomputed
        angle that happens to differ from a previously cached one just
        cache-misses harmlessly (an extra, correct, recomputation), it
        never returns a wrong cached value.
        """
        key = (ri, float(angle))
        cached = self._angle_cache.get(key)
        if cached is not None:
            return cached
        rxn = self.reactions[ri]
        rd = self._rxn_data[ri]
        nL = rd["ZZ"].shape[0]
        costheta = np.cos(np.deg2rad(angle))
        out = {"PL": eval_legendre(np.arange(nL), costheta)}
        if rxn.entrance == rxn.exit:
            out["diag_Pl"] = eval_legendre(rd["diag_l"], costheta)
            out["f_C"] = self._coulomb_amplitude_on_grid(rxn.entrance, angle)
        self._angle_cache[key] = out
        return out

    def dsigma_curves(self, theta, reaction=0, ctx=None) -> dict:
        """Once-per-(theta, reaction) precompute for a ``dsigma`` reaction:
        ``{"tfull": T_full, "BL": B_L}`` (:meth:`_dsigma_Tfull`,
        :meth:`_dsigma_BL_from_Tfull`).  A caller evaluating several
        datasets at different angles on ONE reaction (the whole point of
        the datasets-decoupled evaluation flow, see
        ``docs/ARCHITECTURE.md``) should build this ONCE per theta
        and pass it back into :meth:`dsigma_at_angle` as ``precomputed=``
        for every angle, instead of letting each call rebuild ``T_full``
        (which would otherwise re-run :meth:`_resonant_T`'s einsum once per
        angle -- cheap-ish but still O(n_datasets), and the elastic IT term
        needs ``T_full`` itself, not just ``B_L``, so ``raw()``'s
        angle-independent ``B_L`` alone is not enough to share for elastic
        reactions).  ``ctx``, if given, is a shared :meth:`eval_context`
        result forwarded to :meth:`_dsigma_Tfull`.
        """
        ri = self._resolve_reaction(reaction)
        Tfull = self._dsigma_Tfull(theta, ri, ctx)
        rd = self._rxn_data[ri]
        BL = self._dsigma_BL_from_Tfull(rd["ZZ"], Tfull)
        return {"tfull": Tfull, "BL": BL}

    def dsigma_at_angle(self, theta, reaction=0, angle=None,
                        ctx=None, precomputed=None) -> np.ndarray:
        """Differential cross section dsigma/dOmega(E) at an explicit c.m.
        ``angle`` (degrees), in barn/sr.  ``angle`` is REQUIRED (no
        reaction-level fallback: the c.m. angle is a per-dataset quantity,
        ``DataSet.angle`` -- see ``Reaction``'s docstring).

        entrance != exit (reaction): ``factor * _dsigma_from_BL(...)``
        applied to ``_dsigma_BL``'s ``B_L`` -- the AZURE2 RR/non-elastic
        branch in the **reaction (event) convention**, with
        ``factor = 2.0 if entrance.identical else 1.0`` (matching
        :meth:`_sigma_integrated` and AZURE2 so that
        ``int_{4 pi} (dsigma/dOmega) dOmega == sigma_int`` universally for
        all four ``(entrance.identical, exit.identical)`` combinations).
        When the exit pair consists of identical spin-0 bosons
        (``exit.identical=True``), ``dsigma/dOmega`` is therefore per
        **reaction event** (if a detector counts both indistinguishable
        exit particles without distinguishing them, the single-particle
        inclusive yield is ``2 * dsigma/dOmega`` integrated over a
        hemisphere ``2 pi``).

        entrance == exit (elastic): AZURE2's CT/IT/RT decomposition
        (``GenMatrixFunc.cpp:280-309``, ported verbatim)::

            dsigma/dOmega = CT + RT + IT
            CT = _FM2_TO_BARN |f_C|^2 (pi/k_in^2)
            RT = rt_factor * _dsigma_from_BL(i1i2, k_in2, PL, B_L)
            IT = _FM2_TO_BARN i1i2 it_factor sqrt(pi)/k_in^2
                   Re[ i sum_{diag pathways m} (2J_m+1) f_C
                       conj(T_full(m)) P_{l_m}(cos theta) ]

        with ``B_L``/``T_full`` from ``_dsigma_Tfull`` (elastic diagonal
        pathways already carry the extra ``tphase`` correction).
        Following AZURE2's truncation convention, hard-sphere phase shifts
        ``phi_l`` are included ONLY on partial waves ``l`` with at least
        one declared :class:`Level` -- add zero-width dummy ``Level``s for
        omitted low-``l`` partial waves whenever ``k * a >= 1`` (a
        ``UserWarning`` is emitted at model construction if any omitted
        partial wave with ``l <= floor(max(k*a))`` has ``max(k*a) >= 1``).
        ``rt_factor``/``it_factor`` are 4.0/2.0 for identical spin-0 pairs
        (Mott, ``Pair.identical``) else 1.0/1.0; CT has no i1i2 factor
        (AZURE2 never applies one to the pure Coulomb amplitude).  Masked
        to 0 below the entrance threshold without NaN.  ``ctx``, if given,
        is a shared :meth:`eval_context` result forwarded to
        :meth:`_dsigma_Tfull` (ignored if ``precomputed`` is given).
        ``precomputed``, if given, is a :meth:`dsigma_curves` result reused
        instead of rebuilding ``T_full``/``B_L`` -- the per-dataset,
        multiple-angles-on-one-reaction fast path.

        The angle-dependent scalars are cached per ``(reaction, angle)``
        (:meth:`_dsigma_angle_data`) under the assumption of a small fixed
        angle set -- one call per dataset angle, not a many-node
        quadrature sweep (see that method's docstring for the
        angle-integration alternative and the float-equality cache-key
        semantics).
        """
        ri = self._resolve_reaction(reaction)
        rxn = self.reactions[ri]
        if rxn.observable != "dsigma":
            raise ValueError(
                "dsigma_at_angle requires an observable='dsigma' reaction, "
                f"got {rxn.observable!r}")
        if angle is None:
            raise ValueError(
                "dsigma_at_angle: angle is required (a Reaction carries "
                "no angle -- see DataSet.angle)")
        if not (0 < angle < 180):
            raise ValueError(
                f"dsigma_at_angle: angle must be strictly between 0 and "
                f"180 degrees (c.m.), got {angle!r}")
        rd = self._rxn_data[ri]
        if precomputed is None:
            Tfull = self._dsigma_Tfull(theta, ri, ctx)
            B = self._dsigma_BL_from_Tfull(rd["ZZ"], Tfull)
        else:
            Tfull = precomputed["tfull"]
            B = precomputed["BL"]
        ad = self._dsigma_angle_data(ri, angle)
        dsig = self._dsigma_from_BL(rd["i1i2"], rd["k_in2"], ad["PL"], B)

        if rxn.entrance == rxn.exit:
            dsig = rd["rt_factor"] * dsig
            dsig = dsig + (_FM2_TO_BARN * np.abs(ad["f_C"]) ** 2
                          * np.pi / rd["k_in2"])
            diag = rd["diag_mask"]
            if diag.any():
                term = (np.sum(rd["diag_weight"][:, None]
                              * ad["diag_Pl"][:, None]
                              * Tfull[diag, :].conj(), axis=0) * ad["f_C"])
                dsig = dsig + (_FM2_TO_BARN * rd["i1i2"] * rd["it_factor"]
                              * np.sqrt(np.pi) / rd["k_in2"]
                              * np.real(1j * term))
        elif rxn.entrance.identical:
            dsig = 2.0 * dsig

        return np.where(rd["open_ent"], dsig, 0.0)

    def unsmeared(self, theta=None, reaction=0, ctx=None,
                 angle=None, *, exit_momentum: bool = False) -> np.ndarray:
        """Unsmeared, unnormalised cross section for one reaction,
        dispatched on ``reaction.observable``: ``"hoes"`` (default, THM
        half-off-energy-shell), ``"sigma"``/``"sfactor"`` (on-shell
        angle-integrated cross section / astrophysical S-factor), or
        ``"dsigma"`` (differential: entrance != exit is the reaction
        branch, entrance == exit is elastic scattering -- ``angle`` is
        REQUIRED for this observable, the c.m. angle being a per-dataset
        quantity, see ``Reaction``'s docstring).  ``exit_momentum``
        (``hoes`` only, default ``False``) multiplies by the
        ``k_f / mu_f`` factor when ``True``.  ``ctx``, if given,
        is a shared :meth:`eval_context` result (the per-theta interior,
        module docstring) reused instead of rebuilding it; otherwise one
        is built internally."""
        if theta is None:
            theta = self.theta0()
        ri = self._resolve_reaction(reaction)
        if self.reactions[ri].observable != "dsigma":
            return self.raw(theta, ri, ctx, exit_momentum=exit_momentum)
        if exit_momentum:
            raise ValueError("exit_momentum=True is only defined for "
                             "observable='hoes' reactions")
        if ctx is None:
            ctx = self.eval_context(theta)
        if angle is None:
            raise ValueError(
                "unsmeared: observable='dsigma' requires an explicit "
                "angle= (a Reaction carries no angle -- see "
                "DataSet.angle in the per-dataset evaluation flow)")
        return self.dsigma_at_angle(theta, ri, angle, ctx)

    def exit_momentum(self, reaction=0) -> np.ndarray:
        """Exit-channel momentum ``k_f(E)`` (fm^-1) on ``e_grid`` for a
        ``hoes`` reaction (0 below the exit threshold).  Used by
        ``DataSet.exit_momentum=True`` (opt-in) to multiply
        ``k_f / mu_f`` into the shared raw curve."""
        ri = self._resolve_reaction(reaction)
        if self.reactions[ri].observable != "hoes":
            raise ValueError("exit_momentum is only defined for "
                             "observable='hoes' reactions")
        return self._rxn_data[ri]["kf"]

    def raw(self, theta=None, reaction=0, ctx=None, *,
            exit_momentum: bool = False) -> np.ndarray:
        """The once-per-reaction physics curve (module docstring's
        evaluation flow): the piece shared by every dataset/query that
        references this reaction, BEFORE any per-dataset experimental
        effect (angle contraction, smearing, norm).  For ``sfactor``,
        ``raw`` holds the unsmeared S(E) on ``e_grid``.

        - ``hoes``: the unnormalised, unsmeared HOES cross section
          (:meth:`_sigma_hoes`, default ``exit_momentum=False`` omitting
          ``k_f / mu_f``) -- identical to :meth:`unsmeared` for this
          observable.
        - ``sigma``: the on-shell cross section sigma(E), in barn
          (:meth:`_sigma_integrated`).
        - ``sfactor``: the unsmeared S-factor S(E) on the grid
          (:meth:`sfactor_grid` of the unsmeared sigma) -- identical to
          :meth:`unsmeared`.  When ``sigma_res > 0``, ``FitSpec`` smears
          ``sigma(E)`` first (log-shift stabilised) and multiplies by
          ``E exp(2 pi eta(E))`` at the evaluation energy (AZURE2 Manual
          Eq. 5).
        - ``dsigma``: the angle-INDEPENDENT Legendre coefficients
          ``B_L(E)`` (:meth:`_dsigma_BL`), shape ``(nL, nE)`` -- NOT
          contracted with any angle; use :meth:`dsigma_at_angle` for the
          per-dataset angle contraction (and, for elastic reactions, the
          CT/IT/RT assembly).

        ``ctx``, if given, is a shared :meth:`eval_context` result reused
        instead of rebuilding the interior; otherwise one is built
        internally.
        """
        if theta is None:
            theta = self.theta0()
        ri = self._resolve_reaction(reaction)
        rxn = self.reactions[ri]
        if exit_momentum and rxn.observable != "hoes":
            raise ValueError("exit_momentum=True is only defined for "
                             "observable='hoes' reactions")
        if ctx is None:
            ctx = self.eval_context(theta)
        if rxn.observable == "hoes":
            return self._sigma_hoes(theta, ri, ctx,
                                    exit_momentum=exit_momentum)
        if rxn.observable == "sigma":
            return self._sigma_integrated(theta, ri, ctx)
        if rxn.observable == "sfactor":
            return self.sfactor_grid(ri, self._sigma_integrated(theta, ri, ctx))
        return self._dsigma_BL(theta, ri, ctx)

    def __call__(self, theta, e_out, reaction=0, ctx=None,
                angle=None, *, exit_momentum: bool = False) -> np.ndarray:
        """Physics-only convenience: :meth:`unsmeared` interpolated at
        arbitrary output energies ``e_out``.  No normalisation, no
        per-dataset smearing -- the model does not
        own those (see ``mrmpy.spec.DataSet``/``FitSpec``); use ``FitSpec.curve``
        for the normalised, resolution-smeared curve a fit actually
        compares to data.  ``angle`` and ``exit_momentum`` are forwarded to
        :meth:`unsmeared`."""
        raw = self.unsmeared(theta, reaction, ctx, angle,
                             exit_momentum=exit_momentum)
        return np.interp(e_out, self.e_grid, raw)

    # ------------------------------------------------------------------
    # Brune <-> formal parameter conversion
    # ------------------------------------------------------------------
    def _channel_shift(self, ch: Channel):
        """Channel shift function S_c(E) in the entrance c.m. frame.

        Uses the precomputed spline inside ``tab.b_grid`` and falls back to
        exact mpmath evaluation outside ``b_grid`` so Brune root-finding
        bracket expansion never silently extrapolates the spline or crashes
        on strongly shifted levels.
        """
        off = self.offsets[ch.pair]
        tab = self.tab[ch.pair]
        lo, hi = float(tab.b_grid[0]), float(tab.b_grid[-1])

        def _shift(x, l=ch.l, t=tab, o=off, _lo=lo, _hi=hi):
            ec = x + o
            if _lo <= ec <= _hi:
                return float(t.shift_interp(l, ec))
            return float(t.shift_exact(l, ec))

        return _shift

    def _channel_shift_deriv(self, ch: Channel):
        off = self.offsets[ch.pair]
        tab = self.tab[ch.pair]
        return lambda x, l=ch.l, t=tab, o=off: float(
            t.shift_interp_deriv(l, x + o))

    def domain_report(self, theta=None):
        """Per-group Brune mass-matrix (M) domain diagnostic (see
        :func:`mrmpy.brune.domain_report`) -- reporting only, never a
        refusal (the sole refusal in this module is :meth:`to_formal` /
        ``brune.physical_to_formal``, unaffected by this method).

        Only meaningful in ``parametrization="brune"``: M tests whether
        the *physical* Brune parameters (``Ẽ_i``, ``γ̃_ic``) correspond to
        a real formal R-matrix, and only in brune mode does ``theta``
        already hold physical parameters (in formal mode the group's
        non-reference levels are boundary-condition parameters, not
        physical energies/widths, so M would not have its Gram-matrix
        meaning there).

        Returns a list aligned with ``self.groups``: ``None`` for a
        singleton (non-interfering) group -- M is trivially ``[[1]]``,
        always positive-definite, nothing to report -- and a
        :class:`mrmpy.brune.DomainReport` for every multi-level group.
        """
        if self.parametrization != "brune":
            raise ValueError(
                "domain_report is only defined for parametrization="
                f"'brune' (theta must already hold physical Brune "
                f"parameters); this model uses "
                f"parametrization={self.parametrization!r}")

        if theta is None:
            theta = self.theta0()
        ers_all, gam_all = self._scatter(theta)
        reports = []
        for g, ers, G in zip(self.groups, ers_all, gam_all):
            if len(g.levels) == 1:
                reports.append(None)
                continue
            shifts = [self._channel_shift(ch) for ch in g.channels]
            shift_derivs = [self._channel_shift_deriv(ch) for ch in g.channels]
            gamma_w2 = np.array([
                3 * HBARC ** 2 / (2 * ch.pair.mu * ch.pair.radius ** 2)
                for ch in g.channels])
            reports.append(_brune.domain_report(
                ers, G, shifts, shift_derivs=shift_derivs,
                gamma_w2=gamma_w2))
        return reports

    def _convert(self, theta, direction: str) -> np.ndarray:

        ers_all, gam_all = self._scatter(theta)
        out = []
        for gi, (g, ers, G) in enumerate(zip(self.groups, ers_all, gam_all)):
            # ers are internal (c.m.); convert results back to the declared
            # frame so to_physical/to_formal map declared -> declared
            if len(g.levels) == 1:
                out.append(np.concatenate([[ers[0] + self._eshift], G[0]]))
                continue
            shifts = [self._channel_shift(ch) for ch in g.channels]
            b_c = [s(ers[self._ref_level[gi]]) for s in shifts]
            if direction == "to_physical":
                ers_new, g_new = _brune.formal_to_physical(ers, G, shifts, b_c)
            else:
                ers_new, g_new = _brune.physical_to_formal(ers, G, shifts, b_c)
            block = np.empty((len(g.levels), 1 + G.shape[1]))
            block[:, 0] = ers_new + self._eshift
            block[:, 1:] = g_new
            out.append(block.ravel())
        return np.concatenate([b.ravel() for b in out])

    def to_physical(self, theta) -> np.ndarray:
        """Convert a formal-mode theta to physical (Brune) parameters."""
        return self._convert(theta, "to_physical")

    def to_formal(self, theta) -> np.ndarray:
        """Inverse of :meth:`to_physical`."""
        return self._convert(theta, "to_formal")

    # ------------------------------------------------------------------
    # derived quantities (post-processing; exact mpmath evaluations)
    # ------------------------------------------------------------------
    def _group_physical(self, gi: int, ers, G):
        """Physical (Brune) ``(ers, G)`` for group ``gi`` (in entrance c.m.):
        converts via :func:`mrmpy.brune.formal_to_physical` when
        ``self.parametrization == "formal"`` and ``len(ers) > 1``.  Caches
        the most recent single-group conversion so loops over levels or
        channels of the same group at a fixed ``theta`` avoid redundant
        root-finding."""
        if self.parametrization != "formal" or len(ers) <= 1:
            return ers, G
        key = (gi, ers.tobytes(), G.tobytes())
        if self._phys_cache is not None and self._phys_cache[0] == key:
            return self._phys_cache[1]
        g = self.groups[gi]
        shifts = [self._channel_shift(ch) for ch in g.channels]
        b_c = [s(ers[self._ref_level[gi]]) for s in shifts]
        res = _brune.formal_to_physical(ers, G, shifts, b_c)
        self._phys_cache = (key, res)
        return res

    def observed_widths(self, theta=None, fast=False, *, _physical=False):
        """Observed partial widths per (group, level, channel), in MeV.

        ``Gamma_c = 2 P_c(E_R) gamma_c^2 / (1 + sum_c' gamma_c'^2 dS_c'/dE)``
        (full all-channel Thomas factor).  Returns a list over groups, each
        a list over levels, each a per-channel real ``float`` array; closed
        channels (``E_c <= 0``) always return ``0.0`` (Lane & Thomas, Rev.
        Mod. Phys., 1958, Eq. II.4.4a).

        In multi-level ``formal`` mode (groups with ``N >= 2`` levels),
        formal parameters are converted to physical (Brune) parameters via
        :func:`mrmpy.brune.formal_to_physical` (same as :meth:`to_physical`)
        before evaluating the formula, unless ``_physical=True`` (used by
        callers such as :mod:`mrmpy.postprocess` that already converted
        ``theta`` to physical coordinates).

        ``fast=True`` uses the ``shift_interp_deriv`` spline for ``dS_c/dE``
        (the Brune S-tilde algebra's own derivative, accurate to about
        1e-9 away from a threshold) and interpolates ``P_c`` off the
        grid table (exact mpmath ``P_c`` for a channel energy outside the
        table, where interpolation would clamp to the edge value);
        ``fast=False`` (the default, "exact" path) uses exact
        mpmath ``P_c`` and a guarded central difference for ``dS_c/dE``
        (``_shift_deriv_guarded``, see its docstring; the spline derivative
        is less accurate than the guarded difference near a threshold).
        Raises for a neutral s-wave channel within ~1 keV of its own
        threshold, where ``dS_0/dE`` genuinely diverges (see
        ``_check_neutral_swave_threshold``).

        For a level sharing its J^pi group with other levels the per-level
        Thomas factor above is only an approximation of the observed width
        (Lane & Thomas, Rev. Mod. Phys., 1958, Eqs. XII.3.3-3.6; Brune,
        Phys. Rev. C, 2002, Eq. 16).
        """
        if theta is None:
            theta = self.theta0()
        ers_all, gam_all = self._scatter(theta)
        out = []
        for gi, (g, ers, G) in enumerate(zip(self.groups, ers_all, gam_all)):
            if not _physical:
                ers, G = self._group_physical(gi, ers, G)
            glev = []
            for lv_i in range(len(g.levels)):
                er = ers[lv_i]
                ds = np.empty(len(g.channels))
                pen = np.empty(len(g.channels), dtype=float)
                for c, ch in enumerate(g.channels):
                    ec = er + self.offsets[ch.pair]
                    tab = self.tab[ch.pair]
                    _check_neutral_swave_threshold(ch.pair, ch.l, ec)
                    if fast:
                        ds[c] = float(tab.shift_interp_deriv(ch.l, ec))
                        if ec <= 0.0:
                            pen[c] = 0.0
                        elif tab.e_grid[0] <= ec <= tab.e_grid[-1]:
                            pen[c] = float(np.real(
                                np.interp(ec, tab.e_grid, tab.P[ch.l])))
                        else:   # np.interp would clamp to the table edge
                            pen[c] = float(np.real(
                                tab.penetration_exact(ch.l, ec)))
                    else:
                        ds[c] = _shift_deriv_guarded(tab, ch.l, ec)
                        pen[c] = (0.0 if ec <= 0.0 else float(np.real(
                            tab.penetration_exact(ch.l, ec))))
                gv = G[lv_i]
                corr = 1.0 + np.sum(gv ** 2 * ds)
                widths = np.where(pen > 0.0, 2.0 * pen * gv ** 2 / corr, 0.0)
                glev.append(widths)
            out.append(glev)
        return out

    def anc2(self, level, channel, theta=None, convention="tilde") -> float:
        """Squared ANC (fm^-1) of a subthreshold level in a bound channel.

        ``convention="tilde"`` (default) returns ``C~^2`` with
        ``C~ = l! C / Gamma(l+1+eta)`` (Tribble et al., Rep. Prog. Phys.,
        2014, Eq. 2.16); ``"plain"`` returns ``C^2``, the asymptotic
        normalisation coefficient squared of (Mukhamedzhanov & Tribble,
        Phys. Rev. C, 1999, Eqs. 55, 60; Brune, Phys. Rev. C, 2002,
        Eq. 15; Mukhamedzhanov, Shubhchintak & Bertulani, Phys. Rev. C,
        2017, Eqs. 10, 13).  They differ by ``Gamma(l+1+eta)^2 / (l!)^2``
        (see :meth:`_anc2_both`).

        Uses the full all-channel Thomas denominator
        ``1 + sum_c' gamma_c'^2 dS_c'/dE`` (matching :meth:`observed_widths`)
        and converts multi-level ``formal`` parameters to physical (Brune)
        parameters first.

        ``level`` is a :class:`Level` (or ``(group_index, level_index)``);
        ``channel`` is the bound channel's index or ``(pair, l[, s])`` key.
        ``dS/dE`` uses the guarded central difference (see
        :meth:`observed_widths`/``_shift_deriv_guarded``); raises for a
        neutral s-wave channel within ~1 keV of threshold.
        """
        if convention not in ("tilde", "plain"):
            raise ValueError("convention must be 'tilde' or 'plain'")
        c2, ct2 = self._anc2_both(level, channel, theta)
        return ct2 if convention == "tilde" else c2

    def _anc2_both(self, level, channel, theta=None, *, _physical=False):
        """``(C^2, C~^2)`` in fm^-1 from one mpmath pass; ``C~^2 = (l!)^2
        C^2 / Gamma(l+1+eta)^2``; the (l!)^2 factor is 1 for l <= 1.

        Uses the all-channel Thomas denominator
        ``1 + sum_c' gamma_c'^2 dS_c'/dE`` (Brune 2002 Eq. 15; MSB 2017
        Eqs. 10, 13), converts multi-level ``formal`` parameters to physical
        via :meth:`_group_physical` (unless ``_physical=True``), and combines
        ``Gamma(l+1+eta_b)`` and ``W_{-eta_b, l+1/2}(2 kappa R)`` inside
        ``mpmath`` before casting to ``float`` so heavy near-threshold
        systems (``eta_b >= 110``) never overflow float64."""
        if theta is None:
            theta = self.theta0()
        gi, li, cidx = self._resolve_level(level)
        ci = channel if isinstance(channel, int) else cidx[_norm_wkey(channel)]
        ers_all, gam_all = self._scatter(theta)
        g = self.groups[gi]
        ers, G = ers_all[gi], gam_all[gi]
        if not _physical:
            ers, G = self._group_physical(gi, ers, G)
        ch = g.channels[ci]
        er = ers[li]
        gv = G[li]
        gc = gv[ci]
        ec = er + self.offsets[ch.pair]
        if ec >= 0:
            raise ValueError("ANC is defined for a subthreshold (bound) "
                             "channel (channel energy < 0)")
        ds = np.empty(len(g.channels))
        for c, chc in enumerate(g.channels):
            ec_c = er + self.offsets[chc.pair]
            _check_neutral_swave_threshold(chc.pair, chc.l, ec_c)
            ds[c] = _shift_deriv_guarded(self.tab[chc.pair], chc.l, ec_c)
        corr = 1.0 + float(np.sum(gv ** 2 * ds))
        pair = ch.pair
        kappa = pair.kappa(ec)
        eta_b = pair.eta_bound(ec)
        rho = kappa * pair.radius
        with mp.workdps(coulomb.DPS):
            w = coulomb.whittaker_W(ch.l, eta_b, rho)
            gam = mp.gamma(ch.l + 1 + eta_b)
            gw = gam * w
            pref = (mp.mpmathify(gc) ** 2 / mp.mpmathify(corr)
                    / mp.mpmathify(HBARC ** 2 / (2 * pair.mu * pair.radius)))
            c2 = float(pref / (w * w))
            ct2 = float(pref * (math.factorial(ch.l) ** 2) / (gw * gw))
        return c2, ct2


# ---------------------------------------------------------------------------
# group assembly (auto: one level matrix per distinct J^pi, AZURE2 JGroup)
# ---------------------------------------------------------------------------
def _assemble_groups(levels, validate_channels, interference=True):
    """Build the internal :class:`JGroup`s from a flat list of user
    :class:`Level`s.  Interfering levels sharing a J^pi and an
    ``interference_group`` tag (``None`` = the default group) form one
    group, in declaration order (the level whose ``S_c(E_R)`` is the
    formal-mode boundary constant is chosen separately, by
    :func:`_reference_levels`); a level that does not interfere (local
    flag, else the global ``interference``) is a single-level group.
    Levels with distinct J^pi never interfere.  Groups are ordered by
    first appearance.  Returns ``(groups, level_pos)`` where
    ``level_pos[id(level)] = (gi, li, {(pair,l,s): channel_index})``."""
    members, labels = {}, {}
    for idx, lv in enumerate(levels):
        J, parity = parse_jpi(lv.jpi)
        jp = _jpi_str(J, parity)
        tag = lv.interference_group
        if level_interferes(lv.interference, tag, interference,
                            f"level {lv.label or jp + '@' + format(lv.energy, 'g')}"):
            key, lab = (J, parity, tag), jp if tag is None else f"{jp} [{tag}]"
        else:  # isolated: labelled by its (unique) level name below
            key, lab = (J, parity, idx), None
        members.setdefault(key, []).append(idx)
        labels.setdefault(key, lab)

    groups, level_pos, used_names, used_glabels = [], {}, {}, {}
    for gi, (key, idxs) in enumerate(members.items()):
        J, parity = key[:2]

        # union of (pair, l, s) channels, deterministically ordered
        chan_keys = []
        for i in idxs:
            for wkey in levels[i].widths:
                ck = _norm_wkey(wkey)
                if ck not in chan_keys:
                    chan_keys.append(ck)
        chan_keys.sort(key=lambda k: (_pair_label(k[0]), k[1], k[2]))
        # Bose exchange symmetry strictly forbids odd orbital angular
        # momentum l on an identical spin-0 boson pair, regardless of
        # validate_channels.
        for pair, l, s in chan_keys:
            if pair.identical and l % 2:
                raise ValueError(
                    f"J^pi {_jpi_str(J, parity)!r}: channel "
                    f"(pair={_pair_label(pair)}, l={l}, s={s}) has odd "
                    "orbital angular momentum l on an identical spin-0 boson "
                    "pair (forbidden by Bose exchange symmetry; enforced even "
                    "when validate_channels=False)")
        if validate_channels:
            for pair, l, s in chan_keys:
                if not channel_allowed(J, parity, pair, l, s):
                    raise ValueError(
                        f"J^pi {_jpi_str(J, parity)!r}: channel "
                        f"(pair={_pair_label(pair)}, l={l}, s={s}) violates "
                        "the angular-momentum/parity selection rules")
        chan_index = {ck: c for c, ck in enumerate(chan_keys)}
        channels = [Channel(p, l, s) for (p, l, s) in chan_keys]

        glevels = []
        for li, i in enumerate(idxs):
            lv = levels[i]
            gammas = [0.0] * len(chan_keys)
            for wkey, val in lv.widths.items():
                gammas[chan_index[_norm_wkey(wkey)]] = val
            name = lv.label or f"{_jpi_str(J, parity)}@{lv.energy:g}"
            if name in used_names:
                used_names[name] += 1
                name = f"{name}#{used_names[name]}"
            else:
                used_names[name] = 0
            glevels.append(_GLevel(er=lv.energy, gammas=tuple(gammas),
                                   name=name))
            level_pos[id(lv)] = (gi, li, chan_index)

        glabel = labels[key] or f"{_jpi_str(J, parity)} [{glevels[0].name}]"
        if glabel in used_glabels:  # a tag equal to an isolated level's name
            used_glabels[glabel] += 1
            glabel = f"{glabel}#{used_glabels[glabel]}"
        else:
            used_glabels[glabel] = 0
        groups.append(JGroup(jr=J, parity=parity, channels=channels,
                             levels=glevels, label=glabel))
    return groups, level_pos


def _reference_levels(groups, levels, level_pos, M_boundary):
    """Per group, the index of the reference level: the one flagged
    ``boundary_level`` for ``M_boundary="ref-level"`` (exactly one per
    multi-level group; a single-level group may omit it), otherwise the
    lowest declared energy (first declared on a tie).  A flag with any
    other ``M_boundary`` raises."""
    flags = {}
    for lv in levels:
        if lv.boundary_level:
            gi, li, _ = level_pos[id(lv)]
            flags.setdefault(gi, []).append(li)
    if flags and M_boundary != "ref-level":
        raise ValueError("a level sets boundary_level=True but M_boundary "
                         f"is {M_boundary!r}; the flag requires "
                         "M_boundary='ref-level'")
    refs = []
    for gi, g in enumerate(groups):
        if M_boundary != "ref-level":
            refs.append(int(np.argmin([lv.er for lv in g.levels])))
            continue
        f = flags.get(gi, [])
        if len(f) > 1 or (not f and len(g.levels) > 1):
            raise ValueError(
                f"M_boundary='ref-level': J^pi group {g.label!r} has "
                f"{len(f)} levels with boundary_level=True; exactly one is "
                "required in a multi-level group")
        refs.append(f[0] if f else 0)
    return refs
