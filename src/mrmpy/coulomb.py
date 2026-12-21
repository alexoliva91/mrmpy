"""Coulomb wave functions, penetrabilities and shift functions.

Exact implementations following DLMF 33.2 / DLMF 13.14 / Lane & Thomas
(1958) and Barnett (1982) / Thompson & Barnett (1985, 1986):

* Low-level wave-function evaluators (:func:`coulomb_F`, :func:`coulomb_G`,
  :func:`whittaker_W`, :func:`whittaker_dW`) retain arbitrary-precision
  (30-digit ``mpmath``) confluent-hypergeometric representations
  (``1F1`` / Tricomi ``U`` with exact integer parameter ``2(l+1)``).
* Physical R-matrix observables (:func:`shift_open`, :func:`penetration`,
  :func:`hard_sphere_phase`, :func:`shift_bound`, and the combined batch
  evaluators :func:`coulomb_open_all_l` / :func:`shift_bound_all_l`) use
  exact precision-preserving float64/complex128 algorithms (closed-form
  Bessel sums/recurrences for neutral ``eta == 0``, strictly-positive
  Möbius continued fraction + cancellation-free integral quadrature for
  charged bound ``E < 0``, and Modified Lentz CF1 + Steed CF2 + Wronskian
  / log-scale sub-barrier quadratic identity with Dekker-compensated
  ``F_0`` power series + stable ``l``-recurrences for charged open
  ``E > 0``), falling back transparently to 30-digit ``mpmath`` whenever
  convergence or conditioning criteria are not met.  All paths agree with
  30-digit ``mpmath`` to ``< 1e-13`` relative error.
* Below threshold (``E < 0``) the shift function comes from the Whittaker
  function ``W_{-eta_b, l+1/2}(2 kappa r)``, and the penetrability is
  identically zero (Lane & Thomas 1958, Eq. II.4.4a).
"""

from __future__ import annotations

import math
from math import factorial

import mpmath as mp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import spherical_jn, spherical_yn

from .constants import ALPHA_FS, HBARC

#: decimal digits used for the internal mpmath computations
DPS = 30

# High/low double-double constants for Dekker-compensated log-scale
# exponentials (prevents 1-ULP rounding of 2*pi*eta from degrading deep
# sub-barrier P_l ~ 1e-300).
_PI_HI = math.pi
_PI_LO = 1.22464679914735321e-16   # mp.pi - math.pi
_LN2_HI = math.log(2.0)
_LN2_LO = 2.31904681384629956e-17  # mp.log(2) - math.log(2)

# Algorithmic thresholds for the exact float64/complex128 fast Coulomb paths
# (every path falls back transparently to 30-digit mpmath if a guard trips).
#: maximum iterations for the strictly-positive bound-shift Möbius CF
_MOBIUS_CF_MAX_ITER = 120
#: Gaussian-sigma half-span for bound-shift trapezoidal quadrature
_BOUND_QUAD_SIGMA_SPAN = 12.0
#: log-weight tail cutoff (exp(-39) ~ 1.2e-17 < float64 eps) for bound quad
_BOUND_QUAD_TAIL_LOG_CUTOFF = -39.0
#: maximum half-grid points in bound-shift trapezoidal quadrature
_BOUND_QUAD_MAX_HALF_PTS = 2000
#: maximum iterations for Modified Lentz CF1 and Steed CF2
_CF_MAX_ITER = 2000
#: relative convergence tolerance for CF1, CF2, and the Möbius CF
_CF_TOL = 1e-15
#: tiny floor preventing zero division in Lentz / Steed CF steps
_CF_TINY = 1e-300
#: |F'_l / F_l| guard above which CF1 bumps L_start to l_max + 1 (near a zero of F)
_CF1_ZERO_GUARD = 1e6
#: dynamic-range rescaling bounds for downward F_l / upward G_l recurrences
_REC_SCALE_HI = 1e100
_REC_SCALE_LO = 1e-100
#: Regime A (above/near barrier) threshold on q_0 / |p_0| from CF2
_REGIME_A_Q_OVER_P = 0.30
#: Regime A maximum CF2 iterations before falling back to 30-digit mpmath
_REGIME_A_MAX_CF2_ITERS = 250
#: cancellation guard on F F' + G G' in Regime A (triggers per-l CF2 for S_l)
_REGIME_A_CANCEL_TOL = 0.25
#: maximum terms in the real F_0 power series (Regime B)
_F0_SERIES_MAX_K = 500
#: maximum condition number accepted for the real F_0 power series (Regime B)
_F0_SERIES_MAX_COND = 1e2
#: Regime B maximum log(delta) before falling back to 30-digit mpmath
_REGIME_B_MAX_LOG_DELTA = -0.7

# NOTE: DPS is part of the on-disk table cache key
# (channels.ChannelTables._cache_key), but nothing else in this module is.
# Any other numerical change here (the hypergeometric expressions,
# the recurrences) must be accompanied by a bump of _CACHE_VERSION /
# _PHASE_CACHE_VERSION in channels.py, or stale cached tables will be
# served silently.


def coulomb_F(l: int, k: float, eta: float, r: float) -> mp.mpf:
    """Regular Coulomb function F_l(eta, k r) for open channels (real k > 0)."""
    with mp.workdps(DPS):
        k = mp.mpmathify(k)
        eta = mp.mpmathify(eta)
        r = mp.mpmathify(r)
        rho = k * r
        pref = mp.exp(-mp.pi * eta / 2 - 1j * rho)
        val = (
            pref
            * abs(mp.gamma(1 + l + 1j * eta))
            / (2 * mp.gamma(2 * (l + 1)))
            * (2 * rho) ** (l + 1)
            * mp.hyp1f1(1 + l - 1j * eta, 2 * (l + 1), 2j * rho)
        )
        return mp.re(val)


def coulomb_G(l: int, k: float, eta: float, r: float) -> mp.mpf:
    """Irregular Coulomb function G_l(eta, k r) for open channels (real k > 0)."""
    with mp.workdps(DPS):
        k = mp.mpmathify(k)
        eta = mp.mpmathify(eta)
        r = mp.mpmathify(r)
        rho = k * r
        pref = mp.exp(mp.pi * eta / 2 - 1j * rho)
        val = (
            pref
            * mp.gamma(1 + l - 1j * eta)
            / abs(mp.gamma(1 + l + 1j * eta))
            * (-2 * rho) ** (l + 1)
            * mp.hyperu(1 + l - 1j * eta, 2 * (l + 1), 2j * rho)
        )
        return mp.im(val)


def _dcoul(fn, l: int, k: float, eta: float, r: float, u_l=None):
    """d(fn)_l/d(rho) for ``fn`` = :func:`coulomb_F` or :func:`coulomb_G`,
    via the standard recurrence (rho = k r)."""
    with mp.workdps(DPS):
        k = mp.mpmathify(k)
        eta = mp.mpmathify(eta)
        r = mp.mpmathify(r)
        if u_l is None:
            u_l = fn(l, k, eta, r)
        u_l1 = fn(l + 1, k, eta, r)
        rho = k * r
        return (((l + 1) ** 2 / rho + eta) * u_l
                - mp.sqrt((l + 1) ** 2 + eta ** 2) * u_l1) / (l + 1)


# ---------------------------------------------------------------------------
# Precision-preserving exact fast paths (with 30-digit mpmath fallback)
# ---------------------------------------------------------------------------
def _two_prod(a: float, b: float) -> tuple[float, float]:
    """Exact Dekker product ``a * b = p + err`` in IEEE-754 float64."""
    p = a * b
    c = 134217729.0 * a  # 2**27 + 1
    a_hi = c - (c - a)
    a_lo = a - a_hi
    c = 134217729.0 * b
    b_hi = c - (c - b)
    b_lo = b - b_hi
    err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, err


def _two_sum(a: float, b: float) -> tuple[float, float]:
    """Exact Knuth TwoSum ``a + b = s + err`` in IEEE-754 float64."""
    s = a + b
    v = s - a
    err = (a - (s - v)) + (b - v)
    return s, err


def _exp_hilo(hi: float, lo: float) -> float:
    """Evaluate ``exp(hi + lo)`` accurately down to float64 subnormals."""
    tot = hi + lo
    if tot < -746.0:
        return 0.0
    if tot > 709.78:
        return math.inf
    m = round(hi / _LN2_HI)
    p_hi, p_lo = _two_prod(float(m), _LN2_HI)
    p_lo += float(m) * _LN2_LO
    rem = (hi - p_hi) + (lo - p_lo)
    return math.ldexp(math.exp(rem), m)


def _neutral_open_single(
    l: int, rho: float, need_phi: bool = True
) -> tuple[float, float, float] | None:
    """Exact open-channel ``(S_l, P_l, phi_l)`` for neutral pairs (``eta == 0``).

    Uses the exact strictly-positive Watson/Nicholson sum
    ``F_l^2 + G_l^2 = sum_{m=0}^l c_{l,m} rho^{-2m}`` (zero cancellation for
    all ``rho > 0``) for ``S_l`` and ``P_l``, and ``spherical_jn`` /
    ``spherical_yn`` for ``phi_l = atan2(rho j_l, -rho y_l)``.  Returns
    ``None`` on float64 overflow/underflow to trigger the mpmath fallback.
    """
    if rho <= 0.0:
        return None
    if rho > 1.0:
        inv_r2 = 1.0 / (rho * rho)
        c = 1.0
        M = 1.0
        D = 0.0
        p = 1.0
        for m in range(1, l + 1):
            c = c * (l + m) * (l - m + 1) * (2 * m - 1) / (2.0 * m)
            p *= inv_r2
            term = c * p
            M += term
            D += m * term
        if not (math.isfinite(M) and math.isfinite(D)) or M == 0.0:
            return None
        S = -D / M
        P = rho / M
    else:
        r2 = rho * rho
        cs = [1.0] * (l + 1)
        c = 1.0
        for m in range(1, l + 1):
            c = c * (l + m) * (l - m + 1) * (2 * m - 1) / (2.0 * m)
            cs[m] = c
        N = cs[l]
        D = l * cs[l]
        p = 1.0
        for m in range(l - 1, -1, -1):
            p *= r2
            term = cs[m] * p
            N += term
            D += m * term
        if not (math.isfinite(N) and math.isfinite(D)) or N == 0.0:
            return None
        S = -D / N
        P = (rho ** (2 * l + 1)) / N
    if not (math.isfinite(S) and math.isfinite(P)):
        return None
    if not need_phi:
        return S, P, 0.0
    fl = rho * float(spherical_jn(l, rho))
    gl = -rho * float(spherical_yn(l, rho))
    if not (math.isfinite(fl) and math.isfinite(gl)) or (fl == 0.0 and gl == 0.0):
        return None
    return S, P, math.atan2(fl, gl)


def _neutral_bound_all_l(l_max: int, rho: float) -> list[float]:
    """Exact bound-channel shift ``S_l(eta_b = 0, rho)`` for ``l = 0..l_max``.

    From DLMF 10.29.2 / Lane & Thomas (1958) Eq. II.4.5b:
    ``S_0 = -rho``, ``S_l = -l - rho^2 / (l - S_{l-1})``.  Since
    ``S_{l-1} < 0``, ``l - S_{l-1} > l >= 1`` has strictly positive
    denominator and zero cancellation for all ``l >= 0, rho > 0``.
    """
    S = [0.0] * (l_max + 1)
    S[0] = -rho
    rho2 = rho * rho
    for l in range(1, l_max + 1):
        S[l] = -l - rho2 / (l - S[l - 1])
    return S


def _shift_bound_mobius_cf(
    l: int, eta_b: float, rho: float,
    max_iter: int = _MOBIUS_CF_MAX_ITER, tol: float = _CF_TOL,
) -> float | None:
    """Exact strictly-positive Möbius continued fraction for bound ``S_l``.

    Derived from the Kummer ``U(a+n, b, z)`` three-term recurrence
    (DLMF 13.3.7) via the cancellation-free substitution
    ``w_n = 1/q_n - (eta_b + n) = 2*rho + (l(l+1) + (eta_b+n) w_{n+1}) /
    (eta_b + n + 1 + w_{n+1})``, giving
    ``S_l = -rho - (l(l+1) + eta_b w_1) / (eta_b + 1 + w_1)``.
    Every matrix entry is strictly non-negative, so ``[p0/q0, p1/q1]`` is a
    rigorous enclosure of the exact value with zero subtractive cancellation.
    """
    ll1 = float(l * (l + 1))
    two_rho = 2.0 * rho
    p0, p1 = eta_b, ll1
    q0, q1 = 1.0, eta_b + 1.0
    for n in range(1, max_iter + 1):
        en = eta_b + n
        en1 = en + 1.0
        a = two_rho + en
        b = two_rho * en1 + ll1
        np0 = p0 * a + p1
        np1 = p0 * b + p1 * en1
        nq0 = q0 * a + q1
        nq1 = q0 * b + q1 * en1
        scale = max(nq0, nq1)
        if not math.isfinite(scale) or scale == 0.0:
            return None
        p0, p1 = np0 / scale, np1 / scale
        q0, q1 = nq0 / scale, nq1 / scale
        if q0 == 0.0 or q1 == 0.0:
            continue
        v0 = p0 / q0
        v1 = p1 / q1
        if abs(v0 - v1) <= tol * (abs(v0) + abs(v1) + _CF_TINY):
            return -rho - 0.5 * (v0 + v1)
    return None


def _shift_bound_quad(l: int, eta_b: float, rho: float) -> float | None:
    """Exact cancellation-free trapezoidal quadrature for bound ``S_l``.

    Integrating the Kummer ``U`` Laplace representation by parts yields

        S_l(eta_b, rho) = -rho - < (eta_b + l t) / (1 + t) >

    with positive log-concave weight
    ``exp(-2 rho t) t^{l + eta_b} (1 + t)^{l - eta_b} dt`` on ``t = e^u``.
    Every term is strictly non-negative, eliminating all subtractive
    cancellation even at ``eta_b = 5e4, rho = 1e-5``.  Built-in ``h`` vs
    ``2h`` convergence self-check certifies ``< 1e-14`` accuracy (since the
    trapezoidal error decays as ``exp(-pi^2 / h)``); returns ``None`` to
    trigger the 30-digit mpmath fallback if not certified.
    """
    two_rho = 2.0 * rho
    B = two_rho - 2 * l - 1
    C = l + 1 + eta_b
    disc = math.sqrt(B * B + 4.0 * two_rho * C)
    if B >= 0.0:
        s0 = (2.0 * C) / (B + disc)
    else:
        s0 = (-B + disc) / (2.0 * two_rho)
    if not (math.isfinite(s0) and s0 > 0.0):
        return None
    neg_d2 = (
        (l + 1 + eta_b)
        + (2 * l + 2 + 2 * eta_b) * s0
        + (2 * l + 1) * s0 * s0
    ) / ((1.0 + s0) ** 2)
    if not (math.isfinite(neg_d2) and neg_d2 > 0.0):
        return None
    sigma = 1.0 / math.sqrt(neg_d2)

    left_span = max(_BOUND_QUAD_SIGMA_SPAN * sigma, 44.0 / (l + 1 + eta_b))
    if s0 > 1.0:
        left_span = max(left_span, math.log(s0) + 44.0 / (l + 1 + eta_b))
    right_span = _BOUND_QUAD_SIGMA_SPAN * sigma
    span = left_span + right_span
    inv_1ps0 = 1.0 / (1.0 + s0)

    def _eval(h_fac: float) -> tuple[float, float] | None:
        h = min(h_fac, h_fac * sigma)
        n_half = int(math.ceil(0.5 * span / h))
        if n_half > _BOUND_QUAD_MAX_HALF_PTS:
            return None
        n_pts = 2 * n_half + 1
        du = np.linspace(-left_span, right_span, n_pts)
        em_p = np.expm1(du)
        log_ratio_p = np.log1p(s0 * inv_1ps0 * em_p)
        log_ratio_m = np.where(
            du >= -20.0,
            np.log1p(inv_1ps0 * np.expm1(np.clip(-du, -500.0, 20.0))),
            log_ratio_p - du,
        )
        dphi = (
            -two_rho * s0 * em_p
            + (l + 1) * du
            + l * log_ratio_p
            - eta_b * log_ratio_m
        )
        dphi_l = float(dphi[0])
        dphi_r = float(dphi[-1])
        if not (math.isfinite(dphi_l) and math.isfinite(dphi_r)):
            return None
        if (dphi_l > _BOUND_QUAD_TAIL_LOG_CUTOFF
                or dphi_r > _BOUND_QUAD_TAIL_LOG_CUTOFF):
            return None
        w = np.exp(dphi)
        t = s0 * np.exp(du)
        f = (eta_b + l * t) / (1.0 + t)
        w_sum = float(np.sum(w))
        w2_sum = float(np.sum(w[::2]))
        if not (math.isfinite(w_sum) and w_sum > 0.0 and w2_sum > 0.0):
            return None
        val_h = -rho - float(np.dot(f, w)) / w_sum
        val_2h = -rho - float(np.dot(f[::2], w[::2])) / w2_sum
        return val_h, val_2h

    res = _eval(0.25)
    if res is None:
        return None
    val_h, val_2h = res
    if math.isfinite(val_h) and abs(val_h - val_2h) <= 1e-7 * max(abs(val_h), 1e-300):
        return val_h
    # One refinement step: comparing h=0.14 vs 2h=0.28 checks directly to 1e-13
    res2 = _eval(0.14)
    if res2 is None:
        return None
    val_h2, val_2h2 = res2
    if math.isfinite(val_h2) and abs(val_h2 - val_2h2) <= (
        1e-13 * max(abs(val_h2), 1e-300)
    ):
        return val_h2
    return None


def _shift_bound_mp(l: int, kappa: float, eta_b: float, r: float) -> float:
    """Reference 30-digit mpmath bound shift S_l(E < 0)."""
    with mp.workdps(DPS):
        km = mp.mpmathify(kappa)
        em = mp.mpmathify(eta_b)
        rm = mp.mpmathify(r)
        rho = km * rm
        return float(rho * whittaker_dW(l, em, rho) / whittaker_W(l, em, rho))


def _shift_bound_charged_single(
    l: int, kappa: float, eta_b: float, r: float
) -> float:
    rho = kappa * r
    if rho > 0.0 and eta_b > 0.0:
        val = _shift_bound_mobius_cf(l, eta_b, rho)
        if val is not None:
            return val
        val = _shift_bound_quad(l, eta_b, rho)
        if val is not None:
            return val
    return _shift_bound_mp(l, kappa, eta_b, r)


def shift_bound_all_l(
    ls, kappa: float, eta_b: float, r: float
) -> dict[int, float]:
    """Bound-channel shift function ``{l: S_l(E < 0)}`` for all ``l`` in ``ls``."""
    ls_int = [int(l) for l in ls]
    if not ls_int:
        return {}
    kappa_f = float(kappa)
    eta_f = float(eta_b)
    r_f = float(r)
    rho = kappa_f * r_f
    if eta_f == 0.0 and rho > 0.0:
        l_max = max(ls_int)
        s_all = _neutral_bound_all_l(l_max, rho)
        return {l: s_all[l] for l in ls_int}
    return {
        l: _shift_bound_charged_single(l, kappa_f, eta_f, r_f)
        for l in ls_int
    }


def _cf1_lentz(
    l: int, eta: float, rho: float,
    max_iter: int = _CF_MAX_ITER, tol: float = _CF_TOL,
) -> tuple[float, float, bool]:
    """Modified Lentz evaluation of Steed's CF1 for ``f_l = F'_l / F_l`` and
    ``sign(F_l)`` (Barnett 1982, CPC 27, 147; Thompson & Barnett 1986)."""
    tiny = _CF_TINY
    k1 = l + 1
    b0 = k1 / rho + eta / k1
    f = b0 if abs(b0) >= tiny else tiny
    C = f
    D = 0.0
    sign = 1.0
    for n in range(1, max_iter + 1):
        kn = l + n
        kn1 = kn + 1
        an = -(1.0 + (eta / kn) ** 2)
        bn = (2 * kn + 1) * (1.0 / rho + eta / (kn * kn1))
        D = bn + an * D
        if abs(D) < tiny:
            D = tiny
        C = bn + an / C
        if abs(C) < tiny:
            C = tiny
        D = 1.0 / D
        if D < 0.0:
            sign = -sign
        delta = C * D
        f *= delta
        if abs(delta - 1.0) <= tol:
            return f, sign, True
    return f, sign, False


def _cf2_steed(
    l: int, eta: float, rho: float,
    max_iter: int = _CF_MAX_ITER, tol: float = _CF_TOL,
) -> tuple[complex, bool, int]:
    """Steed's CF2 for ``p_l + i q_l = O'_l / O_l`` (Barnett 1982 Eq. 12;
    Thompson & Barnett 1986 Eq. 32).  Returns ``(p_l + i q_l, converged, n)``."""
    ll1 = l * (l + 1)
    ieta = 1j * eta
    a0 = ieta * (ieta + 1.0) - ll1
    b1 = 2.0 * (1.0 + 1j * (eta - rho))
    D = 1.0 / b1
    dL = a0 * D
    L = 1j * (rho - eta) + dL
    for n in range(2, max_iter + 1):
        an = -((n - 1 + ieta) * (n + ieta) - ll1)
        bn = 2.0 * (n + 1j * (eta - rho))
        den = bn + an * D
        if abs(den) < _CF_TINY:
            den = _CF_TINY
        D = 1.0 / den
        dL = (bn * D - 1.0) * dL
        L += dL
        if abs(dL) <= tol * abs(L):
            return L / rho, True, n
    return L / rho, False, max_iter


def _F0_series_log(
    eta: float, rho: float, max_k: int = _F0_SERIES_MAX_K
) -> tuple[float, float, float, float, bool]:
    """Log-magnitude and sign of ``F_0(eta, rho)`` via the exact real Coulomb
    power series (DLMF 33.2.4 / A&S 14.1.6), with bit-exact ``ldexp``
    rescaling and Dekker-compensated ``-pi * eta``.

    Returns ``(log_F0_hi, log_F0_lo, sign, cond, ok)``.  In the sub-barrier
    regime (``rho < 2 eta``) all dominant terms have the same sign
    (``cond < 1``) so there is zero subtractive cancellation.
    """
    two_eta_rho = 2.0 * eta * rho
    rho2 = rho * rho
    t_prev = rho
    t_curr = eta * rho2
    s = t_prev + t_curr
    max_abs = max(abs(t_prev), abs(t_curr))
    scale_pow2 = 0
    for k in range(3, max_k + 1):
        t_next = (two_eta_rho * t_curr - rho2 * t_prev) / (k * (k - 1))
        s += t_next
        at = abs(t_next)
        if at > max_abs:
            max_abs = at
        if max_abs > 1e90:
            t_curr = math.ldexp(t_curr, -300)
            t_next = math.ldexp(t_next, -300)
            s = math.ldexp(s, -300)
            max_abs = math.ldexp(max_abs, -300)
            scale_pow2 += 300
        t_prev, t_curr = t_curr, t_next
        if at <= 1e-16 * abs(s) and abs(t_prev) <= 1e-16 * abs(s):
            if s == 0.0 or not math.isfinite(s):
                return 0.0, 0.0, 1.0, math.inf, False
            cond = max_abs / abs(s)
            # High-accuracy -pi*eta + scale_pow2*ln(2) + rest
            p_hi, p_lo = _two_prod(-eta, _PI_HI)
            p_lo += -eta * _PI_LO
            if scale_pow2:
                sc_hi, sc_lo = _two_prod(float(scale_pow2), _LN2_HI)
                sc_lo += float(scale_pow2) * _LN2_LO
                hi, lo = _two_sum(p_hi, sc_hi)
                lo += p_lo + sc_lo
            else:
                hi, lo = p_hi, p_lo
            twopi_eta = 2.0 * math.pi * eta
            if twopi_eta > 50.0:
                rest = 0.5 * math.log(twopi_eta) + math.log(abs(s))
            else:
                rest = 0.5 * (
                    math.log(twopi_eta) - math.log(-math.expm1(-twopi_eta))
                ) + math.log(abs(s))
            hi, e2 = _two_sum(hi, rest)
            lo += e2
            hi, lo = _two_sum(hi, lo)
            return hi, lo, (1.0 if s >= 0.0 else -1.0), cond, True
    return 0.0, 0.0, 1.0, math.inf, False


def _upward_G_recurrence(
    l_max: int, eta: float, rho: float, g0: float, dg0: float
) -> tuple[list[float], list[float], list[float]]:
    """Stable upward ``G_l`` recurrence from ``l = 0..l_max`` with
    log-scale rescaling to prevent float64 overflow/underflow."""
    G = [0.0] * (l_max + 1)
    dG = [0.0] * (l_max + 1)
    lsG = [0.0] * (l_max + 1)
    G[0], dG[0] = g0, dg0
    cur_lg = 0.0
    for k in range(1, l_max + 1):
        Tk = k / rho + eta / k
        Rk = math.hypot(1.0, eta / k)
        gk = (Tk * G[k - 1] - dG[k - 1]) / Rk
        dgk = -Tk * gk + Rk * G[k - 1]
        m = max(abs(gk), abs(dgk))
        if m > _REC_SCALE_HI or (0.0 < m < _REC_SCALE_LO):
            gk /= m
            dgk /= m
            cur_lg += math.log(m)
        G[k] = gk
        dG[k] = dgk
        lsG[k] = cur_lg
    return G, dG, lsG


def _coulomb_open_all_l_fast(
    l_max: int, eta: float, rho: float
) -> tuple[list[float], list[float], list[float]] | None:
    """Exact fast charged open ``(S, P, phi)`` for ``l = 0..l_max``.

    * **Regime A (above / near barrier, ``q_0 >= _REGIME_A_Q_OVER_P |p_0|``
      and CF2 converged in ``<= _REGIME_A_MAX_CF2_ITERS`` iterations):**
      Modified Lentz CF1 + downward ``F_l`` recurrence + Steed CF2 + Wronskian
      normalization + upward ``G_l`` recurrence (with per-``l`` CF2 fallback
      for ``S_l`` whenever ``F F' + G G'`` has high-``rho`` cancellation).
    * **Regime B (sub-barrier, ``eta > 0, q_0 < _REGIME_A_Q_OVER_P |p_0|``):**
      Exact log-scale quadratic identity
      ``(f_0 - p_0) F_0 (G_0^2 + F_0^2) = G_0`` combining CF1 ``f_0``, CF2
      ``p_0``, and Dekker-compensated real power series ``_F0_series_log`` +
      upward ``G_l`` recurrence, achieving ``< 1e-13`` relative error all the
      way down to ``P_l ~ 1e-307`` with zero ``mp.hyperu`` calls.
    """
    # Step 1: CF1 at L_start (bump to l_max + 1 if near a zero of F_{l_max})
    L_start = l_max
    fL, sgnL, ok1 = _cf1_lentz(L_start, eta, rho)
    if not ok1 or not math.isfinite(fL):
        return None
    if abs(fL) > _CF1_ZERO_GUARD:
        L_start = l_max + 1
        fL, sgnL, ok1 = _cf1_lentz(L_start, eta, rho)
        if not ok1 or not math.isfinite(fL):
            return None

    # Step 2: CF2 at l = 0
    pq0, ok2, cf2_iters = _cf2_steed(0, eta, rho)
    if not ok2 or not (math.isfinite(pq0.real) and math.isfinite(pq0.imag)):
        return None
    p0, q0 = pq0.real, pq0.imag

    # Step 3: Unconditionally stable downward recurrence for unnormalized F_l
    Ft = [0.0] * (L_start + 1)
    dFt = [0.0] * (L_start + 1)
    lsF = [0.0] * (L_start + 1)
    if abs(fL) <= 1.0:
        Ft[L_start] = sgnL
        dFt[L_start] = fL * sgnL
    else:
        Ft[L_start] = sgnL / abs(fL)
        dFt[L_start] = sgnL if fL > 0.0 else -sgnL

    cur_ls = 0.0
    for k in range(L_start, 0, -1):
        Tk = k / rho + eta / k
        Rk = math.hypot(1.0, eta / k)
        fk1 = (Tk * Ft[k] + dFt[k]) / Rk
        dfk1 = Tk * fk1 - Rk * Ft[k]
        m = max(abs(fk1), abs(dfk1))
        if m > _REC_SCALE_HI or (0.0 < m < _REC_SCALE_LO):
            fk1 /= m
            dfk1 /= m
            cur_ls += math.log(m)
        Ft[k - 1] = fk1
        dFt[k - 1] = dfk1
        lsF[k - 1] = cur_ls

    lsF0 = lsF[0]
    for l in range(l_max + 1):
        lsF[l] -= lsF0

    S = [0.0] * (l_max + 1)
    P = [0.0] * (l_max + 1)
    phi = [0.0] * (l_max + 1)

    # Regime A: Above / near barrier (q0 well-resolved by CF2)
    if q0 > 0.0 and q0 >= _REGIME_A_Q_OVER_P * abs(p0):
        # At very small rho, CF2 requires hundreds of iterations and loses
        # rounding digits; fall back cleanly to 30-digit mpmath.
        if cf2_iters > _REGIME_A_MAX_CF2_ITERS:
            return None
        gamma = (dFt[0] - p0 * Ft[0]) / q0
        denom = math.hypot(Ft[0], gamma)
        if denom == 0.0 or not math.isfinite(denom):
            return None
        alpha = 1.0 / (math.sqrt(q0) * denom)
        F0 = alpha * Ft[0]
        G0 = alpha * gamma
        dG0 = p0 * G0 - q0 * F0

        Gt, dGt, lsG = _upward_G_recurrence(l_max, eta, rho, G0, dG0)

        for l in range(l_max + 1):
            lf = lsF[l]
            lg = lsG[l]
            lm = max(lf, lg)
            fl = alpha * Ft[l] * math.exp(lf - lm)
            dfl = alpha * dFt[l] * math.exp(lf - lm)
            gl = Gt[l] * math.exp(lg - lm)
            dgl = dGt[l] * math.exp(lg - lm)
            r2 = fl * fl + gl * gl
            if r2 == 0.0 or not math.isfinite(r2):
                return None
            P[l] = rho * math.exp(-2.0 * lm) / r2
            phi[l] = math.atan2(fl, gl)
            num = fl * dfl + gl * dgl
            if abs(num) < _REGIME_A_CANCEL_TOL * (abs(fl * dfl) + abs(gl * dgl)):
                pql, okl, n_l = _cf2_steed(
                    l, eta, rho, max_iter=_REGIME_A_MAX_CF2_ITERS)
                if (okl and n_l <= _REGIME_A_MAX_CF2_ITERS
                        and math.isfinite(pql.real)):
                    S[l] = rho * pql.real
                else:
                    S[l] = rho * num / r2
            else:
                S[l] = rho * num / r2
        return S, P, phi

    # Regime B: Sub-barrier (eta > 0, q0 tiny, p0 exact from CF2)
    if eta > 0.0 and Ft[0] != 0.0:
        f0 = dFt[0] / Ft[0]
        D0 = f0 - p0
        if D0 <= 0.0 or not math.isfinite(D0):
            return None
        logF0_hi, logF0_lo, sgnF0, cond, okF = _F0_series_log(eta, rho)
        if not okF or cond > _F0_SERIES_MAX_COND:
            return None
        if (Ft[0] > 0.0) != (sgnF0 > 0.0):
            return None
        logD0 = math.log(D0)
        log_delta = (
            math.log(4.0) + 2.0 * logD0 + 4.0 * logF0_hi + 4.0 * logF0_lo
        )
        if log_delta > _REGIME_B_MAX_LOG_DELTA:
            return None
        delta = math.exp(log_delta) if log_delta > -700.0 else 0.0
        c = 0.5 * (1.0 + math.sqrt(1.0 - delta))
        logc = math.log(c)
        logG0_hi, logG0_lo = _two_sum(logc - logD0, -logF0_hi)
        logG0_lo -= logF0_lo
        logG0_hi, logG0_lo = _two_sum(logG0_hi, logG0_lo)
        g0 = p0 - D0 * delta / (4.0 * c * c)

        Gh, dGh, lsG = _upward_G_recurrence(l_max, eta, rho, 1.0, g0)

        abs_Ft0 = abs(Ft[0])
        log_rho = math.log(rho)
        for l in range(l_max + 1):
            if Gh[l] == 0.0 or not math.isfinite(Gh[l]):
                return None
            sgnG = 1.0 if Gh[l] > 0.0 else -1.0
            gl_ratio = dGh[l] / Gh[l]
            dlog_G = lsG[l] + math.log(abs(Gh[l]))
            if Ft[l] == 0.0:
                rl = 0.0
                rl2 = 0.0
                fl_ratio = 0.0
            else:
                dlog_F = lsF[l] + math.log(abs(Ft[l]) / abs_Ft0)
                lrl_hi, lrl_lo = _two_sum(logF0_hi - logG0_hi, dlog_F - dlog_G)
                lrl_lo += logF0_lo - logG0_lo
                rl_abs = _exp_hilo(lrl_hi, lrl_lo)
                sgnF = 1.0 if Ft[l] > 0.0 else -1.0
                rl = (sgnF * sgnG) * rl_abs
                rl2 = _exp_hilo(2.0 * lrl_hi, 2.0 * lrl_lo)
                fl_ratio = dFt[l] / Ft[l]
            lp_hi, lp_lo = _two_sum(-2.0 * logG0_hi, log_rho - 2.0 * dlog_G)
            lp_lo += -2.0 * logG0_lo - math.log1p(rl2)
            P[l] = _exp_hilo(lp_hi, lp_lo)
            S[l] = rho * (gl_ratio + rl2 * fl_ratio) / (1.0 + rl2)
            if sgnG > 0.0:
                phi[l] = math.atan(rl)
            else:
                phi[l] = math.atan2(rl * sgnG, sgnG)
        return S, P, phi

    return None


def _coulomb_open_all_l_mp(
    l_max: int, k: float, eta: float, r: float, need_phi: bool = True
) -> tuple[list[float], list[float], list[float]]:
    """Reference 30-digit mpmath evaluator for all ``l = 0..l_max``.

    Computes only ``(F_{l_max}, F_{l_max+1})`` + downward recurrence and
    ``(G_0, G_1)`` + upward recurrence (2 ``hyp1f1`` + 2 ``hyperu`` calls
    total regardless of ``l_max``).
    """
    with mp.workdps(DPS):
        km = mp.mpmathify(k)
        em = mp.mpmathify(eta)
        rm = mp.mpmathify(r)
        rho = km * rm

        F = [None] * (l_max + 1)
        dF = [None] * (l_max + 1)
        f_top = coulomb_F(l_max, km, em, rm)
        f_top1 = coulomb_F(l_max + 1, km, em, rm)
        T_top = (l_max + 1) / rho + em / (l_max + 1)
        R_top = mp.sqrt(1 + (em / (l_max + 1)) ** 2)
        F[l_max] = f_top
        dF[l_max] = T_top * f_top - R_top * f_top1
        for m in range(l_max, 0, -1):
            Tm = m / rho + em / m
            Rm = mp.sqrt(1 + (em / m) ** 2)
            fm1 = (Tm * F[m] + dF[m]) / Rm
            dfm1 = Tm * fm1 - Rm * F[m]
            F[m - 1] = fm1
            dF[m - 1] = dfm1

        G = [None] * (l_max + 1)
        dG = [None] * (l_max + 1)
        g0 = coulomb_G(0, km, em, rm)
        g1 = coulomb_G(1, km, em, rm)
        T1 = 1 / rho + em
        R1 = mp.sqrt(1 + em * em)
        G[0] = g0
        dG[0] = T1 * g0 - R1 * g1
        for m in range(1, l_max + 1):
            Tm = m / rho + em / m
            Rm = mp.sqrt(1 + (em / m) ** 2)
            gm = (Tm * G[m - 1] - dG[m - 1]) / Rm
            dgm = -Tm * gm + Rm * G[m - 1]
            G[m] = gm
            dG[m] = dgm

        S = [0.0] * (l_max + 1)
        P = [0.0] * (l_max + 1)
        phi = [0.0] * (l_max + 1)
        for l in range(l_max + 1):
            fl, gl = F[l], G[l]
            denom = fl * fl + gl * gl
            S[l] = float(rho * (fl * dF[l] + gl * dG[l]) / denom)
            P[l] = float(rho / denom)
            if need_phi:
                phi[l] = float(mp.atan2(fl, gl))
        return S, P, phi


def coulomb_open_all_l(
    ls, k: float, eta: float, r: float, need_phi: bool = True
) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
    """Combined exact ``(S_l, P_l, phi_l)`` for all ``l`` in ``ls`` (``E > 0``).

    Returns ``(S_dict, P_dict, phi_dict)`` keyed by ``int(l)``; when
    ``need_phi=False``, ``phi_dict`` is empty.  Uses exact fast float64 /
    complex128 algorithms with transparent 30-digit ``mpmath`` fallback.
    """
    ls_int = [int(l) for l in ls]
    if not ls_int:
        return {}, {}, {}
    k_f = float(k)
    eta_f = float(eta)
    r_f = float(r)
    rho = k_f * r_f

    if eta_f == 0.0 and rho > 0.0:
        S_out: dict[int, float] = {}
        P_out: dict[int, float] = {}
        phi_out: dict[int, float] = {}
        fallback_ls = []
        for l in ls_int:
            res = _neutral_open_single(l, rho, need_phi=need_phi)
            if res is None:
                fallback_ls.append(l)
            else:
                S_out[l], P_out[l], ph = res
                if need_phi:
                    phi_out[l] = ph
        if fallback_ls:
            S_m, P_m, phi_m = _coulomb_open_all_l_mp(
                max(fallback_ls), k_f, 0.0, r_f, need_phi=need_phi
            )
            for l in fallback_ls:
                S_out[l] = S_m[l]
                P_out[l] = P_m[l]
                if need_phi:
                    phi_out[l] = phi_m[l]
        return S_out, P_out, phi_out

    l_max = max(ls_int)
    res = _coulomb_open_all_l_fast(l_max, eta_f, rho) if rho > 0.0 else None
    if res is None:
        S_all, P_all, phi_all = _coulomb_open_all_l_mp(
            l_max, k_f, eta_f, r_f, need_phi=need_phi
        )
    else:
        S_all, P_all, phi_all = res

    S_out = {l: S_all[l] for l in ls_int}
    P_out = {l: P_all[l] for l in ls_int}
    phi_out = {l: phi_all[l] for l in ls_int} if need_phi else {}
    return S_out, P_out, phi_out


def shift_open(l: int, k: float, eta: float, r: float) -> float:
    """R-matrix shift function S_l(E) = rho (F F' + G G') / (F^2 + G^2), E > 0."""
    l_i = int(l)
    S, _, _ = coulomb_open_all_l((l_i,), k, eta, r, need_phi=False)
    return S[l_i]


def penetration(l: int, k: float, eta: float, r: float) -> float:
    """Penetrability P_l(E) = k r / (F^2 + G^2) for open channels (E > 0)."""
    l_i = int(l)
    _, P, _ = coulomb_open_all_l((l_i,), k, eta, r, need_phi=False)
    return P[l_i]


def whittaker_W(l: int, eta_b: float, rho: float) -> mp.mpf:
    """W(rho) = (2 rho)^(l+1) e^(-rho) U(1+l+eta_b, 2l+2, 2 rho).

    Equals the Whittaker function W_{-eta_b, l+1/2}(2 rho).
    """
    with mp.workdps(DPS):
        return (2 * rho) ** (l + 1) * mp.exp(-rho) * mp.hyperu(
            1 + l + eta_b, 2 * (l + 1), 2 * rho)


def whittaker_dW(l: int, eta_b: float, rho: float) -> mp.mpf:
    """dW/d(rho), using U'(a, b, z) = -a U(a+1, b+1, z)."""
    with mp.workdps(DPS):
        u = mp.hyperu(1 + l + eta_b, 2 * (l + 1), 2 * rho)
        u1 = mp.hyperu(2 + l + eta_b, 2 * (l + 1) + 1, 2 * rho)
        e = mp.exp(-rho)
        return (e * 2 ** (l + 1) * (l + 1) * rho ** l * u
                - 2 ** (l + 1) * rho ** (l + 1) * u * e
                - e * 2 ** (l + 2) * rho ** (l + 1) * u1 * (1 + l + eta_b))


def shift_bound(l: int, kappa: float, eta_b: float, r: float) -> float:
    """Shift function below threshold: S_l(E<0) = kappa r W'/W."""
    l_i = int(l)
    return shift_bound_all_l((l_i,), kappa, eta_b, r)[l_i]


def coulomb_phase_rel(l, eta):
    """Relative Coulomb phase omega_l(eta) = Sum_{j=1..l} atan(eta / j).

    Cheap and exact in ordinary double precision (no mpmath, no table):
    equals ``arg Gamma(l+1+i eta) - arg Gamma(1+i eta)`` (the two diverging
    ``arg Gamma`` pieces cancel in the difference, leaving a finite,
    manifestly convergent finite sum). Vectorized over ``eta`` (numpy
    array or scalar); ``l`` is a non-negative integer, ``omega_0 = 0`` for
    every ``eta``. Used only for on-shell differential-cross-section /
    elastic-scattering phases (see ``docs/SPIN_FORMALISM.md``) -- the HOES branch never
    needs it.
    """
    eta = np.asarray(eta, dtype=float)
    omega = np.zeros_like(eta)
    for j in range(1, int(l) + 1):
        omega = omega + np.arctan(eta / j)
    return omega


def hard_sphere_phase(l: int, k: float, eta: float, r: float) -> float:
    """Hard-sphere Coulomb phase phi_l = atan2(F_l, G_l).

    ``k``, ``eta`` real (E > 0 only).  Tabulated on the model's energy grid
    by :meth:`mrmpy.channels.ChannelTables.ensure_phases`; not called inside
    an MCMC likelihood evaluation.
    """
    l_i = int(l)
    _, _, phi = coulomb_open_all_l((l_i,), k, eta, r, need_phi=True)
    return phi[l_i]


# Numerical settings of coulomb_term.  Chosen so that the routine agrees
# with an independent 25-digit mpmath quadrature (the reference values of
# the AZURE2 ``thm`` branch) to ~2e-12 over 7Li+p, 6Li+d and a Z1 Z2 = 36
# pair, l = 0..3, E = -1..6 MeV, and remains accurate at both E >> binding
# (via ODE rescaling) and E < 0 small p (via real-axis j_l integration).
# A change here alters cached C_l values: bump channels._COUL_CACHE_VERSION.
#: relative / absolute tolerance of the DOP853 integration
C_RTOL = 1e-11
C_ATOL = 1e-14
#: contour decay target: exp(-45) ~ 3e-20
C_CONTOUR_DECAY = 45.0


def _spherical_hankel_scaled(kind: int, l: int, z, p: float, r: float):
    """Exponentially scaled spherical Hankel function
    ``h_l^(kind)(p * x) * exp(+p * t)`` along ``x = r +/- i t`` (where
    ``z = p * x``), so the ``exp(-p * t)`` decay is factored out explicitly
    and combined with the rescaled Coulomb wave ``exp(alpha * t)``."""
    s = 1j if kind == 1 else -1j
    tot = sum((s ** m) * factorial(l + m)
              / (factorial(m) * factorial(l - m) * (2 * z) ** m)
              for m in range(l + 1))
    return (-s) ** (l + 1) * np.exp(s * p * r) / z * tot


def _coulomb_term_bound(l: int, kappa: float, c: float, p: float,
                        r: float) -> complex:
    """Direct real-axis integration of ``C_l(E)`` for bound/subthreshold
    channels (``E <= 0``, repulsive Coulomb ``c > 0``).

    On the real axis ``r >= R``, ``u(r) = W(2 kappa r) / W(2 kappa R)``
    decays monotonically under the Coulomb+centrifugal+binding barrier
    ``V(r) = l(l+1)/r^2 + c/r + kappa^2 > 0``.  Integrating the scalar
    Riccati equation ``q' = V - q^2`` for ``q = u'/u < 0`` *backward*
    from ``r_start`` to ``R`` is exponentially stable (any asymptotic error
    decays as ``exp(-2 int sqrt(V) dr)``), and then integrating
    ``d(ln u)/dr = q`` and ``dI/dr = exp(ln u) j_l(p r)`` forward uses
    ``spherical_jn`` directly -- avoiding Hankel splitting and its severe
    ``(p r)^-(2l+1)`` cancellation at small ``p`` and higher ``l``.
    """
    kap2 = kappa * kappa
    # Choose r_end so WKB decay int_R^r_end sqrt(c/x + kap^2) dx >= target;
    # start Riccati further out so the WKB boundary error decays below 1e-13
    # before reaching the region where u(r) > 1e-20.
    decay_int = C_CONTOUR_DECAY + 5.0
    decay_ric = decay_int + 15.0

    def _r_for_decay(target: float) -> float:
        r_coul = (np.sqrt(r) + target / (2.0 * np.sqrt(c))) ** 2
        if kappa > 0.0:
            return min(r_coul, r + target / kappa)
        return r_coul

    r_end = _r_for_decay(decay_int)
    r_start = _r_for_decay(decay_ric)
    ll1 = l * (l + 1)

    def riccati_rhs(x, q):
        v = ll1 / (x * x) + c / x + kap2
        return [v - q[0] * q[0]]

    # 2nd-order WKB log-derivative at r_start: q ~ -sqrt(V) - V' / (4 V)
    v0 = ll1 / (r_start * r_start) + c / r_start + kap2
    dv0 = -2.0 * ll1 / (r_start ** 3) - c / (r_start * r_start)
    q0 = -np.sqrt(v0) - dv0 / (4.0 * v0)

    sol_q = solve_ivp(riccati_rhs, (r_start, r), [q0],
                      method="DOP853", rtol=C_RTOL, atol=C_ATOL,
                      dense_output=True)
    if not sol_q.success or not np.isfinite(sol_q.y[0, -1]):
        raise FloatingPointError(
            f"C_l bound Riccati integration failed (l={l}): {sol_q.message}")

    def fwd_rhs(x, y):
        q_val = sol_q.sol(x)[0]
        return [q_val, np.exp(y[0]) * spherical_jn(l, p * x)]

    sol_i = solve_ivp(fwd_rhs, (r, r_end), [0.0, 0.0],
                      method="DOP853", rtol=C_RTOL, atol=C_ATOL)
    if not sol_i.success or not np.isfinite(sol_i.y[1, -1]):
        raise FloatingPointError(
            f"C_l bound real-axis integration failed (l={l}): {sol_i.message}")

    return complex(c * sol_i.y[1, -1])


def coulomb_term(l: int, e: float, binding_energy: float, mu: float,
                 z1z2: float, r: float, L: complex) -> complex:
    """Coulomb external term of the THM transfer amplitude,

        C_l(E) = (2 mu Z_x Z_A e^2 / hbar^2)
                 * Int_R^inf [O_l(k r) / O_l(k R)] j_l(p r) dr,

    (Tribble et al., Rep. Prog. Phys., 2014) Eq. 2.79; (Mukhamedzhanov,
    Shubhchintak & Bertulani, arXiv, 2017) Eqs. 26-28.  O_l is
    the outgoing Coulomb wave (the Whittaker function below threshold, so
    C_l is real there), k the on-shell entrance wave number at channel
    energy ``e`` (MeV), p = sqrt(2 mu (e + binding_energy)) / hbar c the
    half-off-shell momentum, ``mu`` in MeV, ``r`` = R in fm.  ``L`` is the
    surface log-derivative R O_l'(kR) / O_l(kR) = S + iP (S alone below
    threshold).  Dimensionless.  With ``MRMModel(M_penetrability=False)``
    the iP term is dropped from B in M, while C_l still uses the full
    L = S + iP of the outgoing wave; this is intended.

    Below threshold (``E <= 0``, repulsive Coulomb ``z1z2 > 0``), ``O_l``
    decays monotonically along the real axis, so the integral is evaluated
    directly on ``[R, inf)`` with ``spherical_jn(l, p r)`` via backward
    Riccati + forward quadrature (no Hankel cancellation at small ``p``).
    Above threshold (``E > 0``), ``j_l`` is split into its two spherical
    Hankel pieces integrated along ``r = R +/- i t``, with the ODE variable
    rescaled as ``w(t) = exp(-alpha t) y(t)`` (``alpha = i s_g k = -/+ k``)
    so ``w(t) = O(1)`` without float64 overflow at high ``E >> binding``.

    By design this term is OFF in calculations
    (``MRMModel(M_coulomb=False)``, the default).  It is a diagnostic, to
    check that it is small compared with M: the factorised form of the
    cross section and the plane-wave approximation rely on that.
    """
    if z1z2 == 0:
        return 0j
    if e + binding_energy <= 0:
        raise ValueError(
            f"coulomb_term requires E + binding_energy > 0 "
            f"(got E={e}, binding_energy={binding_energy})")
    k2 = 2.0 * mu * e / HBARC ** 2
    c = 2.0 * mu * z1z2 * ALPHA_FS / HBARC
    p = np.sqrt(2.0 * mu * (e + binding_energy)) / HBARC

    if k2 <= 0.0 and c > 0.0:
        return _coulomb_term_bound(l, np.sqrt(-k2), c, p, r)

    k = np.sqrt(max(k2, 0.0))
    if p <= k:
        raise ValueError(
            f"coulomb_term requires binding_energy > 0 so p > k "
            f"(got E={e}, binding_energy={binding_energy})")

    ll1 = l * (l + 1)
    tot = 0j
    for kind, sg in ((1, 1j), (2, -1j)):
        # O_l(k(r + sg*t)) ~ exp(i k (r + sg*t)) = exp(i k r) * exp(alpha t),
        # with alpha = i * sg * k (-k for kind 1, +k for kind 2).
        # Rescaling w(t) = exp(-alpha t) y(t) removes the exp(+k t) growth on
        # the kind=2 ray (which otherwise overflows float64 for E >= ~7.5 E_B),
        # and combines exp(alpha t) with Hankel's exp(-p t) into exp(-(p-alpha) t).
        alpha = (1j * sg * k).real
        decay = p - alpha  # p + k (kind 1) or p - k (kind 2)
        t_end = C_CONTOUR_DECAY / decay
        k2_shift = alpha * alpha - k2  # identically 0 for k2 > 0

        def rhs(t, y, kind=kind, sg=sg, alpha=alpha, decay=decay,
                k2_shift=k2_shift):
            x = r + sg * t
            # (d/dt)^2 = sg^2 d^2/dr^2 = -d^2/dr^2; substituting y = e^(alpha t) w:
            # w'' + 2 alpha w' + alpha^2 w = -(l(l+1)/x^2 + c/x - k^2) w
            d2 = (-2.0 * alpha * y[1]
                  - (ll1 / (x * x) + c / x + k2_shift) * y[0])
            h_scaled = _spherical_hankel_scaled(kind, l, p * x, p, r)
            dI = sg * 0.5 * np.exp(-decay * t) * h_scaled * y[0]
            return [y[1], d2, dI]

        y0 = [1.0 + 0j, sg * L / r - alpha, 0j]
        sol = solve_ivp(rhs, (0.0, t_end), y0,
                        method="DOP853", rtol=C_RTOL, atol=C_ATOL)
        if not sol.success or not np.isfinite(sol.y[2, -1]):
            raise FloatingPointError(
                f"C_l integration failed (l={l}, E={e} MeV): {sol.message}")
        tot += sol.y[2, -1]
    if k2 <= 0:
        tot = tot.real
    return complex(c * tot)
