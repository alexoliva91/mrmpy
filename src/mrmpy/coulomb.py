"""Coulomb wave functions, penetrabilities and shift functions.

Scalar, arbitrary-precision (mpmath) implementations following exactly the
expressions used in the reference Mathematica notebook:

* ``F_l`` and ``G_l`` are computed from their confluent-hypergeometric
  representations (1F1 / Tricomi U).  The expressions accept a *complex*
  wave number, which is how the notebook analytically continues the
  penetrability below the channel threshold (k -> i kappa).
* Below threshold the shift function is computed from the Whittaker
  function W(kappa r) (here written with Tricomi U).
* Like the notebook, a small epsilon (1e-7) is added to the second
  parameter of 1F1/U in F and G to keep the comparison with the reference
  calculation faithful.

These functions are *slow* (mpmath).  They are only used to precompute
tables on a fixed energy grid (see :mod:`mrmpy.channels`); nothing here is
called inside an MCMC likelihood evaluation.
"""

from __future__ import annotations

import mpmath as mp

#: decimal digits used for the internal mpmath computations
DPS = 30

# NOTE: DPS is part of the on-disk table cache key
# (channels.ChannelTables._cache_key), but nothing else in this module is.
# Any other numerical change here (_EPS_B, the hypergeometric expressions,
# the recurrences) must be accompanied by a bump of _CACHE_VERSION in
# channels.py, or stale cached tables will be served silently.
_EPS_B = 1e-7  # epsilon added to the 2(l+1) parameter, as in the notebook


def _b_param(l: int):
    return 2 * (l + 1) + _EPS_B


def coulomb_F(l: int, k, eta, r) -> mp.mpf:
    """Regular Coulomb function F_l(eta, k r).

    ``k`` (and consequently ``eta``) may be complex: for E < 0 the
    principal branch k = i*kappa reproduces the analytic continuation
    performed by Mathematica in the notebook (Re[...] of the 1F1
    representation).
    """
    with mp.workdps(DPS):
        k = mp.mpmathify(k)
        eta = mp.mpmathify(eta)
        pref = mp.exp(-mp.pi * eta / 2 - 1j * k * r)
        val = (
            pref
            * abs(mp.gamma(1 + l + 1j * eta))
            / (2 * mp.gamma(2 * (l + 1)))
            * (2 * k * r) ** (l + 1)
            * mp.hyp1f1(1 + l - 1j * eta, _b_param(l), 2j * k * r)
        )
        return mp.re(val)


def coulomb_G(l: int, k, eta, r) -> mp.mpf:
    """Irregular Coulomb function G_l(eta, k r); complex ``k`` allowed."""
    with mp.workdps(DPS):
        k = mp.mpmathify(k)
        eta = mp.mpmathify(eta)
        pref = mp.exp(mp.pi * eta / 2 - 1j * k * r)
        val = (
            pref
            * mp.gamma(1 + l - 1j * eta)
            / abs(mp.gamma(1 + l + 1j * eta))
            * (-2 * k * r) ** (l + 1)
            * mp.hyperu(1 + l - 1j * eta, _b_param(l), 2j * k * r)
        )
        return mp.im(val)


def _dF(l, k, eta, r):
    """dF_l/d(rho) via the standard recurrence (rho = k r)."""
    f_l = coulomb_F(l, k, eta, r)
    f_l1 = coulomb_F(l + 1, k, eta, r)
    rho = k * r
    return (((l + 1) ** 2 / rho + eta) * f_l
            - mp.sqrt((l + 1) ** 2 + eta ** 2) * f_l1) / (l + 1)


def _dG(l, k, eta, r):
    g_l = coulomb_G(l, k, eta, r)
    g_l1 = coulomb_G(l + 1, k, eta, r)
    rho = k * r
    return (((l + 1) ** 2 / rho + eta) * g_l
            - mp.sqrt((l + 1) ** 2 + eta ** 2) * g_l1) / (l + 1)


def shift_open(l: int, k: float, eta: float, r: float) -> float:
    """R-matrix shift function S_l(E) = rho (F F' + G G') / (F^2 + G^2), E > 0."""
    with mp.workdps(DPS):
        f = coulomb_F(l, k, eta, r)
        g = coulomb_G(l, k, eta, r)
        df = _dF(l, k, eta, r)
        dg = _dG(l, k, eta, r)
        return float(k * r * (f * df + g * dg) / (f * f + g * g))


def penetration(l: int, k, eta, r) -> complex:
    """Penetrability P_l(E) = k r / (F^2 + G^2).

    For E > 0 (real ``k``) this is the usual real penetrability.  For
    E < 0 pass ``k = i kappa``: F and G are then the analytically
    continued (real) values and P comes out purely imaginary -- this is
    exactly what the Mathematica notebook does and it makes the
    ``S - B + i P`` combination real below threshold.
    """
    with mp.workdps(DPS):
        f = coulomb_F(l, k, eta, r)
        g = coulomb_G(l, k, eta, r)
        return complex(k * r / (f * f + g * g))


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
    with mp.workdps(DPS):
        rho = kappa * r
        return float(kappa * r * whittaker_dW(l, eta_b, rho)
                     / whittaker_W(l, eta_b, rho))
