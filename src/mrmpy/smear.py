"""Gaussian energy-resolution smearing.

The model cross section is computed on a fixed energy grid; the smeared
value at an arbitrary energy ``ee`` is the integral of the piecewise-linear
interpolant of the grid values against a Gaussian of width ``sigma``
centred at ``ee``.  The integral of (a + b x) * Normal(ee, sigma) over a
segment has a closed form in terms of the normal CDF/PDF, so the smearing
is exact (it reproduces a high-working-precision numerical integration of
the linear interpolant) and fully vectorised.
"""

from __future__ import annotations

import numpy as np
from scipy.special import erfcx, ndtr

_GL8_X, _GL8_W = np.polynomial.legendre.leggauss(8)
_GL8_U = 0.5 * (_GL8_X + 1.0)
_GL8_WU = 0.5 * _GL8_W
_INV_SQRT2PI = 1.0 / np.sqrt(2.0 * np.pi)
_SQRT2 = np.sqrt(2.0)
_GL8_W0 = _GL8_WU * (1.0 - _GL8_U) * _INV_SQRT2PI
_GL8_W1 = _GL8_WU * _GL8_U * _INV_SQRT2PI
_LOG_HALF = -np.log(2.0)

# Asymptotic expansion coefficients for the scaled tail moments (x >= 16):
#   g(x) = (1/sqrt(2*pi)) * int_0^inf exp(-x*u - u^2/2) du
#        = (1/(sqrt(2*pi)*x))   * sum_{n=0}^{10} (-1)^n (2n-1)!! / x^{2n}
#   h(x) = (1/sqrt(2*pi)) * int_0^inf u * exp(-x*u - u^2/2) du
#        = (1/(sqrt(2*pi)*x^2)) * sum_{n=0}^{10} (-1)^n (2n+1)!! / x^{2n}
# Accurate to < 2.7e-15 relative error for all x >= 16.
_ASYMP_CG: tuple[float, ...]
_ASYMP_CH: tuple[float, ...]
_cg_list: list[float] = []
_ch_list: list[float] = []
_df = 1.0
for _n in range(11):
    if _n > 0:
        _df *= 2 * _n - 1
    _sign = -1.0 if (_n % 2) else 1.0
    _cg_list.append(_sign * _df)
    _ch_list.append(_sign * _df * (2 * _n + 1))
_ASYMP_CG = tuple(_cg_list)
_ASYMP_CH = tuple(_ch_list)
del _cg_list, _ch_list, _df, _n, _sign

#: ``_log_seg_weights`` regime thresholds: segments with exponent span / width
#: below ``_LOG_SMALL_ARG_CUTOFF`` use 8-point Gauss-Legendre quadrature (zero
#: subtractive cancellation); one-sided segments with
#: ``a >= _LOG_FAR_TAIL_CUTOFF`` use the 11-term asymptotic tail expansion
#: :func:`_gh_asymp` (< 2.7e-15 relative error).
_LOG_SMALL_ARG_CUTOFF = 1.0
_LOG_FAR_TAIL_CUTOFF = 16.0

# Block size and exact pruning margins (e^{-50} ~ 1.9e-22 << float64 eps)
# for provably exact block-pruned log-space S-factor smearing.  Using the
# same node-block size in cached and uncached paths guarantees bit-for-bit
# agreement (``np.array_equal``) between cached and uncached evaluations.
_LOG_BLOCK_SIZE = 32
_LOG_PRUNE_MARGIN = 50.0
_LOG_PRUNE_MARGIN_SIGNED = 60.0


def _validate_sigma_limits(x: np.ndarray, sigma: float, limits) -> tuple[float, float]:
    """Validate ``sigma > 0`` and ``limits`` (defaulting to ``(x[0], x[-1])``)."""
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    if limits is None:
        return float(x[0]), float(x[-1])
    lo, hi = float(limits[0]), float(limits[1])
    if hi <= lo:
        raise ValueError(f"limits ({lo}, {hi}): require lo < hi")
    return lo, hi


def _nodes(x, y, lo, hi, extrapolate):
    """The (x, y) node arrays ``smear_gaussian`` integrates the
    piecewise-linear interpolant over: ``x`` extended to ``[lo, hi]``
    (linearly, iff ``extrapolate``) and then clipped to it.  ``xn`` (the
    node x-positions) never actually depends on ``y`` -- only the
    inserted edge/clip *values* do -- which is what lets
    :func:`smear_geometry` below precompute everything except ``yn``."""
    nodes_x = [x]
    nodes_y = [y]
    if lo < x[0]:
        if extrapolate:
            slope = (y[1] - y[0]) / (x[1] - x[0])
            y_lo = y[0] + slope * (lo - x[0])
        else:
            y_lo = y[0]
        nodes_x.insert(0, [lo])
        nodes_y.insert(0, [y_lo])
    if hi > x[-1]:
        if extrapolate:
            slope = (y[-1] - y[-2]) / (x[-1] - x[-2])
            y_hi = y[-1] + slope * (hi - x[-1])
        else:
            y_hi = y[-1]
        nodes_x.append([hi])
        nodes_y.append([y_hi])
    xn = np.concatenate(nodes_x)
    yn = np.concatenate(nodes_y)
    # clip to [lo, hi] in case the limits fall inside the grid
    keep = (xn >= lo) & (xn <= hi)
    if not keep.all():
        xk = xn[keep]
        yk = yn[keep]
        if xk.size == 0 or lo < xk[0]:   # empty: window inside one cell
            xk = np.concatenate([[lo], xk])
            yk = np.concatenate([[np.interp(lo, xn, yn)], yk])
        if hi > xk[-1]:
            xk = np.concatenate([xk, [hi]])
            yk = np.concatenate([yk, [np.interp(hi, xn, yn)]])
        xn, yn = xk, yk
    return xn, yn


def smear_geometry(x_grid, x_out, sigma, limits=None, extrapolate=False):
    """The ``y``-independent part of :func:`smear_gaussian`: the node
    x-positions and the ``(n_out, n_nodes)`` CDF/PDF-difference blocks,
    all of which depend only on ``(x_grid, x_out, sigma, limits,
    extrapolate)``.  Pass the result to :func:`smear_apply` (once per
    distinct ``y_grid``) to finish the convolution -- worthwhile when the
    same geometry is reused across many calls with a fixed ``x_out``
    (e.g. a dataset whose ``de`` is not fittable)."""
    x = np.asarray(x_grid, dtype=float)
    ee = np.atleast_1d(np.asarray(x_out, dtype=float))
    lo, hi = _validate_sigma_limits(x, sigma, limits)

    xn, _ = _nodes(x, np.zeros_like(x), lo, hi, extrapolate)

    # standardised node positions for each output energy: (n_out, n_nodes)
    t = (xn[None, :] - ee[:, None]) / sigma
    cdf_neg = ndtr(t)
    cdf_pos = ndtr(-t)
    right = (t[:, :-1] + t[:, 1:]) > 0.0
    dcdf = np.where(right,
                    cdf_pos[:, :-1] - cdf_pos[:, 1:],
                    cdf_neg[:, 1:] - cdf_neg[:, :-1])
    pdf = np.exp(-0.5 * t * t) * _INV_SQRT2PI
    dpdf = np.diff(pdf, axis=1)

    # Centered piecewise-linear integral: on [xn[i], xn[i+1]],
    # y(x) = yn[i] + b[i] * (x - xn[i]) integrates to
    # yn[i] * dPhi + b[i] * ((ee - xn[i]) * dPhi - sigma * dphi),
    # eliminating catastrophic cancellation in a_i = yn[i] - b[i] * xn[i]
    # when |xn[i]| >> sigma.
    return dict(x=x, xn=xn, lo=lo, hi=hi, extrapolate=extrapolate,
                dcdf=dcdf,
                C2=(ee[:, None] - xn[None, :-1]) * dcdf - sigma * dpdf,
                scalar_out=not np.ndim(x_out))


def smear_apply(geom, y_grid):
    """Finish the convolution :func:`smear_geometry` started, for a
    particular ``y_grid`` -- the O(n_nodes) part of ``smear_gaussian``
    that actually depends on the curve being smeared."""
    y = np.asarray(y_grid, dtype=float)
    xn, yn = _nodes(geom["x"], y, geom["lo"], geom["hi"], geom["extrapolate"])

    # segment slopes: y(x) = yn[i] + b[i] * (x - xn[i]) on [xn[i], xn[i+1]]
    b = np.diff(yn) / np.diff(xn)

    out = geom["dcdf"] @ yn[:-1] + geom["C2"] @ b
    return out if not geom["scalar_out"] else float(out[0])


def smear_gaussian(x_grid, y_grid, x_out, sigma,
                   limits=None, extrapolate=False):
    """Convolve the piecewise-linear interpolant of (x_grid, y_grid) with a
    Gaussian of standard deviation ``sigma``, evaluated at ``x_out``.

    ``sigma`` is a single scalar for the whole curve: there is no
    support for an energy-dependent resolution sigma(E), which is what
    real spectrometer resolutions usually are.  A dataset whose
    resolution varies piecewise with energy should instead declare
    ``DataSet``/``PredictionSpec.sigma_res`` as a list of ``{'window':
    (lo, hi), 'sigma': s}`` entries (see ``spec.DataSet``'s docstring) --
    ``FitSpec`` sums one ``smear_gaussian`` call per window, exact for
    piecewise-constant sigma(E'), avoiding the ~20% seam a query-axis
    dataset split can put on a resonance straddling the split.

    Parameters
    ----------
    limits : (lo, hi), optional
        Integration limits.  Defaults to the grid extent.
    extrapolate : bool
        If True and the limits exceed the grid, the interpolant is
        extended linearly using the slope of the edge segments (this is
        what a standard first-order interpolating function
        does); otherwise the edge value is held flat beyond the grid.
    """
    geom = smear_geometry(x_grid, x_out, sigma, limits=limits,
                          extrapolate=extrapolate)
    return smear_apply(geom, y_grid)


# ---------------------------------------------------------------------------
# Log-space piecewise-linear Gaussian convolution for direct S-factor
# ---------------------------------------------------------------------------
def _gh_asymp(x: np.ndarray):
    """Scaled far-tail Gaussian moments ``(g(x), h(x))`` for ``x >= 16``:

        g(x) = (1 / sqrt(2*pi)) * int_0^inf exp(-x*u - u^2/2) du
        h(x) = (1 / sqrt(2*pi)) * int_0^inf u * exp(-x*u - u^2/2) du

    Evaluated via an 11-term Horner asymptotic series in ``1 / x^2``, exact to
    ``< 2.7e-15`` relative error for all ``x >= 16`` with zero underflow,
    overflow, or ``erfcx``/quadrature calls.
    """
    inv_x = 1.0 / x
    z = inv_x * inv_x
    pg = np.full_like(z, _ASYMP_CG[10])
    ph = np.full_like(z, _ASYMP_CH[10])
    for n in range(9, -1, -1):
        pg *= z
        pg += _ASYMP_CG[n]
        ph *= z
        ph += _ASYMP_CH[n]
    pg *= _INV_SQRT2PI * inv_x
    ph *= _INV_SQRT2PI * z
    return pg, ph


def _log_seg_weights(t0: np.ndarray, t1: np.ndarray):
    """Natural logs ``(log_w0, log_w1)`` of the barycentric Gaussian
    convolution weights on each standardised segment ``[t0, t1]`` (``t1 > t0``):

        int_{t0}^{t1} [(t1 - t)/(t1 - t0)] * phi(t) dt = w0 > 0
        int_{t0}^{t1} [(t - t0)/(t1 - t0)] * phi(t) dt = w1 > 0

    so that ``w0 * y_i + w1 * y_{i+1}`` equals the exact centered
    piecewise-linear integral ``y_i * dPhi + b_i * ((E - x_i) * dPhi - sigma * dphi)``.
    Factoring out ``exp(-a^2/2)`` keeps the log-weights finite and exact to
    machine precision even far into the Gaussian tail (``|t| >> 38``), where
    direct ``ndtr``/``exp`` underflow ``float64``.  Zero-width segments
    (``t1 <= t0``) and semi-infinite segments (``t0 = -inf`` or ``t1 = +inf``)
    are handled analytically with zero warnings and zero ``NaN``s.
    """
    t0 = np.asarray(t0, dtype=float)
    t1 = np.asarray(t1, dtype=float)
    lw0 = np.full_like(t0, -np.inf)
    lw1 = np.full_like(t0, -np.inf)

    m_strad = (t0 < 0.0) & (t1 > 0.0)
    m_right = (t0 >= 0.0) & (t1 > t0)
    m_left = (t1 <= 0.0) & (t1 > t0)
    m_one = m_right | m_left

    def _one_side(a: np.ndarray, b: np.ndarray):
        inf_b = np.isinf(b)
        has_inf = bool(np.any(inf_b))
        if has_inf:
            out0 = np.full_like(a, -np.inf)
            out1 = np.full_like(a, -np.inf)
            # Semi-infinite [a, +inf) with finite a >= 0:
            # w0 = int_a^inf phi(t) dt = exp(-a^2/2) * 0.5 * erfcx(a/sqrt(2)),
            # w1 = lim_{b->inf} (1/(b-a)) int_a^b (t-a) phi(t) dt = 0.
            ai = a[inf_b]
            g_inf = 0.5 * erfcx(ai / _SQRT2)
            pos = g_inf > 0.0
            if np.any(pos):
                res = np.full_like(ai, -np.inf)
                ap = ai[pos]
                with np.errstate(over="ignore"):
                    res[pos] = -0.5 * ap * ap + np.log(g_inf[pos])
                out0[inf_b] = res
            fin = ~inf_b
            if not np.any(fin):
                return out0, out1
            af_all, bf_all = a[fin], b[fin]
        else:
            af_all, bf_all = a, b

        d = bf_all - af_all
        with np.errstate(over="ignore"):
            arg = 0.5 * d * (af_all + bf_all)
        small = arg < _LOG_SMALL_ARG_CUTOFF
        far = (~small) & (af_all >= _LOG_FAR_TAIL_CUTOFF)
        mid = (~small) & (~far)
        s0 = np.empty_like(af_all)
        s1 = np.empty_like(af_all)

        if np.any(small):
            as_, ds_ = af_all[small], d[small]
            u = ds_[:, None] * _GL8_U
            f = np.exp(-as_[:, None] * u - 0.5 * u * u)
            s0[small] = ds_ * (f @ _GL8_W0)
            s1[small] = ds_ * (f @ _GL8_W1)
        if np.any(mid):
            ab, bb, db, argb = af_all[mid], bf_all[mid], d[mid], arg[mid]
            g0 = 0.5 * erfcx(ab / _SQRT2)
            g1 = 0.5 * erfcx(bb / _SQRT2)
            r = np.exp(-argb)
            D = g0 - r * g1
            c1r_d = (_INV_SQRT2PI * (1.0 - r)) / db
            s0[mid] = (bb / db) * D - c1r_d
            s1[mid] = (-ab / db) * D + c1r_d
        if np.any(far):
            af, bf, df, argf = af_all[far], bf_all[far], d[far], arg[far]
            ga, ha = _gh_asymp(af)
            gb, hb = _gh_asymp(bf)
            r = np.exp(-argf)
            hd = (ha - r * hb) / df
            s0[far] = ga - hd
            s1[far] = hd - r * gb

        with np.errstate(over="ignore"):
            shift = -0.5 * af_all * af_all
        p0 = s0 > 0.0
        if np.all(p0):
            l0 = shift + np.log(s0)
        else:
            l0 = np.full_like(s0, -np.inf)
            if np.any(p0):
                l0[p0] = shift[p0] + np.log(s0[p0])
        p1 = s1 > 0.0
        if np.all(p1):
            l1 = shift + np.log(s1)
        else:
            l1 = np.full_like(s1, -np.inf)
            if np.any(p1):
                l1[p1] = shift[p1] + np.log(s1[p1])

        if has_inf:
            out0[fin] = l0
            out1[fin] = l1
            return out0, out1
        return l0, l1

    if np.any(m_one):
        is_left = m_left[m_one]
        a_one = np.where(is_left, -t1[m_one], t0[m_one])
        b_one = np.where(is_left, -t0[m_one], t1[m_one])
        la, lb = _one_side(a_one, b_one)
        lw0[m_one] = np.where(is_left, lb, la)
        lw1[m_one] = np.where(is_left, la, lb)

    if np.any(m_strad):
        a, b = t0[m_strad], t1[m_strad]
        out0 = np.full_like(a, -np.inf)
        out1 = np.full_like(a, -np.inf)
        inf_a = np.isinf(a)
        inf_b = np.isinf(b)
        both_inf = inf_a & inf_b
        only_a = inf_a & (~inf_b)
        only_b = (~inf_a) & inf_b
        fin = (~inf_a) & (~inf_b)
        if np.any(both_inf):
            out0[both_inf] = _LOG_HALF
            out1[both_inf] = _LOG_HALF
        if np.any(only_a):
            out1[only_a] = np.log(ndtr(b[only_a]))
        if np.any(only_b):
            out0[only_b] = np.log(ndtr(-a[only_b]))
        if np.any(fin):
            af, bf = a[fin], b[fin]
            with np.errstate(over="ignore"):
                df = bf - af
            small = df < _LOG_SMALL_ARG_CUTOFF
            w0 = np.empty_like(af)
            w1 = np.empty_like(af)
            if np.any(small):
                as_, ds_ = af[small], df[small]
                t_q = as_[:, None] + ds_[:, None] * _GL8_U
                f = np.exp(-0.5 * t_q * t_q)
                w0[small] = ds_ * (f @ _GL8_W0)
                w1[small] = ds_ * (f @ _GL8_W1)
            if np.any(~small):
                ab, bb, db = af[~small], bf[~small], df[~small]
                dPhi = ndtr(bb) - ndtr(ab)
                with np.errstate(over="ignore"):
                    dphi = (np.exp(-0.5 * bb * bb)
                            - np.exp(-0.5 * ab * ab)) * _INV_SQRT2PI
                ovf = np.isinf(db)
                if np.any(ovf):
                    w0_b = np.empty_like(ab)
                    w1_b = np.empty_like(ab)
                    ab_s = 0.5 * ab[ovf]
                    bb_s = 0.5 * bb[ovf]
                    db_s = bb_s - ab_s
                    w0_b[ovf] = (bb_s / db_s) * dPhi[ovf]
                    w1_b[ovf] = (-ab_s / db_s) * dPhi[ovf]
                    no = ~ovf
                    if np.any(no):
                        dphi_d = dphi[no] / db[no]
                        w0_b[no] = (bb[no] / db[no]) * dPhi[no] + dphi_d
                        w1_b[no] = (-ab[no] / db[no]) * dPhi[no] - dphi_d
                    w0[~small] = w0_b
                    w1[~small] = w1_b
                else:
                    dphi_d = dphi / db
                    w0[~small] = (bb / db) * dPhi + dphi_d
                    w1[~small] = (-ab / db) * dPhi - dphi_d
            l0 = np.full_like(w0, -np.inf)
            l1 = np.full_like(w1, -np.inf)
            p0 = w0 > 0.0
            p1 = w1 > 0.0
            if np.any(p0):
                l0[p0] = np.log(w0[p0])
            if np.any(p1):
                l1[p1] = np.log(w1[p1])
            out0[fin] = l0
            out1[fin] = l1
        lw0[m_strad] = out0
        lw1[m_strad] = out1
    return lw0, lw1


def _log_linear_comb(c0: float, ly0: float, c1: float, ly1: float):
    """``(log_abs, sign)`` of ``c0 * exp(ly0) + c1 * exp(ly1)`` in log space."""
    if np.isnan(ly0) or np.isnan(ly1):
        return np.nan, np.nan
    a0 = ly0 if c0 != 0.0 else -np.inf
    a1 = ly1 if c1 != 0.0 else -np.inf
    if np.isposinf(a0) or np.isposinf(a1):
        if np.isposinf(a0) and np.isposinf(a1):
            if np.sign(c0) != np.sign(c1):
                return np.nan, np.nan
            return np.inf, float(np.sign(c0))
        return np.inf, float(np.sign(c0) if np.isposinf(a0) else np.sign(c1))
    m = max(a0, a1)
    if m == -np.inf:
        return -np.inf, 0.0
    v0 = c0 * np.exp(a0 - m) if np.isfinite(a0) else 0.0
    v1 = c1 * np.exp(a1 - m) if np.isfinite(a1) else 0.0
    val = v0 + v1
    if val == 0.0:
        return -np.inf, 0.0
    return float(m + np.log(abs(val))), (1.0 if val > 0.0 else -1.0)


def _nodes_log(x, log_y, lo, hi, extrapolate):
    """Log-space counterpart of :func:`_nodes`, returning ``(xn, log_abs_yn,
    sign_yn)`` with ``xn`` identical to :func:`_nodes`."""
    if lo == x[0] and hi == x[-1]:
        return x, log_y, np.where(log_y == -np.inf, 0.0, 1.0)
    nodes_x = [x]
    nodes_ly = [log_y]
    nodes_s = [np.where(log_y == -np.inf, 0.0, 1.0)]
    if lo < x[0]:
        if extrapolate:
            alpha = float((lo - x[0]) / (x[1] - x[0]))
            ly_lo, s_lo = _log_linear_comb(1.0 - alpha, float(log_y[0]),
                                           alpha, float(log_y[1]))
        else:
            ly_lo = float(log_y[0])
            s_lo = 0.0 if ly_lo == -np.inf else 1.0
        nodes_x.insert(0, [lo])
        nodes_ly.insert(0, [ly_lo])
        nodes_s.insert(0, [s_lo])
    if hi > x[-1]:
        if extrapolate:
            beta = float((hi - x[-1]) / (x[-1] - x[-2]))
            ly_hi, s_hi = _log_linear_comb(1.0 + beta, float(log_y[-1]),
                                           -beta, float(log_y[-2]))
        else:
            ly_hi = float(log_y[-1])
            s_hi = 0.0 if ly_hi == -np.inf else 1.0
        nodes_x.append([hi])
        nodes_ly.append([ly_hi])
        nodes_s.append([s_hi])
    xn = np.concatenate(nodes_x)
    lyn = np.concatenate(nodes_ly)
    sn = np.concatenate(nodes_s)

    keep = (xn >= lo) & (xn <= hi)
    if not keep.all():
        def _interp_pt(x_pt):
            j = int(np.clip(np.searchsorted(xn, x_pt, side="right") - 1,
                            0, xn.size - 2))
            alpha = float((x_pt - xn[j]) / (xn[j + 1] - xn[j]))
            return _log_linear_comb((1.0 - alpha) * float(sn[j]),
                                    float(lyn[j]),
                                    alpha * float(sn[j + 1]),
                                    float(lyn[j + 1]))

        xk = xn[keep]
        lyk = lyn[keep]
        sk = sn[keep]
        if xk.size == 0:
            ly_lo, s_lo = _interp_pt(lo)
            ly_hi, s_hi = _interp_pt(hi)
            xn = np.array([lo, hi], dtype=float)
            lyn = np.array([ly_lo, ly_hi], dtype=float)
            sn = np.array([s_lo, s_hi], dtype=float)
        else:
            if lo < xk[0]:
                ly_lo, s_lo = _interp_pt(lo)
                xk = np.concatenate([[lo], xk])
                lyk = np.concatenate([[ly_lo], lyk])
                sk = np.concatenate([[s_lo], sk])
            if hi > xk[-1]:
                ly_hi, s_hi = _interp_pt(hi)
                xk = np.concatenate([xk, [hi]])
                lyk = np.concatenate([lyk, [ly_hi]])
                sk = np.concatenate([sk, [s_hi]])
            xn, lyn, sn = xk, lyk, sk
    return xn, lyn, sn


def smear_log_geometry(x_grid, x_out, sigma, limits=None, extrapolate=False):
    """The ``y``-independent log-space geometry for :func:`smear_sfactor_log`:
    node positions ``xn``, per-node log-weights ``log_W`` of shape
    ``(n_out, n_nodes)``, and block-max tables for provably exact sparse
    apply."""
    x = np.asarray(x_grid, dtype=float)
    ee = np.atleast_1d(np.asarray(x_out, dtype=float))
    lo, hi = _validate_sigma_limits(x, sigma, limits)

    xn, _, _ = _nodes_log(x, np.zeros_like(x), lo, hi, extrapolate)
    t = (xn[None, :] - ee[:, None]) / sigma
    lw0, lw1 = _log_seg_weights(t[:, :-1], t[:, 1:])

    n_out, n_nodes = t.shape
    B = _LOG_BLOCK_SIZE
    if n_nodes > 2 * B:
        n_blk = (n_nodes + B - 1) // B
        pad = n_blk * B - n_nodes
        log_W_pad = np.full((n_out, n_blk * B), -np.inf, dtype=float)
        log_W = log_W_pad[:, :n_nodes]
        log_W[:, 0] = lw0[:, 0]
        if n_nodes > 2:
            np.logaddexp(lw1[:, :-1], lw0[:, 1:], out=log_W[:, 1:-1])
        log_W[:, -1] = lw1[:, -1]
        log_W_3d = log_W_pad.reshape(n_out, n_blk, B)
        log_W_blk = log_W_3d.max(axis=2)
    else:
        pad = 0
        log_W = np.empty_like(t)
        log_W[:, 0] = lw0[:, 0]
        if n_nodes > 2:
            np.logaddexp(lw1[:, :-1], lw0[:, 1:], out=log_W[:, 1:-1])
        log_W[:, -1] = lw1[:, -1]
        log_W_3d = None
        log_W_blk = None

    return dict(x=x, xn=xn, lo=lo, hi=hi, extrapolate=extrapolate,
                log_W=log_W, log_W_3d=log_W_3d, log_W_blk=log_W_blk,
                block_size=B, pad=pad, scalar_out=not np.ndim(x_out))


def _smear_sfactor_log_dense(x_grid, log_sigma, ee, windows, extrapolate,
                             geom_cache, cache_key, e_bytes):
    """Exact dense fallback (used when ``s_grid`` contains non-finite values
    or on tiny grids where block pruning has no benefit)."""
    n_out = ee.size
    window_terms = []
    L = np.full(n_out, -np.inf, dtype=float)
    for w_idx, (limits, sigma) in enumerate(windows):
        if geom_cache is None:
            geom = smear_log_geometry(x_grid, ee, sigma, limits=limits,
                                      extrapolate=extrapolate)
        else:
            key = (*cache_key, "log", w_idx, sigma, limits, extrapolate,
                   e_bytes)
            geom = geom_cache.get(key)
            if geom is None:
                geom = smear_log_geometry(x_grid, ee, sigma, limits=limits,
                                          extrapolate=extrapolate)
                geom_cache[key] = geom
        _, lyn, sn = _nodes_log(geom["x"], log_sigma, geom["lo"], geom["hi"],
                                geom["extrapolate"])
        terms_w = geom["log_W"] + lyn[None, :]
        w_max = np.max(terms_w, axis=1)
        # Preserve NaN and +inf across windows
        L = np.maximum(L, w_max)
        window_terms.append((terms_w, sn))

    valid = np.isfinite(L)
    I_tilde = np.zeros(n_out, dtype=float)
    if np.any(valid):
        Lv = L[valid, None]
        for terms_w, sn in window_terms:
            I_tilde[valid] += np.exp(terms_w[valid] - Lv) @ sn
    return L, I_tilde


def _pad_node_blocks(lyn: np.ndarray, sn: np.ndarray, all_nonneg: bool,
                     n_blk: int, B: int):
    """Reshape per-node ``lyn`` (and ``sn`` when any sign is negative) into
    ``(n_blk, B)`` blocks, padding the tail block with ``-inf`` / ``0``."""
    n_nodes = lyn.size
    if n_blk * B > n_nodes:
        ly_pad = np.full(n_blk * B, -np.inf, dtype=float)
        ly_pad[:n_nodes] = lyn
        ly_2d = ly_pad.reshape(n_blk, B)
        if all_nonneg:
            sn_2d = None
        else:
            sn_pad = np.zeros(n_blk * B, dtype=float)
            sn_pad[:n_nodes] = sn
            sn_2d = sn_pad.reshape(n_blk, B)
    else:
        ly_2d = lyn.reshape(n_blk, B)
        sn_2d = None if all_nonneg else sn.reshape(n_blk, B)
    return ly_2d, sn_2d


def _accumulate_log_blocks(staged: list, L: np.ndarray, n_out: int) -> np.ndarray:
    """Sum stabilized ``exp(term - L) * sign`` across staged dense and
    block-pruned windows (shared by cached and uncached log-smearing paths)."""
    I_tilde = np.zeros(n_out, dtype=float)
    valid = np.isfinite(L)
    if np.any(valid):
        for entry in staged:
            if not entry[0]:
                _, terms_w, sn = entry
                I_tilde[valid] += np.exp(terms_w[valid] - L[valid, None]) @ sn
            else:
                _, rb, cb, t_act, sn_2d, all_nonneg = entry
                if t_act is None:
                    continue
                Lr = L[rb]
                fin_r = np.isfinite(Lr)
                if not np.all(fin_r):
                    rb = rb[fin_r]
                    cb = cb[fin_r]
                    t_act = t_act[fin_r]
                    Lr = Lr[fin_r]
                    if rb.size == 0:
                        continue
                t_act -= Lr[:, None]
                np.exp(t_act, out=t_act)
                if all_nonneg:
                    w_blk = t_act.sum(axis=1)
                else:
                    t_act *= sn_2d[cb]
                    w_blk = t_act.sum(axis=1)
                I_tilde += np.bincount(rb, weights=w_blk, minlength=n_out)
    return I_tilde


def _smear_sfactor_log_cached(x_grid, log_sigma, ee, windows, extrapolate,
                              geom_cache, cache_key, e_bytes):
    """Provably exact block-pruned apply using cached :func:`smear_log_geometry`
    block-max tables.

    For each column block ``b``, ``log_W_blk[k, b] + max_{j in b} lyn[j]`` is
    an exact upper bound on ``max_{j in b} (log_W[k, j] + lyn[j])``.  Blocks
    strictly more than ``_LOG_PRUNE_MARGIN`` (50) log-units below the exact
    per-row lower bound ``L_lo[k]`` contribute ``< exp(-50) ~ 1.9e-22``
    relative to the peak and are skipped with zero precision loss.
    """
    n_out = ee.size
    rows = np.arange(n_out)
    L_lo = np.full(n_out, -np.inf, dtype=float)
    w_data = []
    any_neg = False

    for w_idx, (limits, sigma) in enumerate(windows):
        key = (*cache_key, "log", w_idx, sigma, limits, extrapolate, e_bytes)
        geom = geom_cache.get(key)
        if geom is None:
            geom = smear_log_geometry(x_grid, ee, sigma, limits=limits,
                                      extrapolate=extrapolate)
            geom_cache[key] = geom
        _, lyn, sn = _nodes_log(geom["x"], log_sigma, geom["lo"], geom["hi"],
                                geom["extrapolate"])
        all_nonneg = bool(np.all(sn >= 0.0))
        if not all_nonneg:
            any_neg = True

        log_W_3d = geom.get("log_W_3d")
        if log_W_3d is None:
            terms_w = geom["log_W"] + lyn[None, :]
            w_max = np.max(terms_w, axis=1)
            L_lo = np.maximum(L_lo, w_max)
            w_data.append((False, terms_w, sn, all_nonneg))
        else:
            B = geom["block_size"]
            n_blk = log_W_3d.shape[1]
            ly_2d, sn_2d = _pad_node_blocks(lyn, sn, all_nonneg, n_blk, B)
            ly_blk = ly_2d.max(axis=1)
            U_blk = geom["log_W_blk"] + ly_blk[None, :]
            best_blk = np.argmax(U_blk, axis=1)
            L_lo_w = np.max(log_W_3d[rows, best_blk] + ly_2d[best_blk], axis=1)
            L_lo = np.maximum(L_lo, L_lo_w)
            w_data.append((True, log_W_3d, U_blk, ly_2d, sn_2d, all_nonneg))

    margin = _LOG_PRUNE_MARGIN_SIGNED if any_neg else _LOG_PRUNE_MARGIN
    thresh = np.where(np.isfinite(L_lo), L_lo - margin, -np.inf)
    L = L_lo.copy()
    staged = []
    for entry in w_data:
        if not entry[0]:
            _, terms_w, sn, all_nonneg = entry
            staged.append((False, terms_w, sn))
        else:
            _, log_W_3d, U_blk, ly_2d, sn_2d, all_nonneg = entry
            rb, cb = np.nonzero((U_blk >= thresh[:, None]) & (U_blk > -np.inf))
            if rb.size:
                t_act = log_W_3d[rb, cb] + ly_2d[cb]
                np.maximum.at(L, rb, t_act.max(axis=1))
            else:
                t_act = None
            staged.append((True, rb, cb, t_act, sn_2d, all_nonneg))

    return L, _accumulate_log_blocks(staged, L, n_out)


def _eval_node_blocks_log_w(xn: np.ndarray, ee: np.ndarray, sigma: float,
                            rb: np.ndarray, cb: np.ndarray,
                            B: int, offs_seg: np.ndarray) -> np.ndarray:
    """Exact per-node ``log_W`` of shape ``(rb.size, B)`` for each active
    ``(row, block)`` pair ``(rb[p], cb[p])``, bit-for-bit identical to
    ``smear_log_geometry(...)["log_W_3d"][rb, cb]``."""
    n_seg = xn.size - 1
    s_idx = (cb * B)[:, None] - 1 + offs_seg[None, :]
    valid_s = (s_idx >= 0) & (s_idx < n_seg)
    r_f = np.broadcast_to(rb[:, None], s_idx.shape)[valid_s]
    s_f = s_idx[valid_s]
    ee_f = ee[r_f]
    lw0_f, lw1_f = _log_seg_weights((xn[s_f] - ee_f) / sigma,
                                    (xn[s_f + 1] - ee_f) / sigma)
    lw0_b = np.full(s_idx.shape, -np.inf, dtype=float)
    lw1_b = np.full(s_idx.shape, -np.inf, dtype=float)
    lw0_b[valid_s] = lw0_f
    lw1_b[valid_s] = lw1_f
    return np.logaddexp(lw1_b[:, :-1], lw0_b[:, 1:])


def _smear_sfactor_log_uncached(x_grid, log_sigma, ee, windows, extrapolate):
    """Provably exact node-block pruned uncached convolution (used when
    ``geom_cache=None``, e.g. free energy shift ``de`` in MCMC).

    For any node block ``b`` whose hat-basis functions are supported within
    ``[x_l, x_r]`` and output energy ``E_k``, every node ``j`` in the block
    satisfies the exact bound

        log W_{k, j} <= -0.5 * t_near^2,
        t_near = max(0, (x_l - E_k)/sigma, (E_k - x_r)/sigma),

    because ``int_a^inf phi(t) dt = 0.5 * exp(-a^2/2) * erfcx(a/sqrt(2)) <=
    0.5 * exp(-a^2/2)`` for all ``a >= 0``.  Thus ``-0.5 * t_near^2 +
    max_{j in block} lyn[j]`` is an exact upper bound on every node term in
    the block, automatically tracking arbitrarily shifted Gamow peaks while
    skipping far-tail weight evaluations and remaining bit-for-bit identical
    to the cached path.
    """
    x = np.asarray(x_grid, dtype=float)
    n_out = ee.size
    rows = np.arange(n_out)
    B = _LOG_BLOCK_SIZE
    offs = np.arange(B)
    offs_seg = np.arange(B + 1)

    L_lo = np.full(n_out, -np.inf, dtype=float)
    w_meta = []
    any_neg = False

    for limits, sigma in windows:
        lo, hi = _validate_sigma_limits(x, sigma, limits)
        xn, lyn, sn = _nodes_log(x, log_sigma, lo, hi, extrapolate)
        all_nonneg = bool(np.all(sn >= 0.0))
        if not all_nonneg:
            any_neg = True

        n_nodes = xn.size
        if n_nodes <= 2 * B:
            geom = smear_log_geometry(x, ee, sigma, limits=limits,
                                      extrapolate=extrapolate)
            terms_w = geom["log_W"] + lyn[None, :]
            L_lo = np.maximum(L_lo, np.max(terms_w, axis=1))
            w_meta.append((False, terms_w, sn, all_nonneg))
            continue

        n_seg = n_nodes - 1
        n_blk = (n_nodes + B - 1) // B
        ly_2d, sn_2d = _pad_node_blocks(lyn, sn, all_nonneg, n_blk, B)
        ly_blk = ly_2d.max(axis=1)

        b_start = np.arange(n_blk) * B
        b_end_node = np.minimum(b_start + B, n_nodes) - 1
        x_l = xn[np.maximum(0, b_start - 1)]
        x_r = xn[np.minimum(n_nodes - 1, b_end_node + 1)]
        t_near = np.maximum(
            0.0,
            np.maximum((x_l[None, :] - ee[:, None]) / sigma,
                       (ee[:, None] - x_r[None, :]) / sigma),
        )
        with np.errstate(over="ignore"):
            U_blk = -0.5 * (t_near * t_near) + ly_blk[None, :]

        # Pick one exact seed node per row inside best_blk to form a
        # guaranteed lower bound L_lo[k] <= L[k] using <= 2 segments per row.
        best_blk = np.argmax(U_blk, axis=1)
        j_cand = np.minimum(best_blk[:, None] * B + offs[None, :], n_nodes - 1)
        t_cand = np.maximum(
            0.0,
            np.maximum((xn[np.maximum(0, j_cand - 1)] - ee[:, None]) / sigma,
                       (ee[:, None] - xn[np.minimum(n_nodes - 1, j_cand + 1)]) / sigma),
        )
        with np.errstate(over="ignore"):
            loc_score = -0.5 * (t_cand * t_cand) + lyn[j_cand]
        j_seed = j_cand[rows, np.argmax(loc_score, axis=1)]
        # Evaluate the <= 2 segments adjacent to j_seed
        has_l = j_seed > 0
        has_r = j_seed < n_seg
        lw_seed_l = np.full(n_out, -np.inf, dtype=float)
        lw_seed_r = np.full(n_out, -np.inf, dtype=float)
        if np.any(has_l):
            jl = j_seed[has_l]
            el = ee[has_l]
            _, lw_seed_l[has_l] = _log_seg_weights(
                (xn[jl - 1] - el) / sigma, (xn[jl] - el) / sigma)
        if np.any(has_r):
            jr = j_seed[has_r]
            er = ee[has_r]
            lw_seed_r[has_r], _ = _log_seg_weights(
                (xn[jr] - er) / sigma, (xn[jr + 1] - er) / sigma)
        L_lo_w = np.logaddexp(lw_seed_l, lw_seed_r) + lyn[j_seed]
        L_lo = np.maximum(L_lo, L_lo_w)
        w_meta.append((True, xn, sigma, U_blk, ly_2d, sn_2d, all_nonneg))

    margin = _LOG_PRUNE_MARGIN_SIGNED if any_neg else _LOG_PRUNE_MARGIN
    thresh = np.where(np.isfinite(L_lo), L_lo - margin, -np.inf)
    L = L_lo.copy()
    staged = []
    for entry in w_meta:
        if not entry[0]:
            _, terms_w, sn, _ = entry
            staged.append((False, terms_w, sn))
        else:
            _, xn, sigma, U_blk, ly_2d, sn_2d, all_nonneg = entry
            rb, cb = np.nonzero((U_blk >= thresh[:, None]) & (U_blk > -np.inf))
            if rb.size:
                log_W_b = _eval_node_blocks_log_w(
                    xn, ee, sigma, rb, cb, B, offs_seg)
                t_act = log_W_b + ly_2d[cb]
                np.maximum.at(L, rb, t_act.max(axis=1))
            else:
                t_act = None
            staged.append((True, rb, cb, t_act, sn_2d, all_nonneg))

    return L, _accumulate_log_blocks(staged, L, n_out)


def smear_sfactor_log(x_grid, s_grid, x_out, windows, log_factor_grid,
                      log_factor_out, *, extrapolate=False,
                      geom_cache=None, cache_key=None):
    """Direct-reaction S-factor smearing (AZURE2 Manual Eq. 5):

        S_exp(E_k) = E_k * exp(2*pi*eta(E_k))
                     * sum_w int_{I_w} N(E_k - E'; sigma_w) sigma(E') dE'

    Evaluated in log space from the finite unsmeared ``s_grid`` and
    ``log_factor_grid = ln(E_ent) + 2*pi*eta(E_ent)`` using per-point
    log-shift stabilization so deep sub-barrier energies (``2*pi*eta >> 700``,
    ``sigma << 1e-308``) have zero underflow and zero overflow while matching
    the linear-space convolution to machine precision wherever ``sigma`` is
    representable.
    """
    s = np.asarray(s_grid, dtype=float)
    lf_in = np.asarray(log_factor_grid, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_sigma = np.where((s > 0.0) & np.isfinite(lf_in),
                             np.log(s) - lf_in, -np.inf)
    nonfin_s = ~np.isfinite(s)
    has_nonfin = bool(np.any(nonfin_s))
    if has_nonfin:
        log_sigma = np.where(nonfin_s, np.where(np.isnan(s), np.nan, np.inf),
                             log_sigma)

    ee = np.atleast_1d(np.asarray(x_out, dtype=float))
    n_out = ee.size
    if n_out == 0:
        return np.empty(0, dtype=float)
    e_bytes = ee.tobytes() if geom_cache is not None else None

    if has_nonfin or not windows:
        L, I_tilde = _smear_sfactor_log_dense(
            x_grid, log_sigma, ee, windows, extrapolate,
            geom_cache, cache_key, e_bytes)
    elif geom_cache is None:
        L, I_tilde = _smear_sfactor_log_uncached(
            x_grid, log_sigma, ee, windows, extrapolate)
    else:
        L, I_tilde = _smear_sfactor_log_cached(
            x_grid, log_sigma, ee, windows, extrapolate,
            geom_cache, cache_key, e_bytes)

    valid = np.isfinite(L)
    lf_out = np.atleast_1d(np.asarray(log_factor_out, dtype=float))
    out = np.zeros(n_out, dtype=float)
    open_out = np.isfinite(lf_out)
    if np.any(open_out):
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            active = open_out & valid & (I_tilde != 0.0)
            if np.any(active):
                out[active] = (np.sign(I_tilde[active])
                               * np.exp(np.log(np.abs(I_tilde[active]))
                                        + L[active] + lf_out[active]))
            nonfin_L = open_out & (np.isnan(L) | np.isposinf(L))
            if np.any(nonfin_L):
                out[nonfin_L] = np.where(np.isnan(L[nonfin_L]), np.nan, np.inf)
            nonfin_I = open_out & valid & ~np.isfinite(I_tilde)
            if np.any(nonfin_I):
                out[nonfin_I] = np.where(np.isnan(I_tilde[nonfin_I]),
                                         np.nan, np.inf)

    return out if np.ndim(x_out) else float(out[0])
