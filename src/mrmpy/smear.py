"""Gaussian energy-resolution smearing.

The model cross section is computed on a fixed energy grid; the smeared
value at an arbitrary energy ``ee`` is the integral of the piecewise-linear
interpolant of the grid values against a Gaussian of width ``sigma``
centred at ``ee``.  The integral of (a + b x) * Normal(ee, sigma) over a
segment has a closed form in terms of the normal CDF/PDF, so the smearing
is exact (it reproduces Mathematica's high-working-precision NIntegrate of
the linear interpolant) and fully vectorised.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr


def smear_gaussian(x_grid, y_grid, x_out, sigma,
                   limits=None, extrapolate=False):
    """Convolve the piecewise-linear interpolant of (x_grid, y_grid) with a
    Gaussian of standard deviation ``sigma``, evaluated at ``x_out``.

    Parameters
    ----------
    limits : (lo, hi), optional
        Integration limits.  Defaults to the grid extent.
    extrapolate : bool
        If True and the limits exceed the grid, the interpolant is
        extended linearly using the slope of the edge segments (this is
        what Mathematica's ``Interpolation[..., InterpolationOrder -> 1]``
        does); otherwise the integrand is truncated at the grid edges.
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    x = np.asarray(x_grid, dtype=float)
    y = np.asarray(y_grid, dtype=float)
    ee = np.atleast_1d(np.asarray(x_out, dtype=float))

    if limits is None:
        lo, hi = x[0], x[-1]
    else:
        lo, hi = limits
        if hi <= lo:
            raise ValueError(f"limits ({lo}, {hi}): require lo < hi")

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
        if lo < xk[0]:
            xk = np.concatenate([[lo], xk])
            yk = np.concatenate([[np.interp(lo, xn, yn)], yk])
        if hi > xk[-1]:
            xk = np.concatenate([xk, [hi]])
            yk = np.concatenate([yk, [np.interp(hi, xn, yn)]])
        xn, yn = xk, yk

    # segment slopes/intercepts: y = a + b * x on [xn[i], xn[i+1]]
    b = np.diff(yn) / np.diff(xn)
    a = yn[:-1] - b * xn[:-1]

    # standardised node positions for each output energy: (n_out, n_nodes)
    t = (xn[None, :] - ee[:, None]) / sigma
    cdf = ndtr(t)
    pdf = np.exp(-0.5 * t * t) / np.sqrt(2 * np.pi)

    dcdf = np.diff(cdf, axis=1)
    dpdf = np.diff(pdf, axis=1)

    out = (a[None, :] * dcdf
           + b[None, :] * (ee[:, None] * dcdf - sigma * dpdf)).sum(axis=1)
    return out if np.ndim(x_out) else float(out[0])
