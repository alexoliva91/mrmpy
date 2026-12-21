"""Angular-momentum coupling coefficients: Clebsch-Gordan (m=0 special
case), the Racah W coefficient and the Blatt-Biedenharn Z-bar coefficient.

Exact, pure-Python, no new dependency: every intermediate value is kept as
an exact :class:`fractions.Fraction` (doubled-integer internals so
half-integer angular momenta are handled without floating-point rounding)
and only converted to ``float`` at the very last step (a single
:func:`math.sqrt`). This mirrors the precision AZURE2 gets from GSL's
``gsl_sf_coupling_3j``/``gsl_sf_coupling_6j`` (which use the same exact
Racah sum-formula internally), without adding a GSL/sympy dependency.

Conventions:

* ``cg_000`` is the Clebsch-Gordan coefficient <l1 0 l2 0 | L 0>,
  Condon-Shortley phase convention (closed form: Edmonds, *Angular
  Momentum in Quantum Mechanics*, Eq. 3.7.11).
* ``racah_w`` is the standard textbook Racah coefficient,
  ``W(abcd;ef) = (-1)^(a+b+c+d) * six_j(a,b,e; d,c,f)`` (Edmonds
  Eq. 6.3.7; DLMF 34.4.1), with the Wigner 6j symbol in its usual
  top-row ``(a,b,e)``, bottom-row ``(d,c,f)`` layout. AZURE2's
  ``AngCoeff::Racah(p1,p2,p3,p4,p5,p6)`` (``src/AngCoeff.cpp``)
  computes this exact same textbook ``W(p1 p2 p3 p4; p5 p6)`` in the
  same positional order.
* ``zbar`` is the Blatt-Biedenharn Z coefficient used throughout
  AZURE2's ``CNuc::CalcAngularDists`` (``src/CNuc.cpp``) to build
  differential-cross-section interference terms:
  ``Zbar(l1 J1 l2 J2; s L) = sqrt((2l1+1)(2l2+1)(2J1+1)(2J2+1))
  * cg_000(l1, l2, L) * racah_w(l1, J1, l2, J2, s, L)``.

See ``docs/SPIN_FORMALISM.md`` for how these feed the on-shell
differential-cross-section formula.
"""

from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache


#: Tolerance for "is a (half-)integer" on float spins parsed from YAML.
_HALF_INT_TOL = 1e-9


def _two(x: float, name: str) -> int:
    """Validate ``x`` is a non-negative integer or half-integer; return
    its doubled-integer representation ``round(2*x)``."""
    d = round(2 * x)
    if d < 0 or abs(2 * x - d) > _HALF_INT_TOL:
        raise ValueError(
            f"{name}={x!r} must be a non-negative integer or half-integer")
    return d


def _triangle_ok(two_a: int, two_b: int, two_c: int) -> bool:
    """Whether doubled-integer angular momenta ``(a, b, c)`` satisfy the
    triangle relation |a-b| <= c <= a+b *and* a+b+c is an integer."""
    if (two_a + two_b + two_c) % 2 != 0:
        return False
    return abs(two_a - two_b) <= two_c <= two_a + two_b


def _delta2(two_a: int, two_b: int, two_c: int) -> Fraction:
    """Exact ``Delta(abc)^2 = (a+b-c)!(a-b+c)!(-a+b+c)!/(a+b+c+1)!`` from
    a triangle already known to be valid (``_triangle_ok``)."""
    n1 = (two_a + two_b - two_c) // 2
    n2 = (two_a - two_b + two_c) // 2
    n3 = (-two_a + two_b + two_c) // 2
    n4 = (two_a + two_b + two_c) // 2 + 1
    return Fraction(
        math.factorial(n1) * math.factorial(n2) * math.factorial(n3),
        math.factorial(n4))


@lru_cache(maxsize=None)
def _six_j(j1: float, j2: float, j3: float,
           j4: float, j5: float, j6: float) -> float:
    """Wigner 6j symbol ``{j1 j2 j3; j4 j5 j6}`` (top row j1,j2,j3;
    bottom row j4,j5,j6 -- the same row/column layout as GSL's
    ``gsl_sf_coupling_6j`` and AZURE2's calls into it), via the exact
    Racah sum formula. Returns ``0.0`` for any triangle-rule violation
    (never raises for that -- only for malformed inputs)."""
    names = ("j1", "j2", "j3", "j4", "j5", "j6")
    tj = [_two(v, n) for v, n in zip((j1, j2, j3, j4, j5, j6), names)]
    tj1, tj2, tj3, tj4, tj5, tj6 = tj
    triads = ((tj1, tj2, tj3), (tj1, tj5, tj6),
              (tj4, tj2, tj6), (tj4, tj5, tj3))
    if not all(_triangle_ok(*t) for t in triads):
        return 0.0

    delta_prod = Fraction(1)
    for t in triads:
        delta_prod *= _delta2(*t)

    # sum bounds (undoubled, guaranteed integer given the triangle checks)
    s123 = (tj1 + tj2 + tj3) // 2
    s156 = (tj1 + tj5 + tj6) // 2
    s426 = (tj4 + tj2 + tj6) // 2
    s453 = (tj4 + tj5 + tj3) // 2
    s1245 = (tj1 + tj2 + tj4 + tj5) // 2
    s2356 = (tj2 + tj3 + tj5 + tj6) // 2
    s3164 = (tj3 + tj1 + tj6 + tj4) // 2
    tmin = max(s123, s156, s426, s453)
    tmax = min(s1245, s2356, s3164)
    if tmin > tmax:
        return 0.0

    total = Fraction(0)
    for t in range(tmin, tmax + 1):
        num = (-1) ** t * math.factorial(t + 1)
        den = (math.factorial(t - s123) * math.factorial(t - s156)
               * math.factorial(t - s426) * math.factorial(t - s453)
               * math.factorial(s1245 - t) * math.factorial(s2356 - t)
               * math.factorial(s3164 - t))
        total += Fraction(num, den)

    # delta_prod is non-negative by construction (a product of squared
    # Deltas), so sign*abs(total) == total -- no need to unpick the sign.
    return math.sqrt(float(delta_prod)) * float(total)


def cg_000(l1: int, l2: int, L: int) -> float:
    """Clebsch-Gordan coefficient <l1 0 l2 0 | L 0>, Condon-Shortley phase.

    Zero when ``l1 + l2 + L`` is odd. ``l1``, ``l2``, ``L`` are
    non-negative integers (orbital angular momenta / multipole orders);
    raises :class:`ValueError` otherwise.

    Closed form (Edmonds Eq. 3.7.11); e.g. <1 0 1 0|2 0> = sqrt(2/3) and
    <1 0 1 0|0 0> = -1/sqrt(3)::

        g = (l1 + l2 + L) / 2
        CG = (-1)^(g-L) * g! / [(g-l1)!(g-l2)!(g-L)!]
             * sqrt[(2L+1)(2g-2l1)!(2g-2l2)!(2g-2L)! / (2g+1)!]
    """
    two_l1 = _two(l1, "l1")
    two_l2 = _two(l2, "l2")
    two_L = _two(L, "L")
    if two_l1 % 2 or two_l2 % 2 or two_L % 2:
        raise ValueError("cg_000 requires non-negative integer l1, l2, L "
                          f"(got l1={l1!r}, l2={l2!r}, L={L!r})")
    l1, l2, L = two_l1 // 2, two_l2 // 2, two_L // 2
    if (l1 + l2 + L) % 2 != 0:
        return 0.0  # the l1+l2+L-odd selection rule specific to m=0 CGs
    if not _triangle_ok(two_l1, two_l2, two_L):
        return 0.0
    g = (l1 + l2 + L) // 2
    sign = -1.0 if (g - L) % 2 else 1.0
    rat = Fraction(
        math.factorial(g),
        math.factorial(g - l1) * math.factorial(g - l2)
        * math.factorial(g - L))
    sq = Fraction(
        (2 * L + 1) * math.factorial(2 * g - 2 * l1)
        * math.factorial(2 * g - 2 * l2) * math.factorial(2 * g - 2 * L),
        math.factorial(2 * g + 1))
    return sign * float(rat) * math.sqrt(float(sq))


def racah_w(a: float, b: float, c: float, d: float,
            e: float, f: float) -> float:
    """Standard textbook Racah coefficient ``W(abcd;ef) = (-1)^(a+b+c+d)
    * {a b e; d c f}`` (Edmonds Eq. 6.3.7; DLMF 34.4.1; Wigner 6j with
    top row ``(a,b,e)`` and bottom row ``(d,c,f)``).

    Each argument may be any non-negative integer or half-integer
    (validated; raises :class:`ValueError` otherwise). Returns ``0.0``
    (never raises) for a triangle-rule violation in any of the four
    triads ``(a,b,e)``, ``(a,c,f)``, ``(d,b,f)``, ``(d,c,e)``.

    Matches AZURE2's ``AngCoeff::Racah(p1, p2, p3, p4, p5, p6)``
    (``src/AngCoeff.cpp``) in identical positional argument order.
    """
    two_a = _two(a, "a")
    two_b = _two(b, "b")
    two_c = _two(c, "c")
    two_d = _two(d, "d")
    two_sum = two_a + two_b + two_c + two_d
    # a+b+c+d must be an integer for (-1)^(a+b+c+d) to be a real phase --
    # true for any physical set of J/channel-spin arguments within one
    # compound nucleus (they all share half-integrality), so a violation
    # here means a caller passed inconsistent arguments; '//2 % 2' below
    # would otherwise silently truncate rather than raise.
    if two_sum % 2:
        raise ValueError(
            f"racah_w({a!r}, {b!r}, {c!r}, {d!r}, {e!r}, {f!r}): "
            "a+b+c+d must be an integer (got a half-integer sum) -- "
            "inconsistent half-integrality among the arguments")
    phase = -1.0 if (two_sum // 2) % 2 else 1.0
    return phase * _six_j(a, b, e, d, c, f)


@lru_cache(maxsize=None)
def zbar(l1: int, J1: float, l2: int, J2: float, s: float, L: int) -> float:
    """Blatt-Biedenharn Z-bar coefficient for the differential-cross-
    section interference sum (AZURE2 ``CNuc::CalcAngularDists``,
    ``src/CNuc.cpp:1253-1255``)::

        Zbar(l1 J1 l2 J2; s L) = sqrt((2l1+1)(2l2+1)(2J1+1)(2J2+1))
                                  * cg_000(l1, l2, L)
                                  * racah_w(l1, J1, l2, J2, s, L)

    ``l1``, ``l2`` (orbital angular momenta) and ``L`` (interference/
    Legendre order) are non-negative integers; ``J1``, ``J2``, ``s``
    (total angular momenta / channel spin) may be non-negative integers
    or half-integers. Zero (from ``cg_000``/``racah_w``, never a raise)
    whenever ``l1+l2+L`` is odd or a triangle rule is violated.

    Symmetric under simultaneously swapping ``(l1, J1) <-> (l2, J2)``.
    """
    # compute (and validate) the coupling coefficients before the sqrt
    # prefactor, so an invalid argument (e.g. a negative l1) raises the
    # descriptive _two message instead of a bare math-domain error from
    # sqrt() of a negative number.
    cg = cg_000(l1, l2, L)
    rw = racah_w(l1, J1, l2, J2, s, L)
    pref = math.sqrt((2 * l1 + 1) * (2 * l2 + 1) * (2 * J1 + 1) * (2 * J2 + 1))
    return pref * cg * rw
