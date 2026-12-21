"""Brune (alternative) parametrization of R-matrix theory.

Implements the parameter transformations of (Brune, Phys. Rev. C, 2002):

* ``formal_to_physical``: solves the nonlinear eigenvalue problem
  E(Ẽ_i) a_i = Ẽ_i a_i  with  E(x) = e - sum_c (S_c(x) - B_c) g_c g_c^T
  (Brune Eq. 13), eigenvectors normalised a_i^T a_i = 1; the physical
  reduced widths are γ̃_ic = a_i^T γ_c (Eq. 14).
* ``physical_to_formal``: builds the real symmetric matrices M (Eq. 20)
  and N (Eq. 21) and solves the generalized eigenvalue problem
  N b = E M b (Eq. 24) with b^T M b = 1; the formal reduced widths are
  γ_c = b^T γ̃_c (Eq. 27).
* ``domain_report``: a WARN-ONLY diagnostic (never a refusal by itself)
  on the mass matrix M for a group of physical (Brune) levels sharing one
  J^pi -- eigenvalues/inertia, the pairwise ``|M_ij| <= 1`` necessary
  condition (Cauchy-Schwarz, since M is the Gram matrix of the Brune
  eigenvectors: M_ij = a_i . a_j, Brune Eq. 13-14), per-level physical
  magnitude (``sum_c gamma_tilde^2 dS_c/dE`` and ``gamma_tilde^2 /
  gamma_W,c^2``), and a near-degenerate-pair flag.  ``physical_to_formal``
  uses it to build its (informative, still-refusing) error message when M
  is indefinite; this module never turns a physics-domain observation
  into a refusal except where the mathematics is genuinely undefined (M
  indefinite => no real formal counterpart, proven below) -- background
  poles are not physical levels (each is an effective stand-in for every
  higher-energy level of that J^pi) and a large reduced width is not
  per-se an error, so neither alone is grounds to refuse.

Channels are represented by callables ``S_c(E)`` returning the shift
function as a function of the *entrance-frame* energy (any constant
offset such as the Q-value must be absorbed in the callable).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq, linear_sum_assignment

#: near-degenerate-energy threshold below which physical_to_formal refuses
#: to convert (see its inline comment for why this policy differs from
#: model._STILDE_DEGENERACY_TOL: this one-off conversion is ill-conditioned
#: at degeneracy, unlike the MCMC likelihood's smooth-limit branch).
#: Absolute, not scaled to the case's energy range -- a case with levels
#: genuinely spaced closer than 1e-9 MeV would hit this refusal regardless.
_DEGENERACY_TOL = 1e-9

#: heuristic energy scale (MeV) below which a level pair counts as
#: "near-degenerate" -- both (a) as an extra tag on a violating pair
#: (|M_ij| > 1) in domain_report, distinguishing the near-degenerate
#: mechanism from the background-pole-scale-width one, and (b)
#: independently of any violation, as physical_to_formal's WARN-ONLY
#: near-degeneracy notice (the Brune divided difference
#: (S_i-S_j)/(E_i-E_j) -> S'(E) as E_i -> E_j is numerically fragile there
#: regardless of whether M currently stays positive-definite for the
#: given widths). Calibrated against a real three-level cluster spanning
#: a few hundred keV (pairwise spacing down to tens of keV), cleanly
#: separated from that same group's background-pole-related violating
#: pairs (spaced several MeV apart).
#: Purely a reporting/warning cutoff (WARN-ONLY); it never gates the refusal in
#: physical_to_formal, which fires on M's definiteness alone, and it is
#: well above the hard _DEGENERACY_TOL refusal above -- so some genuinely
#: unproblematic level schemes (close-lying but well-conditioned) will
#: also warn; that is intentional (informational, not a defect report).
_NEAR_DEGENERATE_TOL = 0.3

#: relative tolerance on |E_back - Ẽ| in physical_to_formal: each formal
#: level is matched to the physical level it maps back to under
#: formal_to_physical, and the matched energies must agree to this
#: (a larger mismatch means the eigen-solution does not reproduce the input).
_BACKTRANSFORM_RTOL = 1e-8

#: minimum bracketing iterations and initial outward step floor (MeV) used by
#: :func:`_bracket_eigenvalue_root` when the one-step monotone bracket fails.
_BRACKET_MIN_ITERS = 64
_BRACKET_MIN_STEP = 1e-3


@dataclass
class DomainReport:
    """Brune mass-matrix (M, Eq. 20) domain diagnostic for one group of
    physical (Brune) levels sharing a J^pi. WARN-ONLY: nothing here
    refuses by itself -- ``physical_to_formal`` is the sole refusal, and
    it refuses on ``positive_definite`` (equivalently ``n_negative == 0``)
    alone, not on anything else in this report.
    """

    m: np.ndarray  #: (n, n) mass matrix M
    s: np.ndarray  #: (n, nc) shift-function values S_ic = S_c(er_i)
    eigvals: np.ndarray  #: eigenvalues of M, ascending
    n_negative: int  #: inertia: count of negative eigenvalues (ghost count)
    positive_definite: bool
    violating_pairs: list = field(default_factory=list)
    #: each entry: dict(i, j, e_i, e_j, delta_e, m_ij, near_degenerate)
    near_degenerate_pairs: list = field(default_factory=list)
    #: every pair (i<j, regardless of |M_ij|) with 0 < |dE| < the
    #: near-degeneracy tolerance; each entry: dict(i, j, e_i, e_j, delta_e)
    per_level: list = field(default_factory=list)
    #: each entry: dict(sigma_gamma2_ds, gamma2_over_gammaW2) or None
    #: fields when shift_derivs/gamma_w2 were not supplied


def _divided_differences(ers, s, tol):
    """Pairwise Brune divided differences of one channel's shift values
    ``s`` (n,) at level energies ``ers`` (n,): ``slope_ij = (s_i - s_j) /
    (E_i - E_j)`` and ``const_ij = (E_i s_j - E_j s_i) / (E_i - E_j)``
    ((Brune, Phys. Rev. C, 2002) Eqs. 21 and 33), plus the mask ``deg`` of
    pairs with ``|E_i - E_j| < tol`` (diagonal included).  On ``deg`` the
    divisor is replaced by 1, so those entries are placeholders: the
    caller applies its own degenerate-energy policy there."""
    de = ers[:, None] - ers[None, :]
    deg = np.abs(de) < tol
    de1 = np.where(deg, 1.0, de)
    slope = (s[:, None] - s[None, :]) / de1
    const = (ers[:, None] * s[None, :] - ers[None, :] * s[:, None]) / de1
    return slope, const, deg


def _align_signs(g_new, g_ref):
    """Flip rows of ``g_new`` in place so that each row's entry at the
    dominant component of the matching ``g_ref`` row has that entry's
    sign (eigenvector signs are arbitrary)."""
    for i in range(len(g_new)):
        j = np.argmax(np.abs(g_ref[i]))
        if g_new[i, j] * g_ref[i, j] < 0:
            g_new[i] = -g_new[i]


def _mass_matrix(ers, gammas, shifts):
    """Build the symmetric mass matrix M (Brune Eq. 20) for a group of
    physical levels sharing one J^pi, and the per-level/per-channel shift
    values S_ic used to build it. Shared by :func:`physical_to_formal` and
    :func:`domain_report` so the refusal message and the diagnostic report
    come from literally the same numbers.
    """
    ers = np.asarray(ers, dtype=float)
    g = np.atleast_2d(np.asarray(gammas, dtype=float))
    n, nc = g.shape
    s = np.array([[shifts[c](e) for c in range(nc)] for e in ers])  # S_ic
    de = ers[:, None] - ers[None, :]
    off = ~np.eye(n, dtype=bool)
    # unlike model._stilde (same pairwise algebra), this one-off
    # conversion refuses degenerate energies instead of taking the
    # smooth S'(E) limit -- the transform is ill-conditioned there
    if np.any(np.abs(de[off]) < _DEGENERACY_TOL):
        raise ValueError("degenerate physical energies; merge the levels")
    # M_ij = -sum_c g_ic g_jc (S_ic - S_jc) / (E_i - E_j), summed over c
    # before the division (not the per-channel slope of
    # _divided_differences, which would round differently)
    num = np.sum(g[:, None, :] * g[None, :, :] * (s[:, None, :] - s[None, :, :]),
                 axis=-1)
    m = np.eye(n)
    m[off] = -num[off] / de[off]
    return m, s


def domain_report(ers, gammas, shifts, shift_derivs=None, gamma_w2=None,
                   near_degenerate_tol=_NEAR_DEGENERATE_TOL) -> DomainReport:
    """Brune mass-matrix (M) domain diagnostic for one group of physical
    (Brune) levels sharing a J^pi. Pure reporting -- never raises except
    on exactly-degenerate input energies (mirrors ``_mass_matrix``/
    ``physical_to_formal``; that is a genuinely ill-defined input, not a
    domain violation to warn about).

    Parameters
    ----------
    ers : (n,) array
        Physical level energies Ẽ_i.
    gammas : (n, nc) array
        Physical reduced-width amplitudes γ̃_ic.
    shifts : sequence of nc callables
        Shift functions S_c(E).
    shift_derivs : sequence of nc callables, optional
        dS_c/dE(E). If given, ``per_level[i]["sigma_gamma2_ds"]`` reports
        ``sum_c gamma_tilde_ic^2 dS_c/dE(er_i)`` (Barker 1971's external/
        internal normalization ratio; large values mean the level is far
        outside the channel radius).
    gamma_w2 : (nc,) array, optional
        Wigner-limit reduced width squared per channel (MeV),
        ``gamma_W,c^2 = 3 hbar^2 / (2 mu_c a_c^2)``
        (Lane & Thomas, Rev. Mod. Phys., 1958).
        If given, ``per_level[i]["gamma2_over_gammaW2"]`` reports
        ``gamma_tilde_ic^2 / gamma_W,c^2`` per channel.
    near_degenerate_tol : float
        Energy scale (MeV) below which a pair counts as near-degenerate,
        both as a tag on violating pairs and in the standalone
        ``near_degenerate_pairs`` list (see ``_NEAR_DEGENERATE_TOL``).

    Returns
    -------
    DomainReport
    """
    ers = np.asarray(ers, dtype=float)
    g = np.atleast_2d(np.asarray(gammas, dtype=float))
    n, nc = g.shape

    m, s = _mass_matrix(ers, g, shifts)
    eigvals = np.linalg.eigvalsh(m)  # ascending
    n_negative = int(np.sum(eigvals < 0))
    positive_definite = n_negative == 0 and np.all(eigvals > 0)

    violating_pairs = []
    near_degenerate_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            de = ers[i] - ers[j]
            near = abs(de) < near_degenerate_tol
            if near:
                near_degenerate_pairs.append(
                    dict(i=i, j=j, e_i=ers[i], e_j=ers[j], delta_e=de))
            m_ij = m[i, j]
            if abs(m_ij) > 1:
                violating_pairs.append(dict(
                    i=i, j=j, e_i=ers[i], e_j=ers[j], delta_e=de, m_ij=m_ij,
                    near_degenerate=near))

    per_level = []
    for i in range(n):
        entry = dict(sigma_gamma2_ds=None, gamma2_over_gammaW2=None)
        if shift_derivs is not None:
            ds = np.array([shift_derivs[c](ers[i]) for c in range(nc)])
            entry["sigma_gamma2_ds"] = float(np.sum(g[i] ** 2 * ds))
        if gamma_w2 is not None:
            entry["gamma2_over_gammaW2"] = g[i] ** 2 / np.asarray(
                gamma_w2, dtype=float)
        per_level.append(entry)

    return DomainReport(m=m, s=s, eigvals=eigvals, n_negative=n_negative,
                         positive_definite=positive_definite,
                         violating_pairs=violating_pairs,
                         near_degenerate_pairs=near_degenerate_pairs,
                         per_level=per_level)


def summarize_domain_report(report: DomainReport | None, label=None) -> str | None:
    """One-paragraph summary of a :class:`DomainReport`, for an optional
    ``mrmpy fit`` startup diagnostic (brune-mode models only).  Returns
    ``None`` for a singleton group (``report is None``) or a
    positive-definite group -- i.e. silent for a healthy group, so a
    caller printing one line per non-``None`` result naturally says
    nothing at all for a model where every group is positive-definite."""
    if report is None or report.positive_definite:
        return None
    tag = f" {label}" if label else ""
    lines = [
        f"group{tag}: M (Brune Eq. 20) is indefinite -- "
        f"{report.n_negative} negative eigenvalue(s) of {len(report.eigvals)} "
        f"(lambda_min={report.eigvals[0]:.4g}), "
        f"{len(report.violating_pairs)} of "
        f"{len(report.eigvals) * (len(report.eigvals) - 1) // 2} pairs "
        f"violate |M_ij| <= 1; to_formal will refuse for this group.",
    ]
    if report.near_degenerate_pairs:
        lines.append(
            f"  {len(report.near_degenerate_pairs)} near-degenerate "
            "pair(s) (see mrmpy.brune.domain_report for the full list).")
    return "\n".join(lines)


def _format_refusal_message(report: DomainReport) -> str:
    """Build physical_to_formal's ValueError text from a DomainReport --
    the failing-pair list plus the two named mechanisms (background-pole-
    scale widths; near-degenerate levels) and the Gram-identity
    conclusion."""
    lines = [
        "physical_to_formal: the mass matrix M (Brune Eq. 20) is not "
        f"positive-definite for these inputs ({report.n_negative} negative "
        f"eigenvalue(s) of {len(report.eigvals)}, "
        f"lambda_min={report.eigvals[0]:.6g}) -- the eigenvalue-ordering "
        "argument below (Cauchy interlacing for a symmetric-definite "
        "generalized eigenproblem) does not apply, so the physical<->"
        "formal level correspondence cannot be trusted here.",
        "",
        "M is the Gram matrix of the Brune eigenvectors (M_ij = a_i . a_j, "
        "from Brune Eq. 13-14), so |M_ij| <= 1 is necessary (Cauchy-"
        "Schwarz on the unit vectors a_i). Violating pairs:",
    ]
    for p in report.violating_pairs:
        tag = "  [near-degenerate]" if p["near_degenerate"] else ""
        lines.append(
            f"  levels {p['i']},{p['j']}: E = {p['e_i']:.6g}, "
            f"{p['e_j']:.6g} MeV  dE = {p['delta_e']:.6g} MeV  "
            f"M_ij = {p['m_ij']:.6g}{tag}")
    lines += [
        "",
        "Two distinct mechanisms produce this (neither is fixable by "
        "regularizing M):",
        "  1. background-pole-scale widths: a level's gamma_tilde^2 far "
        "larger than the other levels' in the group, at one of its "
        "channels, drives |M_ij| > 1. A large reduced width is not by "
        "itself an error -- levels that are not single-particle states "
        "(e.g. molecular resonances, background poles) legitimately "
        "exceed single-particle-scale estimates; the refusal rests "
        "solely on M's positive-definiteness, not on any width-vs-scale "
        "comparison.",
        "  2. near-degenerate levels: as E_i -> E_j the divided difference "
        "(S_i - S_j)/(E_i - E_j) -> S'(E), so even a moderate width "
        "eventually pushes |M_ij| past 1 -- a property of level spacing, "
        "not of width, independent of mechanism 1.",
        "",
        "No real formal counterpart exists for this group: recovering "
        "gamma_c = b^T gamma_tilde_c (Brune Eq. 25-27) needs b^T M b > 0, "
        "and M indefinite means the generalized eigenproblem's "
        "normalizations come out negative here -- imaginary formal "
        "reduced widths. Refusing is correct; do not regularize M "
        "(jitter, eig-for-eigh, pseudo-inverse all still yield b^T M b < "
        "0, they just hide it). Staying in 'brune' parametrization avoids "
        "needing this conversion at all.",
    ]
    return "\n".join(lines)


def _format_near_degenerate_warning(report: DomainReport) -> str:
    """WARN-ONLY notice (see ``_NEAR_DEGENERATE_TOL``): unlike the exact-
    degeneracy refusal above, near-degenerate levels are not an error --
    the transform is just more numerically fragile there, independent of
    whether M happens to stay positive-definite for these widths."""
    lines = [
        "physical_to_formal: near-degenerate physical level pair(s) in "
        "this group (|dE| below the near-degeneracy diagnostic scale, "
        "still above _DEGENERACY_TOL) -- as E_i -> E_j the Brune divided "
        "difference (S_i-S_j)/(E_i-E_j) -> S'(E), so the transform is "
        "numerically fragile there regardless of whether M stays "
        "positive-definite for these widths. Not refused -- merge the "
        "levels, or accept that they are not separately resolvable, if "
        "this is unexpected:",
    ]
    for p in report.near_degenerate_pairs:
        lines.append(
            f"  levels {p['i']},{p['j']}: E = {p['e_i']:.6g}, "
            f"{p['e_j']:.6g} MeV  dE = {p['delta_e']:.6g} MeV")
    return "\n".join(lines)


def physical_to_formal(ers, gammas, shifts, b_c):
    """Convert physical (Brune) parameters to formal R-matrix parameters.

    Parameters
    ----------
    ers : (n,) array
        Physical level energies Ẽ_i.
    gammas : (n, nc) array
        Physical reduced width amplitudes γ̃_ic.
    shifts : sequence of nc callables
        Shift functions S_c(E).
    b_c : (nc,) array
        Boundary constants B_c of the target formal parametrization.

    Returns
    -------
    ers_formal : (n,) array
    gammas_formal : (n, nc) array
    """
    ers = np.asarray(ers, dtype=float)
    g = np.atleast_2d(np.asarray(gammas, dtype=float))
    n, nc = g.shape
    b_c = np.asarray(b_c, dtype=float)

    # domain_report (see its docstring) doubles as the near-degeneracy
    # WARN-ONLY notice below and, only if M turns out indefinite, the
    # source of the refusal message just after -- one report, one set of
    # numbers, for both.
    report = domain_report(ers, g, shifts)
    if report.near_degenerate_pairs:
        warnings.warn(_format_near_degenerate_warning(report),
                       RuntimeWarning, stacklevel=2)

    m, s = report.m, report.s

    # N_ij = sum_c g_ic g_jc (const_ij,c - B_c) off the diagonal (Eq. 21);
    # degenerate pairs were refused by _mass_matrix above
    const = np.stack([_divided_differences(ers, s[:, c], _DEGENERACY_TOL)[1]
                      for c in range(nc)], axis=-1)
    nmat = np.sum(g[:, None, :] * g[None, :, :] * (const - b_c), axis=-1)
    nmat[np.arange(n), np.arange(n)] = ers + np.sum(g ** 2 * (s - b_c), axis=1)

    # symmetric-definite generalized eigenproblem (Brune Eq. 24) -- 'm'
    # must be positive-definite for this to be well-posed; domain_report
    # already computed the eigenvalues above, so reuse them rather than a
    # second Cholesky call.
    if not report.positive_definite:
        raise ValueError(_format_refusal_message(report))
    # scipy normalises the eigenvectors to b^T M b = 1 (Eq. 25)
    e_formal, b = eigh(nmat, m)
    g_formal = b.T @ g

    # eigh returns the formal levels in ascending formal energy, which need
    # not follow the order of the physical energies. Pair each formal level
    # with the physical level it maps back to (formal_to_physical assigns
    # each formal level to its dominant physical eigenstate) by an optimal
    # assignment on |E_back - ers|.
    try:
        e_back, _ = formal_to_physical(e_formal, g_formal, shifts, b_c)
    except RuntimeError as exc:
        raise ValueError(
            "physical_to_formal: the back-transform of the formal "
            f"eigen-solution did not converge ({exc})") from exc
    row, col = linear_sum_assignment(np.abs(e_back[:, None] - ers[None, :]))
    mismatch = np.abs(e_back[row] - ers[col]) / np.maximum(1.0, np.abs(ers[col]))
    if np.any(mismatch > _BACKTRANSFORM_RTOL):
        raise ValueError(
            "physical_to_formal: formal levels do not map back onto the "
            f"physical energies (max relative mismatch {mismatch.max():.3e} "
            f"> {_BACKTRANSFORM_RTOL:.0e}); the level assignment is unreliable "
            "(two formal levels may have mapped back to the same physical "
            "level).")
    e_ord = np.empty(n)
    g_ord = np.empty((n, nc))
    e_ord[col] = e_formal[row]
    g_ord[col] = g_formal[row]
    _align_signs(g_ord, g)
    return e_ord, g_ord


def _try_eval_residual(fk, x: float):
    """Evaluate scalar residual ``fk(x)``, returning ``(val, None)`` when
    finite or ``(None, exc)`` on domain/arithmetic errors or non-finite output."""
    try:
        val = float(fk(x))
    except (ValueError, ZeroDivisionError, FloatingPointError,
            OverflowError) as exc:
        return None, exc
    if not np.isfinite(val):
        return None, FloatingPointError(f"non-finite Brune residual at E={x}")
    return val, None


def _bisect_to_boundary(fk, a: float, fa: float, x_bad: float, n_steps: int):
    """Bisect between valid point ``(a, fa)`` and invalid point ``x_bad`` to
    approach a domain boundary or pole without crossing.  Returns
    ``((lo, hi), None)`` on sign change, or ``(None, last_exc)`` otherwise."""
    last_exc = None
    for _ in range(n_steps):
        mid = 0.5 * (a + x_bad)
        if mid == a or mid == x_bad:
            break
        fmid, exc_mid = _try_eval_residual(fk, mid)
        if fmid is None:
            x_bad = mid
            last_exc = exc_mid
        elif fa * fmid <= 0.0:
            return ((a, mid) if a < mid else (mid, a)), None
        else:
            a, fa = mid, fmid
    return None, last_exc


def _bracket_eigenvalue_root(fk, x0: float, f0: float, maxiter: int, k: int):
    """Find a sign-change bracket ``(lo, hi)`` for ``fk(E) = E_hat_k(E) - E``.

    By Brune (2002) Sec. V (Eqs. 42-46), whenever every channel has
    ``dS_c/dE >= 0``, ``E_hat_k(E)`` is non-increasing so ``fk'(E) <= -1``.
    Consequently, at ``y0 = x0 + f0 = E_hat_k(x0)``, ``fk(y0)`` is guaranteed
    to have opposite (or zero) sign to ``f0 = fk(x0)``, bracketing the unique
    root in one step.  Falls back to inward halving / outward doubling if
    ``y0`` hits a callable's domain boundary or pole, or if a synthetic
    non-monotone shift function has ``dS_c/dE < 0``.
    """
    y0 = x0 + f0
    f1, exc = _try_eval_residual(fk, y0)
    if f1 is not None and f0 * f1 <= 0.0:
        return (x0, y0) if x0 < y0 else (y0, x0)

    n_steps = max(int(maxiter), _BRACKET_MIN_ITERS)

    # Inward search when y0 left the shift domain, hit a pole, or jumped
    # non-monotonically (|f1| >= |f0| with the same sign).
    if f1 is None or abs(f1) >= abs(f0):
        step = f0
        x_bad = y0
        last_exc = exc
        for _ in range(n_steps):
            step *= 0.5
            xm = x0 + step
            if xm == x0:
                break
            fm, exc_m = _try_eval_residual(fk, xm)
            if fm is None:
                x_bad = xm
                last_exc = exc_m
                continue
            if f0 * fm <= 0.0:
                return (x0, xm) if x0 < xm else (xm, x0)
            bracket, exc_b = _bisect_to_boundary(fk, xm, fm, x_bad, n_steps)
            if bracket is not None:
                return bracket
            if exc_b is not None:
                last_exc = exc_b
            break
        if f1 is None:
            raise RuntimeError(
                f"Brune eigenvalue solver did not converge for level {k}: "
                "could not bracket root within shift-function domain"
            ) from last_exc

    # Outward geometric expansion (handles synthetic shifts with dS_c/dE < 0
    # where f(y0) moved toward zero without crossing yet).
    direction = 1.0 if f0 > 0.0 else -1.0
    step = max(abs(f0), _BRACKET_MIN_STEP) * direction
    a, fa = y0, f1
    for _ in range(n_steps):
        b = a + step
        fb, exc_b = _try_eval_residual(fk, b)
        if fb is None:
            bracket, _ = _bisect_to_boundary(fk, a, fa, b, n_steps)
            if bracket is not None:
                return bracket
            raise RuntimeError(
                f"Brune eigenvalue solver did not converge for level {k}: "
                "bracket expansion left shift-function domain"
            ) from exc_b
        if fa * fb <= 0.0:
            return (a, b) if a < b else (b, a)
        a, fa = b, fb
        step *= 2.0

    raise RuntimeError(
        f"Brune eigenvalue solver did not converge for level {k}: "
        "could not bracket eigenvalue root"
    )


def formal_to_physical(ers, gammas, shifts, b_c, tol=1e-13, maxiter=200):
    """Convert formal R-matrix parameters to physical (Brune) parameters.

    Solves Brune's nonlinear eigenvalue problem (Brune, Phys. Rev. C 66,
    044611 (2002), Eq. 13 and Sec. V Eqs. 42-46): for the real symmetric
    matrix ``H(E) = diag(E_lambda) - sum_c (S_c(E) - B_c) g_c g_c^T`` with
    ascending eigenvalues ``E_hat_0(E) <= ... <= E_hat_{n-1}(E)``, every
    physical channel has ``S'_c(E) >= 0`` so ``f_k(E) = E_hat_k(E) - E`` is
    strictly decreasing (``f'_k(E) <= -1``) with a unique root ``E~_k`` per
    sorted eigenvalue index ``k``, found by bracketed Brent root-finding
    (:func:`scipy.optimize.brentq`).

    This guarantees all ``n`` physical roots even under strong coupling
    (``sum_c gamma_tilde^2 S'_c > 1``, where Picard iteration diverges or
    collides levels onto the same root).  Solved eigenstates are assigned to
    the input formal level slots by maximum eigenvector-overlap weight
    ``|a_{k,j}|^2`` (preserving declaration order and equivariance under
    level permutations).  Arguments mirror :func:`physical_to_formal`.
    """
    ers = np.asarray(ers, dtype=float)
    g = np.atleast_2d(np.asarray(gammas, dtype=float))
    n, nc = g.shape
    b_c = np.asarray(b_c, dtype=float)
    if n == 0:
        return np.empty(0, dtype=float), np.empty((0, nc), dtype=float)

    diag_e = np.diag(ers)
    gg = [np.outer(g[:, c], g[:, c]) for c in range(nc)]

    def ematrix(x: float) -> np.ndarray:
        em = diag_e.copy()
        for c in range(nc):
            em -= (shifts[c](x) - b_c[c]) * gg[c]
        return em

    tol_eff = max(float(tol), 4.0 * np.finfo(float).eps)
    e_sorted = np.sort(ers)
    roots = np.empty(n, dtype=float)

    for k in range(n):
        def fk(x: float, _k: int = k) -> float:
            return float(np.linalg.eigvalsh(ematrix(x))[_k]) - x

        x0 = float(e_sorted[k])
        f0 = fk(x0)
        if f0 == 0.0:
            roots[k] = x0
            continue
        if maxiter < 1:
            raise RuntimeError(
                f"Brune eigenvalue solver did not converge for level {k}")

        lo, hi = _bracket_eigenvalue_root(fk, x0, f0, maxiter, k)
        r, res = brentq(
            fk, lo, hi, xtol=tol_eff, rtol=tol_eff,
            maxiter=maxiter, full_output=True, disp=False,
        )
        if not res.converged:
            raise RuntimeError(
                f"Brune eigenvalue solver did not converge for level {k}")
        roots[k] = float(r)

    # Extract normalised eigenvectors a_k of H(E~_k) for eigenvalue index k;
    # share one eigh basis across coinciding (degenerate) roots so their
    # eigenvectors stay strictly orthogonal.
    vecs = np.empty((n, n), dtype=float)
    prev_r = None
    prev_vals = None
    prev_V = None
    for k in range(n):
        r = roots[k]
        if (prev_r is not None
                and abs(r - prev_r) <= 10.0 * tol_eff * max(1.0, abs(r))
                and abs(prev_vals[k] - prev_vals[k - 1])
                <= 100.0 * tol_eff * max(1.0, abs(r))):
            vecs[k] = prev_V[:, k]
        else:
            vals, V = np.linalg.eigh(ematrix(r))
            vecs[k] = V[:, k]
            prev_r = r
            prev_vals = vals
            prev_V = V

    # Assign the n sorted physical eigenstates to the input formal-level
    # slots by maximum eigenvector overlap |a_{k,j}|^2 (permutation-equivariant
    # and preserves reference-level fixed points / declaration order).
    row, col = linear_sum_assignment(-(vecs ** 2))
    e_phys = np.empty(n, dtype=float)
    g_phys = np.empty((n, nc), dtype=float)
    for r_i, c_i in zip(row, col):
        e_phys[c_i] = roots[r_i]
        g_phys[c_i] = vecs[r_i] @ g

    # fix the (arbitrary) eigenvector signs so that the dominant
    # component matches the formal widths' sign
    _align_signs(g_phys, g)
    return e_phys, g_phys
