"""Particle pairs, partial channels, levels, reactions and the precomputed
shift/penetrability tables (AZURE2-style vocabulary).

A :class:`Pair` is a two-body particle pair (AZURE2 ``PPair``); a
:class:`Channel` is one partial channel ``(pair, l, s)`` (AZURE2
``AChannel``); a :class:`Level` is an R-matrix level tagged with its
J^pi; a :class:`Reaction` is one measured entrance->exit cross section
(AZURE2 ``ESegment``).  The user declares pairs, levels and reactions;
:class:`~mrmpy.model.MRMModel` assembles the J^pi level matrices.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import zipfile
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline

from . import coulomb
from .angmom import _HALF_INT_TOL, _triangle_ok
from .constants import ALPHA_FS, AMU, HBARC

#: energies closer to threshold than this are clamped away from zero
#: while preserving sign (mpmath evaluations are singular at E == 0)
_E_ZERO = 1e-7

#: bump on any change that alters the numerical content of the cached
#: tables without changing the key inputs (e.g. ``_E_ZERO`` above, the
#: hypergeometric expressions in ``coulomb.py``, or the physical
#: constants, which the key does not hash) -- otherwise stale on-disk
#: tables are served silently.
_CACHE_VERSION = 4

#: version for the separate PHI (hard-sphere Coulomb phase) disk cache
#: (see ``ChannelTables.ensure_phases``) -- independent of
#: ``_CACHE_VERSION``/``_cache_key`` above, which stay untouched.
_PHASE_CACHE_VERSION = 3  # 2: CODATA 2018 constants; 3: exact F_l/G_l (no _EPS_B)

#: version for the separate Coulomb-external-term C_l disk cache (see
#: ``ChannelTables.coulomb_term``) -- bump on any change of
#: ``coulomb.coulomb_term``, its numerical constants or the node settings
#: below; independent of ``_CACHE_VERSION``/``_cache_key``.
_COUL_CACHE_VERSION = 4  # 3: CODATA 2018; 4: rescaled ODE + bound real-axis j_l

#: C_l is evaluated on uniform nodes and splined onto the grid: at least
#: this many nodes per MeV (2 per 0.1 MeV) and at least ``_C_MIN_NODES``,
#: spline vs direct evaluation agree to <= 1e-6.
_C_NODES_PER_MEV = 20
_C_MIN_NODES = 50
#: nodes closer to threshold than this (MeV) are dropped (k -> 0 there)
_C_THRESHOLD_SKIP = 1e-4
#: lowest E + binding_energy (MeV) at which C_l is integrated: the cost of
#: one evaluation grows as (E + b)^(-1/2) (contour length 45/p; 3.5 s at
#: 1e-4 MeV, no finish at 1e-6).  Below it, C_l is continued from the first
#: node with the small-p behaviour of the same integral, C_l ~ p^l (l = 0
#: tends to a constant; relative error of that continuation ~3e-4 for l = 0)
_C_MIN_EPLUSB = 1e-4


# ---------------------------------------------------------------------------
# user-facing data model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Pair:
    """A two-body particle pair a = x + y (AZURE2 ``PPair``).

    Masses in amu, charges in units of e, channel radius in fm.  The
    fragment spins/parities are optional: when both are given the model
    validates (and can enumerate) the partial channels ``(l, s)`` a J^pi
    level may couple to (see :func:`channel_allowed`).

    ``separation_energy`` (+ optional residual ``excitation_energy``) place
    the pair's threshold: for an entrance-c.m. energy ``E_in`` the pair's
    channel energy is ``E_in + (S_in + X_in) - (S_pair + X_pair)`` (so the
    reaction Q-value is ``S_in - S_exit``).  ``closed_channel`` must be
    ``"zero"`` (P_c = 0 below threshold per Lane & Thomas, Rev. Mod. Phys.,
    1958, Eq. II.4.4a; S from the Whittaker function); any other value
    raises ``ValueError``.

    ``identical`` marks the two fragments as identical particles for
    elastic ``dsigma`` (Mott scattering): the Coulomb amplitude is
    symmetrized ``f_C(theta) + (-1)**(2*j) f_C(pi - theta)`` and the
    nuclear RT/IT terms pick up AZURE2's ``rtFactor=4``/``itFactor=2``
    (``GenMatrixFunc.cpp:280-309``, ``EPoint.cpp:1339-1362``, ``PPair.cpp``
    ``IsIdentical``/``GetIdenticalSign``). Only spin-0 fragments are
    supported here (``(-1)**(2*j) = +1`` is the only case implemented);
    declaring ``identical=True`` with a nonzero (or undeclared) fragment
    spin raises, and so does declaring it for mismatched species
    (``mass1 != mass2`` or ``z1 != z2``), mirroring AZURE2's
    ``PPair::IsIdentical`` criteria (``src/PPair.cpp:38-43``: matching Z,
    mass, spin, parity and excitation energy).

    Spins/parities/energies do *not* enter the Coulomb tables, so they
    leave the on-disk cache key unchanged.
    """

    mass1: float
    mass2: float
    z1: int
    z2: int
    radius: float
    spin1: float | None = None
    parity1: int | None = None
    spin2: float | None = None
    parity2: int | None = None
    separation_energy: float = 0.0
    excitation_energy: float = 0.0
    closed_channel: str = "zero"
    name: str | None = None
    identical: bool = False

    def __post_init__(self):
        if self.closed_channel != "zero":
            raise ValueError(
                f"closed_channel={self.closed_channel!r} is not supported; "
                "only 'zero' is allowed (P_c = 0 below threshold per "
                "Lane & Thomas, Rev. Mod. Phys., 1958, Eq. II.4.4a)")
        if self.identical:
            if self.spin1 is None or self.spin2 is None:
                raise ValueError(
                    "identical=True requires spin1/spin2 declared as 0.0 "
                    "(the Mott identical-particle sign (-1)**(2*j) is only "
                    "implemented for j=0 here); leave identical=False if "
                    "the fragment spins are unknown/irrelevant")
            if self.spin1 != 0.0 or self.spin2 != 0.0:
                raise ValueError(
                    "identical=True is only supported for spin-0 fragments "
                    "(the Mott identical-particle sign (-1)**(2*j) is only "
                    "implemented for j=0 here); declare spin1=spin2=0.0, or "
                    "leave identical=False")
            if not math.isclose(self.mass1, self.mass2) or self.z1 != self.z2:
                raise ValueError(
                    "identical=True requires matching species: mass1 == "
                    "mass2 and z1 == z2 (mirrors AZURE2 PPair::IsIdentical's "
                    f"criteria); got mass1={self.mass1!r}, "
                    f"mass2={self.mass2!r}, z1={self.z1!r}, z2={self.z2!r}")
            if self.parity1 != self.parity2:
                raise ValueError(
                    "identical=True requires matching parities: "
                    "parity1 == parity2 (mirrors AZURE2 PPair::IsIdentical's "
                    f"criteria); got parity1={self.parity1!r}, "
                    f"parity2={self.parity2!r}")

    @property
    def mu(self) -> float:
        """Reduced mass in MeV/c^2."""
        return self.mass1 * self.mass2 / (self.mass1 + self.mass2) * AMU

    @property
    def i1i2_factor(self) -> float | None:
        """Spin statistical factor (2 I1 + 1)(2 I2 + 1), or None if unset.

        The THM cross section folds this reaction-constant factor into the
        reaction normalisation (see ``docs/SPIN_FORMALISM.md``); it is
        exposed only for documentation.
        """
        if self.spin1 is None or self.spin2 is None:
            return None
        return (2 * self.spin1 + 1) * (2 * self.spin2 + 1)

    def k(self, e):
        """Wave number (fm^-1) for channel energy ``e`` (MeV), complex below
        threshold (principal branch)."""
        return np.sqrt(2 * self.mu * np.asarray(e, dtype=complex)) / HBARC

    def eta(self, e):
        """Sommerfeld parameter (complex below threshold)."""
        return ALPHA_FS * self.z1 * self.z2 * self.mu / (HBARC * self.k(e))

    def kappa(self, e):
        """|k| for bound (negative) channel energies, fm^-1."""
        return np.sqrt(2 * self.mu * np.abs(e)) / HBARC

    def eta_bound(self, e):
        """Bound-state Sommerfeld parameter alpha Z1 Z2 mu / (hbar c kappa)."""
        return ALPHA_FS * self.z1 * self.z2 * self.mu / (HBARC * self.kappa(e))


@dataclass(frozen=True)
class Channel:
    """One partial channel c = (particle pair, orbital l, channel spin s)
    (AZURE2 ``AChannel``).

    ``s`` only labels otherwise-degenerate channels: the shift and
    penetrability depend on the pair kinematics and ``l`` alone, but a
    level may carry different reduced widths to channels differing only in
    ``s``.  Usually assembled by the model rather than built by hand.
    """

    pair: Pair
    l: int
    s: float = 0.0


@dataclass
class Level:
    """One R-matrix level (AZURE2 ``ALevel``), tagged with its J^pi.

    Parameters
    ----------
    jpi : str or (J, parity)
        ``"3/2+"``, ``"1-"`` ... or a ``(J, parity)`` pair.
    energy : float
        Resonance energy, interpreted in the model's ``energy_frame``
        (entrance c.m. by default, or compound-nucleus excitation).
    widths : dict
        ``{(pair, l): gamma}`` or ``{(pair, l, s): gamma}`` -- the
        reduced-width amplitude (MeV^1/2) in each channel the level couples
        to.  Channels not listed have zero width.
    label : str or None
        Optional name used for the parameter labels.
    boundary_level : bool
        Marks the level whose S_c(E_R) sets the boundary value of the
        transfer amplitude M (and, in formal mode, the level-matrix
        boundary constant) when the model uses ``M_boundary="ref-level"``.
        Exactly one level per multi-level J^pi group must carry it then;
        with any other ``M_boundary`` value a flag is an error.
    interference : bool or None
        ``None`` (default) inherits the model's global ``interference``
        flag; ``False`` makes this level an isolated single-level group
        (incoherent with every other level, even of the same J^pi),
        ``True`` makes it interfere whatever the global flag.
    interference_group : str or None
        Tag splitting one J^pi into separately interfering sets: levels of
        the same J^pi with the same tag share a level matrix, different
        tags are mutually incoherent.  A tag implies interference (with
        ``interference=False`` it is a contradiction and an error).

    Interference membership is automatic and by default derives solely from
    J^pi (AZURE2 ``JGroup`` semantics): all levels sharing the same J^pi
    form one level matrix; levels with distinct J^pi never interfere.  The
    two optional fields above are the exception (see
    :func:`level_interferes`).
    """

    jpi: object
    energy: float
    widths: dict
    label: str | None = None
    boundary_level: bool = False
    interference: bool | None = None
    interference_group: str | None = None


def level_interferes(local, tag, default, what="level"):
    """Effective interference flag of one level: a tag implies ``True``
    (``ValueError`` together with ``local=False``), else the local flag if
    set, else the global ``default``."""
    if tag is not None:
        if local is False:
            raise ValueError(
                f"{what}: interference_group {tag!r} together with "
                "interference: false is a contradiction (a tag implies "
                "the level interferes)")
        return True
    return default if local is None else bool(local)


@dataclass
class Reaction:
    """One entrance -> exit physics definition (AZURE2 ``ESegment``, pure
    physics half only; the experimental record is :class:`mrmpy.spec.DataSet`).

    ``entrance``/``exit`` are :class:`Pair` objects; ``binding_energy`` is
    the binding energy of the Trojan-Horse nucleus, entering the entrance
    transfer-amplitude momentum ``p = sqrt(2 mu_in (E_in + binding_energy))``
    (required for ``observable="hoes"``, the default; ``None`` otherwise).
    Several reactions may share the same pairs/levels while measuring
    different entrance/exit combinations.  The experimental record for one
    measured curve on top of a reaction (normalisation, resolution, energy
    calibration, angle, data) is a :class:`~mrmpy.spec.DataSet`, declared
    independently -- several datasets may reference one reaction (e.g. two
    experiments of the same physical entrance -> exit combination).

    ``observable`` selects what ``MRMModel`` computes for this reaction:

    - ``"hoes"`` (default): the THM half-off-energy-shell cross section
      (arb. units); requires ``binding_energy``.
    - ``"sigma"``: the ordinary on-shell angle-integrated reaction cross
      section (barn); requires ``entrance != exit``.
    - ``"sfactor"``: the astrophysical S-factor (MeV b), derived from
      ``"sigma"``; same requirements as ``"sigma"``.
    - ``"dsigma"``: the differential cross section (barn/sr).
      ``entrance != exit`` is the reaction (Blatt-Biedenharn) branch;
      ``entrance == exit`` is elastic scattering (Coulomb amplitude +
      Rutherford interference + resonant/hard-sphere nuclear scattering,
      AZURE2's CT/IT/RT decomposition -- see ``MRMModel.dsigma_at_angle``).
      The c.m. angle is a per-dataset quantity (``DataSet.angle``),
      not declared here -- several datasets at different angles may
      reference one ``dsigma`` reaction.

    Any observable other than ``"hoes"`` additionally requires the
    entrance pair's fragment spins (``spin1``/``spin2``) to be declared
    (the explicit ``1/((2I1+1)(2I2+1))`` statistical factor of the
    on-shell cross section).
    """

    entrance: Pair
    exit: Pair
    binding_energy: float | None = None
    label: str | None = None
    observable: str = "hoes"

    def __post_init__(self):
        if self.observable not in ("hoes", "sigma", "sfactor", "dsigma"):
            raise ValueError(
                "observable must be 'hoes', 'sigma', 'sfactor' or 'dsigma'")

        if self.observable == "hoes":
            if self.binding_energy is None:
                raise ValueError("observable='hoes' requires binding_energy")
            if not math.isfinite(self.binding_energy) or self.binding_energy <= 0:
                raise ValueError(
                    "observable='hoes' requires binding_energy > 0 "
                    f"(got {self.binding_energy!r})")
            return

        # on-shell observables: binding_energy is a hoes-only field (a
        # stray copy-paste from a hoes reaction must fail loudly, not be
        # silently ignored)
        if self.binding_energy is not None:
            raise ValueError(
                f"observable={self.observable!r} forbids binding_energy "
                "(it is a hoes-only field)")

        # on-shell observables: entrance-pair spins must be declared
        if self.entrance.spin1 is None or self.entrance.spin2 is None:
            ent_name = (self.entrance.name if self.entrance.name is not None
                       else repr(self.entrance))
            raise ValueError(
                f"observable={self.observable!r}: entrance pair "
                f"{ent_name!r} must declare fragment spins "
                "(spin1/spin2) for the on-shell statistical factor")

        if self.observable in ("sigma", "sfactor"):
            if self.entrance == self.exit:
                raise ValueError(
                    f"observable={self.observable!r} requires "
                    "entrance != exit")


# ---------------------------------------------------------------------------
# internal: assembled J^pi groups (not user-facing)
# ---------------------------------------------------------------------------
@dataclass
class _GLevel:
    """A level inside an assembled :class:`JGroup`: ``er`` in the internal
    (entrance-c.m.) frame and ``gammas`` aligned to the group channels."""

    er: float
    gammas: tuple
    name: str = ""


@dataclass
class JGroup:
    """An assembled set of interfering levels sharing (J, parity) -- one
    R-matrix level matrix, one per distinct J^pi.  Built by the model from
    the flat :class:`Level` list; not part of the public API."""

    jr: float
    parity: int | None
    channels: list  # list[Channel]
    levels: list  # list[_GLevel]
    label: str | None = None
    #: pre-stacked per-group channel arrays populated by ``MRMModel._build_tables``
    #: (shape ``(nE, nc)`` real ``S``/``P`` for nl=1 and augmented complex128
    #: BLAS tables for nl>=2)
    S_stack: np.ndarray | None = field(default=None, init=False, repr=False)
    P_stack: np.ndarray | None = field(default=None, init=False, repr=False)
    L_stack: np.ndarray | None = field(default=None, init=False, repr=False)
    L_aug_base: np.ndarray | None = field(default=None, init=False, repr=False)
    L_aug_T_base: np.ndarray | None = field(default=None, init=False, repr=False)


# ---------------------------------------------------------------------------
# J^pi parsing and angular-momentum / parity selection rules
# ---------------------------------------------------------------------------
def parse_jpi(jpi):
    """Parse ``"3/2+"``/``"1-"``/``(J, parity)`` into ``(J: float,
    parity: int|None)``."""
    if isinstance(jpi, (tuple, list)):
        J, parity = jpi
        return float(J), (None if parity is None else int(parity))
    s = str(jpi).strip()
    parity = None
    if s and s[-1] in "+-":
        parity = 1 if s[-1] == "+" else -1
        s = s[:-1]
    J = float(s.split("/")[0]) / float(s.split("/")[1]) if "/" in s else float(s)
    return J, parity


def _triangle(a: float, b: float, c: float) -> bool:
    """True iff |a - b| <= c <= a + b and a + b + c is an integer."""
    n = a + b + c
    return (abs(n - round(n)) <= _HALF_INT_TOL
            and _triangle_ok(*(round(2 * x) for x in (a, b, c))))


def channel_allowed(jr: float, parity: int, pair: Pair,
                    l: int, s: float) -> bool:
    """Whether a partial channel (l, s) can couple to spin/parity J^pi.

    Requires the pair's fragment spins/parities; returns ``True``
    (validation skipped) if either fragment spin is unset.  The three
    rules are the channel-spin triangle |I1-I2| <= s <= I1+I2, the total-J
    triangle |l-s| <= J <= l+s, and parity pi1 pi2 (-1)^l = pi(J^pi).
    Odd l is also excluded on an identical spin-0 pair (Bose exchange
    symmetry).
    """
    if pair.spin1 is None or pair.spin2 is None:
        return True
    if not _triangle(pair.spin1, pair.spin2, s):
        return False
    if not _triangle(l, s, jr):
        return False
    if parity is not None and pair.parity1 is not None \
            and pair.parity2 is not None:
        if pair.parity1 * pair.parity2 * (-1) ** l != parity:
            return False
    if pair.identical and l % 2:
        return False
    return True


def allowed_channels(jr: float, parity: int, pair: Pair, l_max: int = 6):
    """All :class:`Channel` of ``pair`` allowed for J^pi up to ``l_max``."""
    out = []
    if pair.spin1 is None or pair.spin2 is None:
        return out
    smin = abs(pair.spin1 - pair.spin2)
    smax = pair.spin1 + pair.spin2
    s = smin
    while s <= smax + _HALF_INT_TOL:
        for l in range(l_max + 1):
            if channel_allowed(jr, parity, pair, l, s):
                out.append(Channel(pair, l, s))
        s += 1.0
    return out


# ---------------------------------------------------------------------------
# Coulomb shift / penetrability tables
# ---------------------------------------------------------------------------
def _clamp_e(e: float) -> float:
    """Clamp a channel energy closer to threshold than ``_E_ZERO`` away
    from zero while preserving sign (mpmath evaluations are singular at
    exact zero): negative values clamp to ``-_E_ZERO`` (staying on the
    bound Whittaker branch), zero and positive values clamp to ``+_E_ZERO``."""
    if abs(e) < _E_ZERO:
        return -_E_ZERO if e < 0 else _E_ZERO
    return e


def default_cache_dir() -> str:
    """Directory of the on-disk tables cache when none is given."""
    return os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")),
        "mrmpy")


def _shift_at(pair: Pair, l: int, e: float) -> float:
    """Shift function S_l at channel energy ``e`` (Whittaker for e < 0)."""
    e = _clamp_e(e)
    if e > 0:
        k = float(np.real(pair.k(e)))
        eta = float(np.real(pair.eta(e)))
        return coulomb.shift_open(l, k, eta, pair.radius)
    return coulomb.shift_bound(l, pair.kappa(e), pair.eta_bound(e),
                               pair.radius)


def _penetration_at(pair: Pair, l: int, e: float) -> float:
    """Penetrability P_l at channel energy ``e`` (0.0 at or below threshold,
    Lane & Thomas, Rev. Mod. Phys., 1958, Eq. II.4.4a)."""
    if e <= 0.0:
        return 0.0
    e = _clamp_e(e)
    k = float(np.real(pair.k(e)))
    eta = float(np.real(pair.eta(e)))
    return coulomb.penetration(l, k, eta, pair.radius)


def _phase_at(pair: Pair, l: int, e: float) -> float:
    """Hard-sphere Coulomb phase phi_l at channel energy ``e``; exactly
    ``0.0`` at or below threshold (on-shell phases are only defined for
    E > 0 -- unlike S_l/P_l there is no below-threshold continuation).
    Just above threshold, ``e`` is clamped up to ``_E_ZERO`` before the
    mpmath evaluation, the same near-zero handling ``_penetration_at``
    uses."""
    if e <= 0.0:
        return 0.0
    e = _clamp_e(e)
    k = float(np.real(pair.k(e)))
    eta = float(np.real(pair.eta(e)))
    return coulomb.hard_sphere_phase(l, k, eta, pair.radius)


class ChannelTables:
    """Precomputed S_l(E) and P_l(E) for one pair.

    ``e_grid`` is the (channel-frame) energy grid on which the cross
    section is evaluated; ``b_grid`` is a wider grid for the smooth
    interpolant of S_l used to evaluate boundary constants B = S_l(E_R) at
    arbitrary resonance energies.  Building requires many mpmath
    evaluations and is cached on disk (keyed by pair kinematics and grids).
    """

    def __init__(self, pair: Pair, ls, e_grid, b_grid,
                 cache: bool = True, cache_dir: str | None = None):
        self.pair = pair
        self.ls = sorted(set(int(l) for l in ls))
        self.e_grid = np.asarray(e_grid, dtype=float)
        self.b_grid = np.asarray(b_grid, dtype=float)
        self.PHI = None  # hard-sphere phases, tabulated lazily

        data = None
        if cache:
            path = self._tables_cache_path(cache_dir, _CACHE_VERSION,
                                           True, "")
            data = self._load_npz_cache(path)
        if data is None:
            data = self._build()
            if cache:
                self._save_npz_cache(data, path)

        self.S = {l: data[f"S_{l}"] for l in self.ls}
        self.P = {l: data[f"P_{l}"] for l in self.ls}
        self._S_spline = {
            l: CubicSpline(self.b_grid, data[f"Sb_{l}"]) for l in self.ls
        }

    # ------------------------------------------------------------------
    def _check_b_range(self, e) -> None:
        if np.any(np.asarray(e) < self.b_grid[0]) or \
                np.any(np.asarray(e) > self.b_grid[-1]):
            raise ValueError(
                f"channel energy {e} outside the boundary-interpolant range "
                f"[{self.b_grid[0]:.4f}, {self.b_grid[-1]:.4f}] MeV; widen "
                "er_bounds (and constrain the MCMC prior on the resonance "
                "energies accordingly)")

    def shift_interp(self, l: int, e):
        """Smooth interpolant of S_l(E), for boundary constants B = S_l(E_R).

        Raises if ``e`` is outside the precomputed boundary grid (a silent
        spline extrapolation would corrupt an MCMC likelihood)."""
        self._check_b_range(e)
        return self._S_spline[l](e)

    def shift_interp_deriv(self, l: int, e):
        """Derivative dS_l/dE of the shift-function interpolant."""
        self._check_b_range(e)
        return self._S_spline[l](e, 1)

    def shift_exact(self, l: int, e: float) -> float:
        """Exact (mpmath) S_l(E); slow, for post-processing only."""
        return _shift_at(self.pair, l, e)

    def penetration_exact(self, l: int, e: float) -> float:
        """Exact (mpmath) P_l(E) (0.0 at/below threshold); slow, post-processing."""
        return _penetration_at(self.pair, l, e)

    # ------------------------------------------------------------------
    def _build(self) -> dict:
        if not self.ls:
            return {}
        n_e = self.e_grid.size
        n_b = self.b_grid.size
        mu = self.pair.mu
        r = self.pair.radius
        eta_num = ALPHA_FS * self.pair.z1 * self.pair.z2 * mu / HBARC
        two_mu = 2.0 * mu

        s_arr = {l: np.empty(n_e, dtype=float) for l in self.ls}
        p_arr = {l: np.empty(n_e, dtype=float) for l in self.ls}
        for i, e in enumerate(self.e_grid):
            ef = float(e)
            ec = _clamp_e(ef)
            if ec > 0.0:
                k = math.sqrt(two_mu * ec) / HBARC
                eta = eta_num / k
                s_map, p_map, _ = coulomb.coulomb_open_all_l(
                    self.ls, k, eta, r, need_phi=False
                )
                for l in self.ls:
                    s_arr[l][i] = s_map[l]
                    p_arr[l][i] = 0.0 if ef <= 0.0 else p_map[l]
            else:
                kappa = math.sqrt(two_mu * abs(ec)) / HBARC
                eta_b = eta_num / kappa
                s_map = coulomb.shift_bound_all_l(self.ls, kappa, eta_b, r)
                for l in self.ls:
                    s_arr[l][i] = s_map[l]
                    p_arr[l][i] = 0.0

        sb_arr = {l: np.empty(n_b, dtype=float) for l in self.ls}
        for i, e in enumerate(self.b_grid):
            ec = _clamp_e(float(e))
            if ec > 0.0:
                k = math.sqrt(two_mu * ec) / HBARC
                eta = eta_num / k
                s_map, _, _ = coulomb.coulomb_open_all_l(
                    self.ls, k, eta, r, need_phi=False
                )
            else:
                kappa = math.sqrt(two_mu * abs(ec)) / HBARC
                eta_b = eta_num / kappa
                s_map = coulomb.shift_bound_all_l(self.ls, kappa, eta_b, r)
            for l in self.ls:
                sb_arr[l][i] = s_map[l]

        data = {}
        for l in self.ls:
            data[f"S_{l}"] = s_arr[l]
            data[f"P_{l}"] = p_arr[l]
            data[f"Sb_{l}"] = sb_arr[l]
        return data

    # ------------------------------------------------------------------
    # shared npz-cache plumbing, parameterized by version/suffix/whether
    # the key hashes b_grid; used by the S/P, PHI phase and C_l caches.
    def _tables_cache_key(self, version: int, include_b_grid: bool,
                          extra=None) -> str:
        ident = {
            "version": version,
            "dps": coulomb.DPS,
            "channel": [self.pair.mass1, self.pair.mass2,
                        self.pair.z1, self.pair.z2, self.pair.radius],
            "ls": self.ls,
        }
        h = hashlib.sha256(json.dumps(ident).encode())
        h.update(self.e_grid.tobytes())
        if include_b_grid:
            h.update(self.b_grid.tobytes())
        if extra is not None:
            # only the C_l cache passes extra: the S/P and PHI keys are
            # unchanged
            h.update(json.dumps(extra).encode())
        return h.hexdigest()[:24]

    def _tables_cache_path(self, cache_dir: str | None, version: int,
                           include_b_grid: bool, suffix: str,
                           extra=None) -> str:
        if cache_dir is None:
            cache_dir = default_cache_dir()
        os.makedirs(cache_dir, exist_ok=True)
        key = self._tables_cache_key(version, include_b_grid, extra)
        return os.path.join(cache_dir, f"tables_{key}{suffix}.npz")

    @staticmethod
    def _load_npz_cache(path: str):
        if not os.path.exists(path):
            return None
        try:
            with np.load(path) as f:
                return {k: f[k] for k in f.files}
        except (zipfile.BadZipFile, EOFError, OSError, ValueError):
            # corrupt or partially written file (e.g. an interrupted
            # build): treat as a cache miss and rebuild
            return None

    @staticmethod
    def _save_npz_cache(data: dict, path: str) -> None:
        # write to a temp file, then rename: the rename is atomic, so a
        # concurrent reader (e.g. another pool worker building the same
        # model) never sees a half-written archive
        tmp = f"{path}.tmp.{os.getpid()}"
        try:
            with open(tmp, "wb") as f:
                np.savez(f, **data)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    # ------------------------------------------------------------------
    def _cache_key(self) -> str:
        return self._tables_cache_key(_CACHE_VERSION, include_b_grid=True)

    # ------------------------------------------------------------------
    # PHI (hard-sphere Coulomb phase) tables -- lazy, separate disk cache
    # ------------------------------------------------------------------
    def ensure_phases(self, cache: bool = True,
                       cache_dir: str | None = None) -> None:
        """Lazily tabulate ``PHI[l] = atan2(F_l, G_l)`` on ``e_grid`` (0.0
        at/below threshold), needed only for on-shell differential-cross-
        section / elastic-scattering phases (not by the HOES branch, so
        not built by ``__init__``).

        Idempotent (a second call is a no-op once ``self.PHI`` exists).
        Cached on disk separately from the S/P tables, at
        ``tables_<phase_key>_phi.npz`` (own hash, own
        ``_PHASE_CACHE_VERSION``) -- the S/P cache file, its
        ``_cache_key``/``_CACHE_VERSION`` and everything built by
        ``__init__`` are entirely untouched by this method.
        """
        if self.PHI is not None:
            return
        data = None
        if cache:
            path = self._tables_cache_path(cache_dir, _PHASE_CACHE_VERSION,
                                           False, "_phi")
            data = self._load_npz_cache(path)
        if data is None:
            data = self._build_phases()
            if cache:
                self._save_npz_cache(data, path)
        self.PHI = {l: data[f"PHI_{l}"] for l in self.ls}

    def _build_phases(self) -> dict:
        if not self.ls:
            return {}
        n_e = self.e_grid.size
        mu = self.pair.mu
        r = self.pair.radius
        eta_num = ALPHA_FS * self.pair.z1 * self.pair.z2 * mu / HBARC
        two_mu = 2.0 * mu

        phi_arr = {l: np.zeros(n_e, dtype=float) for l in self.ls}
        for i, e in enumerate(self.e_grid):
            ef = float(e)
            if ef <= 0.0:
                continue
            ec = _clamp_e(ef)
            k = math.sqrt(two_mu * ec) / HBARC
            eta = eta_num / k
            _, _, phi_map = coulomb.coulomb_open_all_l(
                self.ls, k, eta, r, need_phi=True
            )
            for l in self.ls:
                phi_arr[l][i] = phi_map[l]
        return {f"PHI_{l}": phi_arr[l] for l in self.ls}

    # ------------------------------------------------------------------
    # C_l (Coulomb external term of the THM transfer amplitude) -- on
    # demand, separate disk cache
    # ------------------------------------------------------------------
    def coulomb_term(self, binding_energy: float, cache: bool = True,
                     cache_dir: str | None = None) -> dict:
        """``{l: C_l}`` on ``e_grid`` (complex) for a HOES reaction with
        this entrance pair and ``binding_energy``; see
        :func:`mrmpy.coulomb.coulomb_term` (a diagnostic, off in
        calculations).  0 where E + binding_energy <= 0.

        Neutral pair: zeros, nothing computed, no file.  Otherwise C_l is
        evaluated on uniform nodes (``_C_NODES_PER_MEV``, ``_C_MIN_NODES``)
        spanning the grid points with E + binding_energy >= _C_MIN_EPLUSB
        (continued as p^l below that, see ``_C_MIN_EPLUSB``), with the
        surface value L = S + iP from ``_shift_at``/``_penetration_at``
        (S alone below threshold), and splined (``CubicSpline``) onto
        ``e_grid``.  The node values are cached at
        ``tables_<key>_coul.npz`` (own ``_COUL_CACHE_VERSION``; the key
        adds binding_energy and the nodes to the usual inputs); the S/P
        and PHI caches are untouched.
        """
        n_e = self.e_grid.size
        ok = self.e_grid + binding_energy > 0
        if self.pair.z1 * self.pair.z2 == 0 or not ok.any():
            return {l: np.zeros(n_e, dtype=complex) for l in self.ls}
        lo = max(float(self.e_grid[ok].min()),
                 -binding_energy + _C_MIN_EPLUSB)
        hi = float(self.e_grid.max())
        n = max(_C_MIN_NODES, math.ceil(_C_NODES_PER_MEV * (hi - lo)) + 1)
        nodes = np.linspace(lo, hi, n)
        nodes = nodes[np.abs(nodes) >= _C_THRESHOLD_SKIP]
        extra = {"binding_energy": float(binding_energy),
                 "nodes": [lo, hi, n], "min_eplusb": _C_MIN_EPLUSB}
        path = self._tables_cache_path(cache_dir, _COUL_CACHE_VERSION,
                                       False, "_coul", extra)
        data = self._load_npz_cache(path) if cache else None
        if data is None:
            data = {}
            for l in self.ls:
                vals = []
                for e in nodes:
                    L = _shift_at(self.pair, l, e)
                    if e > 0:
                        L = L + 1j * _penetration_at(self.pair, l, e).real
                    vals.append(coulomb.coulomb_term(
                        l, e, binding_energy, self.pair.mu,
                        self.pair.z1 * self.pair.z2, self.pair.radius, L))
                data[f"C_{l}"] = np.array(vals, dtype=complex)
            if cache:
                self._save_npz_cache(data, path)
        # grid points below the first node (0 < E + b < _C_MIN_EPLUSB):
        # C_l(first node) * (p / p_node)^l
        low = ok & (self.e_grid < nodes[0])
        pratio = np.sqrt((self.e_grid[low] + binding_energy)
                         / (nodes[0] + binding_energy))
        spl = ok & ~low
        out = {}
        for l in self.ls:
            c = np.zeros(n_e, dtype=complex)
            c[spl] = CubicSpline(nodes, data[f"C_{l}"])(self.e_grid[spl])
            c[low] = data[f"C_{l}"][0] * pratio ** l
            # O_l is real below threshold, so is C_l (the spline would
            # carry round-off imaginary parts from the nodes above)
            c[self.e_grid < 0] = c[self.e_grid < 0].real
            out[l] = c
        return out
