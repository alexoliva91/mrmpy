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
import os
import zipfile
from dataclasses import dataclass

import numpy as np

from . import coulomb
from .constants import ALPHA_FS, AMU, HBARC

#: energies closer to threshold than this are evaluated at +1e-7 MeV,
#: mirroring the notebook's Piecewise definition at E == 0
_E_ZERO = 1e-7

#: bump on any change that alters the numerical content of the cached
#: tables without changing the key inputs (e.g. ``_E_ZERO`` above, or
#: ``_EPS_B`` / the hypergeometric expressions in ``coulomb.py``) --
#: otherwise stale on-disk tables are served silently
_CACHE_VERSION = 1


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
    reaction Q-value is ``S_in - S_exit``).  ``closed_channel`` chooses the
    below-threshold penetrability: ``"continue"`` (analytic continuation)
    or ``"zero"`` (P = 0 below threshold, the usual AZURE2 convention).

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
    closed_channel: str = "continue"
    name: str | None = None

    def __post_init__(self):
        if self.closed_channel not in ("continue", "zero"):
            raise ValueError("closed_channel must be 'continue' or 'zero'")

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
        threshold (principal branch, as Mathematica)."""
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
    group : str or None
        Interference tag.  ``None`` (default) -> the level is independent
        (its own single-level matrix).  Levels sharing the same non-None
        tag interfere through one level matrix; they must share J^pi.
    scale : float
        Fixed multiplicative factor on this level's group contribution.
    label : str or None
        Optional name used for the parameter labels.
    """

    jpi: object
    energy: float
    widths: dict
    group: str | None = None
    scale: float = 1.0
    label: str | None = None


@dataclass
class Reaction:
    """One measured entrance -> exit cross section (AZURE2 ``ESegment``).

    ``entrance``/``exit`` are :class:`Pair` objects; ``binding_energy`` is
    the binding energy of the Trojan-Horse nucleus, entering the entrance
    form-factor momentum ``p = sqrt(2 mu_in (E_in + binding_energy))``.
    Several reactions may share the same pairs/levels while measuring
    different entrance/exit combinations, each with its own normalisation
    and resolution.

    ``smear_limits`` is either one ``(lo, hi)`` integration window or a
    list of windows; the smeared cross section is the sum of the Gaussian
    convolution over each window (e.g. two windows splitting the
    convolution around an excluded grid point).
    """

    entrance: Pair
    exit: Pair
    binding_energy: float
    norm: float = 1.0
    sigma_res: float = 0.0
    smear_limits: tuple | list | None = None
    smear_extrapolate: bool = False
    label: str | None = None

    def __post_init__(self):
        if self.smear_limits is not None:
            lims = list(self.smear_limits)
            if len(lims) == 2 and np.isscalar(lims[0]):
                lims = [tuple(lims)]  # a single (lo, hi) window
            self.smear_limits = [tuple(w) for w in lims]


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
    """An assembled set of interfering levels sharing (J, parity) and a
    channel list -- one R-matrix level matrix.  Built by the model from the
    flat :class:`Level` list; not part of the public API."""

    jr: float
    parity: int | None
    channels: list  # list[Channel]
    levels: list  # list[_GLevel]
    scale: float = 1.0
    label: str | None = None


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


def _triangle(a: float, b: float, c: float, tol: float = 1e-9) -> bool:
    """True iff |a - b| <= c <= a + b (with half-integer tolerance)."""
    return (abs(a - b) - tol) <= c <= (a + b + tol)


def channel_allowed(jr: float, parity: int, pair: Pair,
                    l: int, s: float) -> bool:
    """Whether a partial channel (l, s) can couple to spin/parity J^pi.

    Requires the pair's fragment spins/parities; returns ``True``
    (validation skipped) if either fragment spin is unset.  The three
    rules are the channel-spin triangle |I1-I2| <= s <= I1+I2, the total-J
    triangle |l-s| <= J <= l+s, and parity pi1 pi2 (-1)^l = pi(J^pi).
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
    return True


def allowed_channels(jr: float, parity: int, pair: Pair, l_max: int = 6):
    """All :class:`Channel` of ``pair`` allowed for J^pi up to ``l_max``."""
    out = []
    if pair.spin1 is None or pair.spin2 is None:
        return out
    smin = abs(pair.spin1 - pair.spin2)
    smax = pair.spin1 + pair.spin2
    s = smin
    while s <= smax + 1e-9:
        for l in range(l_max + 1):
            if channel_allowed(jr, parity, pair, l, s):
                out.append(Channel(pair, l, s))
        s += 1.0
    return out


# ---------------------------------------------------------------------------
# Coulomb shift / penetrability tables (unchanged; cache key untouched)
# ---------------------------------------------------------------------------
def _shift_at(pair: Pair, l: int, e: float) -> float:
    """Shift function S_l at channel energy ``e`` (Whittaker for e < 0)."""
    if abs(e) < _E_ZERO:
        e = _E_ZERO
    if e > 0:
        k = float(np.real(pair.k(e)))
        eta = float(np.real(pair.eta(e)))
        return coulomb.shift_open(l, k, eta, pair.radius)
    return coulomb.shift_bound(l, pair.kappa(e), pair.eta_bound(e),
                               pair.radius)


def _penetration_at(pair: Pair, l: int, e: float) -> complex:
    """Penetrability P_l at channel energy ``e`` (imaginary for e < 0)."""
    if abs(e) < _E_ZERO:
        e = _E_ZERO
    k = complex(pair.k(e))
    eta = complex(pair.eta(e))
    return coulomb.penetration(l, k, eta, pair.radius)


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
        from scipy.interpolate import CubicSpline

        self.pair = pair
        self.ls = sorted(set(int(l) for l in ls))
        self.e_grid = np.asarray(e_grid, dtype=float)
        self.b_grid = np.asarray(b_grid, dtype=float)

        data = self._load_cache(cache_dir) if cache else None
        if data is None:
            data = self._build()
            if cache:
                self._save_cache(data, cache_dir)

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

    def penetration_exact(self, l: int, e: float) -> complex:
        """Exact (mpmath) P_l(E); slow, for post-processing only."""
        return _penetration_at(self.pair, l, e)

    # ------------------------------------------------------------------
    def _build(self) -> dict:
        data = {}
        for l in self.ls:
            data[f"S_{l}"] = np.array(
                [_shift_at(self.pair, l, e) for e in self.e_grid])
            data[f"P_{l}"] = np.array(
                [_penetration_at(self.pair, l, e) for e in self.e_grid],
                dtype=complex)
            data[f"Sb_{l}"] = np.array(
                [_shift_at(self.pair, l, e) for e in self.b_grid])
        return data

    # ------------------------------------------------------------------
    def _cache_key(self) -> str:
        ident = {
            "version": _CACHE_VERSION,
            "dps": coulomb.DPS,
            "channel": [self.pair.mass1, self.pair.mass2,
                        self.pair.z1, self.pair.z2, self.pair.radius],
            "ls": self.ls,
        }
        h = hashlib.sha256(json.dumps(ident).encode())
        h.update(self.e_grid.tobytes())
        h.update(self.b_grid.tobytes())
        return h.hexdigest()[:24]

    def _cache_path(self, cache_dir: str | None) -> str:
        if cache_dir is None:
            cache_dir = os.path.join(
                os.environ.get("XDG_CACHE_HOME",
                               os.path.expanduser("~/.cache")), "mrmpy")
        os.makedirs(cache_dir, exist_ok=True)
        return os.path.join(cache_dir, f"tables_{self._cache_key()}.npz")

    def _load_cache(self, cache_dir: str | None):
        path = self._cache_path(cache_dir)
        if not os.path.exists(path):
            return None
        try:
            with np.load(path) as f:
                return {k: f[k] for k in f.files}
        except (zipfile.BadZipFile, EOFError, OSError, ValueError):
            # corrupt or partially written file (e.g. an interrupted
            # build): treat as a cache miss and rebuild
            return None

    def _save_cache(self, data: dict, cache_dir: str | None) -> None:
        # write to a temp file, then rename: the rename is atomic, so a
        # concurrent reader (e.g. another pool worker building the same
        # model) never sees a half-written archive
        path = self._cache_path(cache_dir)
        tmp = f"{path}.tmp.{os.getpid()}"
        try:
            with open(tmp, "wb") as f:
                np.savez(f, **data)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
