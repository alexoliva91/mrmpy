"""Modified R-matrix model of the THM half-off-energy-shell cross section.

Implements the modified R-matrix formalism of Mukhamedzhanov et al. for
resonant sub-Coulomb transfer reactions measured with the Trojan Horse
Method (THM).  The user declares :class:`~mrmpy.channels.Pair`s,
:class:`~mrmpy.channels.Level`s (each tagged with its J^pi and the reduced
widths of the channels it couples to) and :class:`~mrmpy.channels.Reaction`s
(measured entrance->exit cross sections); ``MRMModel`` assembles the J^pi
level matrices (AZURE2-style).  Levels interfere only if they share a
``group`` tag (and J^pi); otherwise each is its own single-level matrix.

For one J^pi group the level matrix is

    (A^-1)_{lm}(E) = (E_l - E) delta_{lm}
        - sum_c gamma_{lc} gamma_{mc} (S_c(E) - B_c + i P_c(E))

(formal; the Brune form replaces the bracket by Brune's energy-dependent
S-tilde matrices).  For a measured entrance -> exit reaction the THM HOES
cross section is

    sigma(E) = sum_groups scale (2J+1) (k_f/mu_f)
                 sum_{c_exit} 2 P_{c_exit}(E)
                 sum_{s_in} | sum_{lm} gamma_{l c_exit} A_{lm}(E)
                       sum_{c_in in s_in} gamma_{m c_in} M_{l(c_in)}(E) |^2

coherent over levels and over entrance partial waves sharing one channel
spin (each entrance channel carries its own transfer form factor M_l),
incoherent over distinct entrance channel spins, exit channels and J^pi
groups.  See ``docs/SPIN_FORMALISM.md`` for the spin conventions.

The entrance penetrability of conventional R-matrix is *replaced* by the
THM transfer form factor M_l(E) = (B-1) j_l(rho) - rho dj_l/drho with
rho = sqrt(2 mu_in (E_in + binding_energy)) r_in / hbar c.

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

import numpy as np
from scipy.special import spherical_jn

from .channels import (Channel, ChannelTables, JGroup, Level, Pair, Reaction,
                       _GLevel, channel_allowed, parse_jpi)
from .constants import HBARC
from .smear import smear_gaussian

#: forward finite-difference step for d(j_l)/d(rho) and dS/dE (as the notebook)
_FD_STEP = 1e-6


def _norm_wkey(wkey):
    """Normalise a width-dict key to ``(pair, l, s)`` (s default 0.0)."""
    if len(wkey) == 2:
        pair, l = wkey
        s = 0.0
    else:
        pair, l, s = wkey
    return pair, int(l), float(s)


def _jpi_str(J: float, parity) -> str:
    body = f"{int(round(2 * J))}/2" if abs(2 * J - round(2 * J)) < 1e-9 and \
        round(2 * J) % 2 else f"{int(round(J))}"
    suff = "" if parity is None else ("+" if parity > 0 else "-")
    return body + suff


def _pair_label(pair: Pair) -> str:
    return pair.name if pair.name is not None else f"z{pair.z1}-{pair.z2}"


# ---------------------------------------------------------------------------
# Brune S-tilde (per channel)
# ---------------------------------------------------------------------------
def _stilde(svals, ers, shift_interp, shift_interp_deriv):
    """Brune S-tilde matrix split as (const, slope): S~_ij(E)=const+slope*E.

    PRC 66 (2002) 044611, Eq. 33.  ``shift_interp``/``shift_interp_deriv``
    are S(E), S'(E) callables used only on the degenerate diagonal limit.

    The same pairwise algebra appears in :func:`mrmpy.brune.physical_to_formal`
    (Eqs. 20-21) with a different degenerate-energy policy: here near-equal
    ``ers`` take the smooth S'(E) Taylor limit (an MCMC likelihood must stay
    continuous as two sampled energies cross), while the one-off parameter
    conversion refuses degenerate energies outright.
    """
    ers = np.asarray(ers, dtype=float)
    svals = np.asarray(svals, dtype=float)
    n = len(ers)
    const = np.diag(svals).astype(float).copy()
    slope = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            de = ers[i] - ers[j]
            if abs(de) < 1e-6:
                mid = 0.5 * (ers[i] + ers[j])
                sp = float(shift_interp_deriv(mid))
                sm = float(shift_interp(mid))
                slope[i, j] = sp
                const[i, j] = sm - mid * sp
            else:
                slope[i, j] = (svals[i] - svals[j]) / de
                const[i, j] = (ers[i] * svals[j] - ers[j] * svals[i]) / de
    return const, slope


class MRMModel:
    """Modified R-matrix forward model: theta -> HOES cross section.

    Parameters
    ----------
    levels : list[Level]
        The R-matrix levels; each carries its J^pi, energy, per-channel
        reduced widths and an optional interference ``group`` tag.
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
    vertex_boundary : "per_level" or "ref"
        Brune-only THM-form-factor boundary (see module docs).
    validate_channels : bool
        Reject channels violating the angular-momentum/parity selection
        rules (active when the pairs carry fragment spins).
    cache, cache_dir :
        Cache the (expensive) shift/penetrability tables on disk.
    """

    def __init__(self, levels, reactions, e_grid, energy_frame="cm",
                 er_bounds=(-1.0, 2.0), b_step=0.002,
                 parametrization="formal", vertex_boundary="per_level",
                 validate_channels=True, cache=True, cache_dir=None):
        if parametrization not in ("formal", "brune"):
            raise ValueError("parametrization must be 'formal' or 'brune'")
        if vertex_boundary not in ("per_level", "ref"):
            raise ValueError("vertex_boundary must be 'per_level' or 'ref'")
        if energy_frame not in ("cm", "excitation"):
            raise ValueError("energy_frame must be 'cm' or 'excitation'")

        if isinstance(reactions, Reaction):
            reactions = [reactions]
        self.reactions = list(reactions)
        if not self.reactions:
            raise ValueError("at least one Reaction is required")
        self.user_levels = list(levels)
        self.e_grid = np.asarray(e_grid, dtype=float)
        if self.e_grid.ndim != 1 or self.e_grid.size < 2 or \
                np.any(np.diff(self.e_grid) <= 0):
            raise ValueError("e_grid must be a strictly increasing 1-D array")
        self.parametrization = parametrization
        self.vertex_boundary = vertex_boundary
        self.energy_frame = energy_frame

        # reference entrance pair defines the internal entrance-c.m. frame
        ref = self.reactions[0].entrance
        self._ref = ref
        ref_shift = ref.separation_energy + ref.excitation_energy

        def offset(pair: Pair) -> float:
            return ref_shift - (pair.separation_energy
                                + pair.excitation_energy)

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

        # --- assemble J^pi groups (G2: independent unless a shared tag) ---
        self.groups, self._level_pos = _assemble_groups(
            self.user_levels, validate_channels)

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
        self.offsets = {p: offset(p) for p in pairs}

        # --- per-pair S/P tables on each pair's channel-frame grid ------
        ls_by_pair = {p: set() for p in pairs}
        for g in self.groups:
            for ch in g.channels:
                ls_by_pair[ch.pair].add(int(ch.l))
        self._ls_by_pair = ls_by_pair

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
            if p.closed_channel == "zero":
                closed = eg <= 0
                for l in ls:
                    self.P[p][l][closed] = 0.0

        # --- per-reaction THM form-factor ingredients / flux factor ----
        self._rxn_data = []
        for r in self.reactions:
            ent, ex = r.entrance, r.exit
            e_ent = self.e_grid + self.offsets[ent]
            if np.any(e_ent + r.binding_energy < 0):
                raise ValueError(
                    f"reaction {r.label!r}: entrance channel energy + "
                    "binding_energy is negative on part of e_grid, so the "
                    "half-off-shell momentum is undefined there; shrink the "
                    "grid or check binding_energy")
            rho = (np.sqrt(2 * ent.mu * (e_ent + r.binding_energy))
                   * ent.radius / HBARC)
            ent_ls = ls_by_pair[ent] or {0}
            jl = {l: spherical_jn(l, rho) for l in ent_ls}
            rho_djl = {l: rho * (spherical_jn(l, rho + _FD_STEP) - jl[l])
                       / _FD_STEP for l in ent_ls}
            # no flux below the exit threshold: clip instead of letting the
            # real sqrt turn closed-channel grid points into silent NaNs
            e_ex = self.e_grid + self.offsets[ex]
            kf = np.sqrt(2 * ex.mu * np.clip(e_ex, 0.0, None)) / HBARC
            self._rxn_data.append({"jl": jl, "rho_djl": rho_djl,
                                   "kf": kf, "mu_f": ex.mu})

    # ------------------------------------------------------------------
    # parameter vector: [ per group, per level: er, *gammas ] + per-rxn norm
    # ------------------------------------------------------------------
    @property
    def n_params(self) -> int:
        return sum(len(g.levels) * (1 + len(g.channels))
                   for g in self.groups) + len(self.reactions)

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
        for ri, r in enumerate(self.reactions):
            names.append(
                f"{r.label if r.label is not None else f'rxn{ri}'}.norm")
        return names

    def theta0(self) -> np.ndarray:
        theta = []
        for g in self.groups:
            for lv in g.levels:
                theta += [lv.er, *lv.gammas]
        theta += [r.norm for r in self.reactions]
        return np.array(theta, dtype=float)

    def _base(self, gi: int, li: int) -> int:
        base = 0
        for g in self.groups[:gi]:
            base += len(g.levels) * (1 + len(g.channels))
        nc = len(self.groups[gi].channels)
        return base + li * (1 + nc)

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

    def norm_index(self, reaction=0) -> int:
        ri = self._resolve_reaction(reaction)
        return (self.n_params - len(self.reactions)) + ri

    def _scatter(self, theta):
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (self.n_params,):
            raise ValueError(f"theta must have shape ({self.n_params},)")
        ers, gam, k = [], [], 0
        for g in self.groups:
            nc = len(g.channels)
            e = np.empty(len(g.levels))
            G = np.empty((len(g.levels), nc))
            for i in range(len(g.levels)):
                e[i] = theta[k] - self._eshift   # declared frame -> c.m.
                k += 1
                G[i] = theta[k:k + nc]
                k += nc
            ers.append(e)
            gam.append(G)
        return ers, gam, theta[k:]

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
    def _spin_weight(self, group: JGroup, rxn: Reaction) -> float:
        """Statistical weight (2J+1) (see spin note 2C). The reaction-
        constant 1/(J_a J_A) denominator is folded into ``norm``."""
        return 2 * group.jr + 1

    def _form_factor(self, reaction, l: int, b: float) -> np.ndarray:
        rd = self._rxn_data[self._resolve_reaction(reaction)]
        return (b - 1.0) * rd["jl"][l] - rd["rho_djl"][l]

    def _shift_at_er(self, pair: Pair, l: int, er: float) -> float:
        return float(self.tab[pair].shift_interp(l, er + self.offsets[pair]))

    def unsmeared(self, theta=None, reaction=0) -> np.ndarray:
        """Unsmeared, unnormalised HOES cross section for one reaction."""
        if theta is None:
            theta = self.theta0()
        ri = self._resolve_reaction(reaction)
        rxn = self.reactions[ri]
        rd = self._rxn_data[ri]
        ers_all, gam_all, _ = self._scatter(theta)
        e = self.e_grid
        nE = e.size
        brune = self.parametrization == "brune"
        sigma = np.zeros(nE)

        for g, ers, G in zip(self.groups, ers_all, gam_all):
            chans = g.channels
            nl, _ = G.shape

            ainv = np.zeros((nE, nl, nl), dtype=complex)
            for c, ch in enumerate(chans):
                tab = self.tab[ch.pair]
                off = self.offsets[ch.pair]
                S = tab.S[ch.l]
                P = self.P[ch.pair][ch.l]
                gg = np.outer(G[:, c], G[:, c])
                if brune:
                    svals = [self._shift_at_er(ch.pair, ch.l, er)
                             for er in ers]
                    const, slope = _stilde(
                        svals, ers + off,
                        lambda x, l=ch.l, t=tab: float(t.shift_interp(l, x)),
                        lambda x, l=ch.l, t=tab: float(
                            t.shift_interp_deriv(l, x)))
                    lc = ((S + 1j * P)[:, None, None]
                          - (const[None]
                             + slope[None] * (e + off)[:, None, None]))
                    ainv += -gg[None] * lc
                else:
                    b_c = self._shift_at_er(ch.pair, ch.l, ers[0])
                    lc = S - b_c + 1j * P
                    ainv += -gg[None] * lc[:, None, None]

            ainv[:, np.arange(nl), np.arange(nl)] += ers[None, :] - e[:, None]
            amat = (1.0 / ainv if nl == 1 else np.linalg.inv(ainv))

            # entrance vertices, coherent over entrance l, partitioned by
            # entrance channel spin s (incoherent across distinct s)
            vbys: dict = {}
            for c, ch in enumerate(chans):
                if ch.pair != rxn.entrance:
                    continue
                vertex = vbys.setdefault(ch.s, np.zeros((nl, nE),
                                                        dtype=complex))
                for mu in range(nl):
                    if not brune or self.vertex_boundary == "ref":
                        b = self._shift_at_er(ch.pair, ch.l, ers[0])
                    else:
                        b = self._shift_at_er(ch.pair, ch.l, ers[mu])
                    vertex[mu] += G[mu, c] * self._form_factor(ri, ch.l, b)

            # incoherent over exit channels and entrance channel spins
            w = g.scale * self._spin_weight(g, rxn) * (rd["kf"] / rd["mu_f"])
            for c, ch in enumerate(chans):
                if ch.pair != rxn.exit:
                    continue
                pf = np.real(self.P[ch.pair][ch.l])
                term = np.zeros(nE)
                for vertex in vbys.values():
                    t = np.einsum("l,elm,me->e", G[:, c], amat, vertex)
                    term += np.abs(t) ** 2
                sigma = sigma + w * 2 * pf * term
        return sigma

    def smeared(self, theta, e_out, reaction=0) -> np.ndarray:
        """Normalised, resolution-smeared cross section at ``e_out``.

        The convolution integrates over each window of the reaction's
        ``smear_limits`` (default: the full grid) and sums the windows.
        """
        ri = self._resolve_reaction(reaction)
        rxn = self.reactions[ri]
        _, _, norms = self._scatter(theta)
        raw = self.unsmeared(theta, ri)
        if rxn.sigma_res > 0:
            windows = rxn.smear_limits or [None]
            out = 0.0
            for w in windows:
                out = out + smear_gaussian(
                    self.e_grid, raw, e_out, rxn.sigma_res, limits=w,
                    extrapolate=rxn.smear_extrapolate)
        else:
            out = np.interp(e_out, self.e_grid, raw)
        return norms[ri] * out

    def __call__(self, theta, e_out, reaction=0) -> np.ndarray:
        return self.smeared(theta, e_out, reaction)

    # ------------------------------------------------------------------
    # Brune <-> formal parameter conversion
    # ------------------------------------------------------------------
    def _channel_shift(self, ch: Channel):
        off = self.offsets[ch.pair]
        tab = self.tab[ch.pair]
        return lambda x, l=ch.l, t=tab, o=off: float(t.shift_interp(l, x + o))

    def _convert(self, theta, direction: str) -> np.ndarray:
        from . import brune as _brune

        ers_all, gam_all, norms = self._scatter(theta)
        out = []
        for g, ers, G in zip(self.groups, ers_all, gam_all):
            # ers are internal (c.m.); convert results back to the declared
            # frame so to_physical/to_formal map declared -> declared
            if len(g.levels) == 1:
                out.append(np.concatenate([[ers[0] + self._eshift], G[0]]))
                continue
            shifts = [self._channel_shift(ch) for ch in g.channels]
            b_c = [s(ers[0]) for s in shifts]
            if direction == "to_physical":
                ers_new, g_new = _brune.formal_to_physical(ers, G, shifts, b_c)
            else:
                ers_new, g_new = _brune.physical_to_formal(ers, G, shifts, b_c)
            block = np.empty((len(g.levels), 1 + G.shape[1]))
            block[:, 0] = ers_new + self._eshift
            block[:, 1:] = g_new
            out.append(block.ravel())
        return np.concatenate([np.concatenate([b.ravel() for b in out]),
                               norms])

    def to_physical(self, theta) -> np.ndarray:
        """Convert a formal-mode theta to physical (Brune) parameters."""
        return self._convert(theta, "to_physical")

    def to_formal(self, theta) -> np.ndarray:
        """Inverse of :meth:`to_physical`."""
        return self._convert(theta, "to_formal")

    # ------------------------------------------------------------------
    # derived quantities (post-processing; exact mpmath evaluations)
    # ------------------------------------------------------------------
    def observed_widths(self, theta=None, fast=False):
        """Observed partial widths per (group, level, channel), in MeV.

        ``Gamma_c = 2 P_c(E_R) gamma_c^2 / (1 + sum_c' gamma_c'^2 dS_c'/dE)``
        (full all-channel Thomas factor).  Returns a list over groups, each
        a list over levels, each a per-channel object array (complex where
        the penetrability is the analytically continued one).
        """
        if theta is None:
            theta = self.theta0()
        ers_all, gam_all, _ = self._scatter(theta)
        out = []
        for g, ers, G in zip(self.groups, ers_all, gam_all):
            glev = []
            for lv_i in range(len(g.levels)):
                er = ers[lv_i]
                ds = np.empty(len(g.channels))
                pen = np.empty(len(g.channels), dtype=complex)
                for c, ch in enumerate(g.channels):
                    ec = er + self.offsets[ch.pair]
                    tab = self.tab[ch.pair]
                    if fast:
                        ds[c] = float(tab.shift_interp_deriv(ch.l, ec))
                        pen[c] = np.interp(ec, tab.e_grid, tab.P[ch.l])
                    else:
                        ds[c] = (tab.shift_exact(ch.l, ec + _FD_STEP)
                                 - tab.shift_exact(ch.l, ec)) / _FD_STEP
                        pen[c] = tab.penetration_exact(ch.l, ec)
                gv = G[lv_i]
                corr = 1 + np.sum(gv ** 2 * ds)
                widths = 2 * pen * gv ** 2 / corr
                widths = np.array([w if abs(w.imag) > 0 else w.real
                                   for w in widths], dtype=object)
                glev.append(widths)
            out.append(glev)
        return out

    def anc2(self, level, channel, theta=None) -> float:
        """Squared ANC (fm^-1) of a subthreshold level in a bound channel.

        ``level`` is a :class:`Level` (or ``(group_index, level_index)``);
        ``channel`` is the bound channel's index or ``(pair, l[, s])`` key.
        """
        from . import coulomb
        import mpmath as mp

        if theta is None:
            theta = self.theta0()
        gi, li, cidx = self._resolve_level(level)
        ci = channel if isinstance(channel, int) else cidx[_norm_wkey(channel)]
        ers_all, gam_all, _ = self._scatter(theta)
        g = self.groups[gi]
        ch = g.channels[ci]
        er = ers_all[gi][li]
        gc = gam_all[gi][li, ci]
        ec = er + self.offsets[ch.pair]
        if ec >= 0:
            raise ValueError("ANC is defined for a subthreshold (bound) "
                             "channel (channel energy < 0)")
        pair = ch.pair
        tab = self.tab[pair]
        ds = (tab.shift_exact(ch.l, ec + _FD_STEP)
              - tab.shift_exact(ch.l, ec)) / _FD_STEP
        kappa = pair.kappa(ec)
        eta_b = pair.eta_bound(ec)
        rho = kappa * pair.radius
        w = float(coulomb.whittaker_W(ch.l, eta_b, rho))
        gam = float(mp.gamma(ch.l + 1 + eta_b))
        return (gc ** 2 / (1 + gc ** 2 * ds)
                / (HBARC ** 2 / (2 * pair.mu * pair.radius) * w ** 2)
                / gam ** 2)


# ---------------------------------------------------------------------------
# group assembly (G2: independent unless levels share an interference tag)
# ---------------------------------------------------------------------------
def _assemble_groups(levels, validate_channels):
    """Build the internal :class:`JGroup`s from a flat list of user
    :class:`Level`s.  Returns ``(groups, level_pos)`` where
    ``level_pos[id(level)] = (gi, li, {(pair,l,s): channel_index})``."""
    order, members = [], {}
    for idx, lv in enumerate(levels):
        key = lv.group if lv.group is not None else ("__single__", idx)
        members.setdefault(key, [])
        if key not in order:
            order.append(key)
        members[key].append(idx)

    groups, level_pos, used_names = [], {}, {}
    for gi, key in enumerate(order):
        idxs = members[key]
        jps = {parse_jpi(levels[i].jpi) for i in idxs}
        if len(jps) != 1:
            raise ValueError(
                f"levels sharing interference group {key!r} must share J^pi; "
                f"got {sorted(jps)}")
        J, parity = jps.pop()
        scales = {levels[i].scale for i in idxs}
        if len(scales) != 1:
            raise ValueError(
                f"levels sharing group {key!r} must share scale; got {scales}")
        scale = scales.pop()

        # union of (pair, l, s) channels, deterministically ordered
        chan_keys = []
        for i in idxs:
            for wkey in levels[i].widths:
                ck = _norm_wkey(wkey)
                if ck not in chan_keys:
                    chan_keys.append(ck)
        chan_keys.sort(key=lambda k: (_pair_label(k[0]), k[1], k[2]))
        if validate_channels:
            for pair, l, s in chan_keys:
                if not channel_allowed(J, parity, pair, l, s):
                    raise ValueError(
                        f"group {key!r} (J={J}, pi={parity}): channel "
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

        label = key if isinstance(key, str) else _jpi_str(J, parity)
        groups.append(JGroup(jr=J, parity=parity, channels=channels,
                             levels=glevels, scale=scale, label=label))
    return groups, level_pos
