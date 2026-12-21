"""Import/refresh a case YAML from AZURE2 artifacts.

AZURE2 analyses live in three separate files, and this module offers one
verb per artifact rather than one verb overloading all three:

* :func:`import_azure2_project` (CLI: ``mrmpy import-azure2 project.azr``)
  reads the AZURE2 **project file** (``.azr``) and builds/refreshes a case
  YAML's ``pairs:``, ``levels:`` (``J^pi`` and energy only) and the first
  declared reaction's ``entrance``/``exit`` (``reactions[0].entrance``/
  ``reactions[0].exit``). This is the only place pair kinematics and the
  level list come from -- ``parameters.out`` does not carry them, and a
  ``.h5`` posterior chain carries no labels at all.

* :func:`update_config_from_azure2` (CLI: ``mrmpy update-par-azr2out
  parameters.out case.yaml``) transcribes AZURE2's *physical* (Brune)
  level parameters -- each level's ``E_level`` and per-channel internal
  reduced-width amplitude ``g_int`` -- from ``parameters.out`` into an
  **existing** case YAML's matching levels, at the character level (only
  the affected numeric literals change; comments/formatting survive).
  If a matched level has no ``widths:`` key yet, one is inserted.

* :func:`update_config_from_mcmc_chain` (CLI: ``mrmpy update-par-azr2mcmc
  chain.h5 case.yaml``) copies a ``pyazr`` RWA (``params_rwa``) emcee
  posterior chain's marginal mean/std per column into the corresponding
  YAML parameter's ``prior: {normal: [mean, std]}``. It requires
  ``model.parametrization: brune`` and ``model.energy_frame: excitation``
  and expects Brune excitation energies (MeV) and reduced-width
  amplitudes (``MeV^(1/2)``) -- **not** BRICK or AZURE2
  observed-width chains (``+/-Gamma`` in eV / ANCs ``+/-C`` in
  ``fm^(-1/2)``). The ``.h5`` file itself carries no column
  labels (they are an AZURE2-side artifact); give them explicitly with
  ``--labels`` or best-effort reconstruct them from the project file with
  ``--azr``. The chain's columns are the fit's floated
  variables, level by level in ``.azr`` **file order** (not re-sorted --
  reading a chain always requires the same ``.azr`` that produced it, so
  its on-disk order is the authoritative source AZURE2 itself walked to
  build the column list; two distinct levels can legitimately share both
  ``J`` and energy with different parity, e.g. while an analyst is still
  deciding between them, so anything other than raw file order risks
  disagreeing with AZURE2's own column order): each level's energy (if
  not fixed) followed by its partial widths in ``.azr`` row order (each,
  if not fixed) -- confirmed convention; :func:`azure2_mcmc_labels`
  reconstructs exactly this. **The literal
  label *string* format AZURE2 itself writes (e.g. its own ``Gamma``/``C``
  prefixes) has not been cross-checked against a real label file in this
  implementation** -- :func:`azure2_mcmc_labels` returns mrmpy's own
  self-describing scheme (``E:{J^pi}@{energy}`` / ``W:{J^pi}@{energy}:c{c}``),
  not AZURE2's native strings; pass ``--labels`` (in that same format, or
  adjust :func:`azure2_mcmc_labels`'s regex) if you need to match AZURE2's
  own label text verbatim.

All three share the same character-level, comment-preserving edit
machinery (``yaml.compose()`` node marks + right-to-left span
replacement) already used by :func:`update_config_from_azure2`.
"""

from __future__ import annotations

import itertools
import os
import re
import warnings
from fractions import Fraction
from typing import NamedTuple

import numpy as np
import yaml

from ._yamledit import (LEVEL_TOL, TargetExistsError, _child, _child_kv,
                        _indent_of, _line_start, _span, apply_edits,
                        write_text_atomic)
from .channels import level_interferes, parse_jpi

_HEADER = re.compile(
    r"J\s*=\s*([\d.]+)\s*([+-])\s+E_level\s*=\s*"
    r"(-?[\d.]+(?:[eE][-+]?\d+)?)\s*MeV")
_CHANNEL = re.compile(
    r"R\s*=\s*(\d+)\s+l\s*=\s*(\d+)\s+s\s*=\s*([\d.]+)"
    r".*?g_int\s*=\s*(-?[\d.]+(?:[eE][-+]?\d+)?)")
_LEVELS_BLOCK = re.compile(r"<levels>(.*?)</levels>", re.S)

# ---------------------------------------------------------------------------
# .azr <levels> row indices (0-indexed, whitespace-split)
# ---------------------------------------------------------------------------
J_INDEX = 0
PI_INDEX = 1
ENERGY_INDEX = 2
ENERGY_FIXED_INDEX = 3        # 1 = level energy fixed, 0 = floated
CHANNEL_INDEX = 5             # R: pair index; ALSO the entrance(1)/exit(2)
                              # role when exactly 2 pairs are declared
LEVEL_INDEX_INDEX = 8         # constant across every row of one level,
                              # increments once per level in file order --
                              # required to group rows into levels (see
                              # parse_azr_levels); confirmed empirically
                              # against a real .azr project file
LEVEL_INCLUDE_INDEX = 9       # 1 = level participates in the R-matrix sum
WIDTH_FIXED_INDEX = 10        # 1 = width fixed, 0 = floated -- this *is*
                              # the correct emcee+AZURE2 chain-column gate
                              # (confirmed): a level contributes a chain
                              # column for its energy iff not fixed, then
                              # one per channel row iff not fixed, for
                              # levels taken in .azr file order (see
                              # azure2_mcmc_labels)
WIDTH_INDEX = 11              # g_int-ish starting value for this channel row
A1_INDEX = 17                 # pair mass numbers and charges
A2_INDEX = 18
Z1_INDEX = 19
Z2_INDEX = 20
SEPARATION_ENERGY_INDEX = 22  # confirmed against real S_n/S_alpha
                              # values; column 21 is a compound-nucleus-
                              # wide reference AZURE2 uses internally and
                              # is NOT the per-pair separation energy --
                              # never parse it
CHANNEL_RADIUS_INDEX = 27

# ---------------------------------------------------------------------------
# AME2020 atomic masses (in unified atomic mass units, u)
# Wang et al., Chinese Physics C 45, 030003 (2021).
# Keyed by (Z, A); covers light/medium stable and key astrophysical nuclides
# from n, p, d, t, 3He, 4He through Ca (Z = 0..20) plus 44Ti, 56Fe, 56Ni.
# ---------------------------------------------------------------------------
_AME2020_ATOMIC_MASS: dict[tuple[int, int], float] = {
    # Z = 0 (n)
    (0, 1): 1.00866492,
    # Z = 1 (H)
    (1, 1): 1.00782503,
    (1, 2): 2.01410178,
    (1, 3): 3.01604928,
    # Z = 2 (He)
    (2, 3): 3.01602932,
    (2, 4): 4.00260325,
    (2, 6): 6.01888589,
    # Z = 3 (Li)
    (3, 6): 6.01512289,
    (3, 7): 7.01600343,
    (3, 8): 8.02248624,
    # Z = 4 (Be)
    (4, 7): 7.01692871,
    (4, 8): 8.00530510,
    (4, 9): 9.01218307,
    (4, 10): 10.01353469,
    # Z = 5 (B)
    (5, 8): 8.02460732,
    (5, 10): 10.01293695,
    (5, 11): 11.00930536,
    (5, 12): 12.01435210,
    # Z = 6 (C)
    (6, 11): 11.01143360,
    (6, 12): 12.0,
    (6, 13): 13.00335484,
    (6, 14): 14.00324199,
    # Z = 7 (N)
    (7, 12): 12.01861320,
    (7, 13): 13.00573861,
    (7, 14): 14.00307400,
    (7, 15): 15.00010890,
    (7, 16): 16.00610170,
    # Z = 8 (O)
    (8, 14): 14.00859636,
    (8, 15): 15.00306562,
    (8, 16): 15.99491462,
    (8, 17): 16.99913176,
    (8, 18): 17.99915961,
    (8, 19): 19.00357797,
    # Z = 9 (F)
    (9, 17): 17.00209524,
    (9, 18): 18.00093770,
    (9, 19): 18.99840316,
    (9, 20): 19.99998125,
    # Z = 10 (Ne)
    (10, 18): 18.00570821,
    (10, 19): 19.00188091,
    (10, 20): 19.99244018,
    (10, 21): 20.99384669,
    (10, 22): 21.99138511,
    # Z = 11 (Na)
    (11, 21): 20.99765521,
    (11, 22): 21.99443742,
    (11, 23): 22.98976928,
    # Z = 12 (Mg)
    (12, 23): 22.99412377,
    (12, 24): 23.98504170,
    (12, 25): 24.98583698,
    (12, 26): 25.98259297,
    # Z = 13 (Al)
    (13, 25): 24.99042831,
    (13, 26): 25.98689186,
    (13, 27): 26.98153841,
    # Z = 14 (Si)
    (14, 27): 26.98670469,
    (14, 28): 27.97692653,
    (14, 29): 28.97649466,
    (14, 30): 29.97377014,
    # Z = 15 (P)
    (15, 30): 29.97831349,
    (15, 31): 30.97376200,
    # Z = 16 (S)
    (16, 31): 30.97955701,
    (16, 32): 31.97207117,
    (16, 33): 32.97145891,
    (16, 34): 33.96786700,
    (16, 36): 35.96708071,
    # Z = 17 (Cl)
    (17, 35): 34.96885268,
    (17, 37): 36.96590260,
    # Z = 18 (Ar)
    (18, 36): 35.96754511,
    (18, 38): 37.96273211,
    (18, 40): 39.96238312,
    # Z = 19 (K)
    (19, 39): 38.96370649,
    (19, 40): 39.96399817,
    (19, 41): 40.96182526,
    # Z = 20 (Ca)
    (20, 40): 39.96259086,
    (20, 42): 41.95861783,
    (20, 43): 42.95876644,
    (20, 44): 43.95548156,
    (20, 46): 45.95368773,
    (20, 48): 47.95252276,
    # Key heavier astrophysical nuclides (Ti, Fe, Ni)
    (22, 44): 43.95968995,
    (26, 56): 55.93493554,
    (28, 56): 55.94212781,
}


def ame2020_mass(z: int, a: int) -> float:
    """Return the AME2020 atomic mass in u for nuclide ``(z, a)``
    (Wang et al., *Chinese Physics C* **45**, 030003 (2021)).

    Falls back to integer ``float(a)`` with a :class:`UserWarning` when
    ``(z, a)`` is not present in the built-in table.
    """
    mass = _AME2020_ATOMIC_MASS.get((int(z), int(a)))
    if mass is not None:
        return mass
    warnings.warn(
        f"isotope (Z={int(z)}, A={int(a)}) is not in mrmpy's built-in "
        f"AME2020 mass table; falling back to integer mass number "
        f"{float(a):g} u -- edit mass1/mass2 in the generated YAML to "
        "exact AME2020 atomic masses before running precision calculations.",
        UserWarning, stacklevel=2)
    return float(a)


class Azure2Level:
    """One level parsed from ``parameters.out``: its ``J^pi``, energy and
    the per-``R`` channels, keeping the raw numeric strings so the values
    transcribe exactly."""

    __slots__ = ("J", "parity", "energy", "energy_str", "channels")

    def __init__(self, J, parity, energy_str, channels):
        self.J = J
        self.parity = parity
        self.energy_str = energy_str
        self.energy = float(energy_str)
        # channels: list of (R, l, s, g_int_str) -- R is AZURE2's own pair
        # index, kept (not discarded) so channels can be attributed to the
        # correct YAML pair by R rather than by position in this list (see
        # _pair_for_r_via_map / _match_channels)
        self.channels = channels


def parse_parameters_out(path) -> list[Azure2Level]:
    """Parse an AZURE2 ``parameters.out`` into :class:`Azure2Level` list,
    in file order."""
    levels, cur = [], None
    with open(path) as f:
        for line in f:
            h = _HEADER.search(line)
            if h:
                cur = Azure2Level(float(h.group(1)),
                                  1 if h.group(2) == "+" else -1,
                                  h.group(3), [])
                levels.append(cur)
                continue
            c = _CHANNEL.search(line)
            if c is not None:
                if cur is None:
                    raise ValueError(
                        f"{path}: channel row before any 'J = ... "
                        f"E_level = ... MeV' header -- unparsed level "
                        f"header? line: {line!r}")
                cur.channels.append(
                    (int(c.group(1)), int(c.group(2)), float(c.group(3)),
                     c.group(4)))
    if not levels:
        raise ValueError(f"{path}: no AZURE2 level blocks found "
                         "(expected 'J = ... E_level = ... MeV' headers)")
    return levels


class AzrPair(NamedTuple):
    """One AZURE2 particle pair's kinematics, as carried (redundantly, on
    every level row) by a ``.azr`` project file's ``<levels>`` block."""

    a1: int
    a2: int
    z1: int
    z2: int
    radius: float
    separation_energy: float


def _azr_level_rows(path, min_cols):
    """Whitespace-split rows of a ``.azr`` ``<levels>`` block that have at
    least ``min_cols`` columns."""
    with open(path) as f:
        text = f.read()
    m = _LEVELS_BLOCK.search(text)
    if m is None:
        raise ValueError(f"{path}: no <levels>...</levels> block found "
                         "(not an AZURE2 .azr project file)")
    rows = (line.split() for line in m.group(1).splitlines())
    return [tok for tok in rows if len(tok) >= min_cols]


def parse_azr_pairs(path) -> dict[int, AzrPair]:
    """Parse an AZURE2 project (``.azr``) ``<levels>`` block for the
    per-pair kinematics ``parameters.out`` cannot supply.

    Each ``<levels>`` row is one AZURE2 (level, pair) channel; whitespace
    columns 17-20 are that pair's (A1, A2, Z1, Z2), column
    ``SEPARATION_ENERGY_INDEX`` (22) is its separation energy relative to
    the compound-nucleus ground state (the same convention as mrmpy's
    ``energy_frame: excitation``), and column ``CHANNEL_RADIUS_INDEX``
    (27) is the R-matrix channel radius in fm -- all fixed per AZURE2 pair
    index ``R`` (column ``CHANNEL_INDEX``, 5), repeated verbatim on every
    level that uses it. These column positions were determined empirically
    from AZURE2 project files and are not documented upstream, so verify
    the result against the AZURE2 GUI's Pairs tab if it looks wrong.

    Returns ``{R: AzrPair}`` in first-seen (AZURE2 pair) order.
    """
    pairs: dict[int, AzrPair] = {}
    for tok in _azr_level_rows(path, CHANNEL_RADIUS_INDEX + 1):
        R = int(tok[CHANNEL_INDEX])
        if R in pairs:
            continue
        pairs[R] = AzrPair(a1=int(round(float(tok[A1_INDEX]))),
                           a2=int(round(float(tok[A2_INDEX]))),
                           z1=int(tok[Z1_INDEX]), z2=int(tok[Z2_INDEX]),
                           radius=float(tok[CHANNEL_RADIUS_INDEX]),
                           separation_energy=float(
                               tok[SEPARATION_ENERGY_INDEX]))
    if not pairs:
        raise ValueError(f"{path}: <levels> block has no parseable rows")
    return pairs


class AzrLevel(NamedTuple):
    """One level parsed from a ``.azr`` project's ``<levels>`` block.

    ``channels`` is one entry per ``<levels>`` row belonging to this
    level, in file order: ``(R, l_or_None, s_or_None, value_str,
    width_fixed)``. ``.azr`` alone does not reliably give ``l``/``s`` (see
    module docstring), so they are always ``None`` here -- only ``R`` and
    the raw starting-value string are trustworthy from ``.azr`` alone.
    """

    J: float
    parity: int
    energy: float
    energy_str: str
    index: int
    energy_fixed: bool
    included: bool
    channels: list


def parse_azr_levels(path) -> list[AzrLevel]:
    """Parse an AZURE2 project (``.azr``) ``<levels>`` block into
    :class:`AzrLevel`, one per distinct level, in file order.

    Rows are grouped by the level-index column (``LEVEL_INDEX_INDEX``,
    position 8): constant across every row belonging to one level, and
    incrementing once per level in file order (confirmed against a real
    ``.azr`` project file).
    """
    levels: dict[int, dict] = {}
    order: list[int] = []
    for tok in _azr_level_rows(path, WIDTH_INDEX + 1):
        idx = int(tok[LEVEL_INDEX_INDEX])
        if idx not in levels:
            levels[idx] = dict(
                J=float(tok[J_INDEX]), parity=int(tok[PI_INDEX]),
                energy=float(tok[ENERGY_INDEX]),
                energy_str=tok[ENERGY_INDEX], index=idx,
                energy_fixed=tok[ENERGY_FIXED_INDEX] == "1",
                included=tok[LEVEL_INCLUDE_INDEX] == "1", channels=[])
            order.append(idx)
        levels[idx]["channels"].append((
            int(tok[CHANNEL_INDEX]), None, None, tok[WIDTH_INDEX],
            tok[WIDTH_FIXED_INDEX] == "1"))
    if not levels:
        raise ValueError(f"{path}: <levels> block has no parseable rows")
    return [AzrLevel(**levels[idx]) for idx in order]


# ---------------------------------------------------------------------------
# YAML node helpers (character-level, comment-preserving edits)
# ---------------------------------------------------------------------------
_NO_VALUE_MSG = "line {line}: mapping has no 'value:' key"
#: float matching tolerance for channel spin ``s`` and pair channel radius
_MATCH_TOL = 1e-6


def _prior_nodes(node, kind):
    """For an ``energy``/``width`` value that is either a bare scalar or a
    ``{value:, prior: {<kind>: [a, b]}}`` mapping, return ``(value_node,
    a_node_or_None, b_node_or_None)``; ``kind`` is ``"normal"`` (mean,
    sigma) or ``"uniform"`` (lo, hi)."""
    if isinstance(node, yaml.ScalarNode):
        return node, None, None
    value_node = _child(node, "value")
    if value_node is None:
        raise ValueError(_NO_VALUE_MSG.format(line=node.start_mark.line + 1))
    a = b = None
    prior = _child(node, "prior")
    pair = _child(prior, kind) if prior is not None else None
    if isinstance(pair, yaml.SequenceNode) and len(pair.value) == 2:
        a, b = pair.value
    return value_node, a, b


def _prior_text(a, b):
    """``, prior: {normal: [a, b]}`` text (``a``, ``b`` already formatted)
    to insert after a value node."""
    return f", prior: {{normal: [{a}, {b}]}}"


def _jpi_matches(jpi_str, J, parity):
    """Whether a YAML ``jpi`` string has spin ``J`` and (when it states
    one) parity ``parity``."""
    jval, jpar = parse_jpi(jpi_str)
    return jval == J and (jpar is None or jpar == parity)


def _levels_within(levels_node, jpi_ok, energy, tol):
    """Yield ``(distance, index, level_node)`` in document order for each
    YAML level whose ``jpi`` string satisfies ``jpi_ok`` and whose energy is
    within ``tol`` of ``energy``."""
    for i, lv in enumerate(levels_node.value):
        if not jpi_ok(_child(lv, "jpi").value):
            continue
        e_node = _prior_nodes(_child(lv, "energy"), "normal")[0]
        de = abs(float(e_node.value) - energy)
        if de <= tol:
            yield de, i, lv


def _closest_unused_level(levels_node, jpi_ok, energy, tol, used):
    """``(index, level_node)`` of the closest YAML level (by ``jpi_ok`` and
    energy within ``tol``) whose index is not in ``used``, or ``None``."""
    best, best_de = None, tol
    for de, i, lv in _levels_within(levels_node, jpi_ok, energy, tol):
        if i not in used and de <= best_de:
            best, best_de = (i, lv), de
    return best


def _pair_to_r_map(pair_names):
    """``{pair_name: R}``, ASSUMING the YAML's declared ``pairs:`` order
    matches AZURE2's own pair index ``R`` (position ``i`` -> ``R = i +
    1``) -- true whenever the pairs were transcribed via ``mrmpy
    import-azure2`` and not manually reordered afterwards. Used to
    disambiguate :func:`_match_channels`/:func:`_pair_for_r_via_map` by ``R``
    rather than by list position."""
    return {name: i + 1 for i, name in enumerate(pair_names)}


def _pair_for_r_via_map(r, pair_to_r):
    """AZURE2 pair index ``R`` -> the YAML pair name, via the resolved
    ``pair_to_r`` mapping in effect (positional by default, or exact
    when ``azr=`` was given -- see :func:`_pair_to_r_map_from_azr`).
    Works with whichever mapping the caller resolved, rather than
    always assuming the purely positional one; raises rather than
    silently guessing when ``r`` cannot be resolved."""
    r_to_pair = {v: k for k, v in pair_to_r.items()}
    if r not in r_to_pair:
        raise ValueError(
            f"parameters.out channel R={r} has no corresponding pair in "
            f"the resolved R<->pair mapping ({pair_to_r}) -- check "
            "parameters.out for a stray/mislabelled channel row, or that "
            "every R AZURE2 uses has a corresponding YAML pair (reorder "
            "pairs: to match AZURE2's R numbering, add the missing pair, "
            "or pass azr= / --azr to resolve R exactly from the project "
            "file).")
    return r_to_pair[r]


def _match_channels(width_meta, az_channels, pair_to_r):
    """Align each YAML width to an AZURE2 channel.

    ``width_meta`` is ``[(l, s_or_None, pair_name_or_None), ...]`` per
    YAML width; ``az_channels`` is the level's ``[(R, l, s, g_str),
    ...]``; ``pair_to_r`` is :func:`_pair_to_r_map`'s ``{pair_name: R}``.
    Returns a list, one entry per width: the matching ``g_str`` or None.
    Matches on AZURE2's own pair index ``R`` (via the width's declared
    ``pair:``, when resolvable through ``pair_to_r``) and ``l`` (and
    ``s`` when the YAML gives it) -- **not** on list position, which
    would silently misattribute a channel whenever two pairs share an
    ``l`` and parameters.out doesn't happen to list them in the YAML's
    pair order. Falls back to matching by
    ``l``/``s`` alone, consuming rows in file order, only when the
    width's pair name isn't in ``pair_to_r`` at all (an unrelated config
    problem, not this function's to diagnose)."""
    used = [False] * len(az_channels)
    out = []
    for wl, ws, wpair in width_meta:
        want_r = pair_to_r.get(wpair)
        g = None
        for i, (ar, al, as_, gi) in enumerate(az_channels):
            if used[i] or al != wl:
                continue
            if want_r is not None and ar != want_r:
                continue
            if ws is not None and abs(ws - as_) > _MATCH_TOL:
                continue
            used[i] = True
            g = gi
            break
        out.append(g)
    return out


# ---------------------------------------------------------------------------
# Closing the R<->pair positional-assumption hole.  _pair_to_r_map above
# is only ever a POSITIONAL GUESS (pairs: declared in the same order as
# AZURE2's own R numbering); reordering pairs: by hand silently swaps which
# g_int values land on which pair with no error and no warning, since
# pairs: order is inert everywhere else in the schema.  Two independent
# mitigations:
#
# * _pair_to_r_map_from_azr builds an EXACT R->pair map from a .azr's own
#   per-pair kinematics (no positional assumption at all) when one is
#   given (--azr).
# * _check_positional_pair_mapping cross-checks the positional guess
#   against the only independent signal parameters.out itself carries --
#   each R's declared (l, s) channels vs. what the YAML's OWN widths:
#   already say that pair uses -- refusing on a genuine mismatch (positive
#   evidence the guess is wrong) and warning only when the R<->pair
#   assignment is genuinely AMBIGUOUS: when more than one bijection of R
#   values to pair names is consistent with the observed l-sets
#   (parameters.out carries only (R, l, s, g_int), with no further signal
#   to pick among several consistent assignments without a .azr). Merely
#   sharing an l somewhere in their widths: is not enough to warn -- two
#   pairs whose l-sets overlap can still be uniquely resolved if the
#   observed per-R l-sets don't support more than one consistent
#   assignment between them.
# ---------------------------------------------------------------------------
def _yaml_pair_kinematics(pairs_node, pair_names):
    """``{pair_name: {mass1, mass2, z1, z2, radius}}`` from the YAML's
    declared ``pairs:`` block (raw node values, as floats/ints)."""
    out = {}
    for name in pair_names:
        node = _child(pairs_node, name)
        if node is None:
            continue
        m1 = _child(node, "mass1")
        m2 = _child(node, "mass2")
        z1 = _child(node, "z1")
        z2 = _child(node, "z2")
        rad = _child(node, "radius")
        if None in (m1, m2, z1, z2, rad):
            continue
        out[name] = dict(mass1=float(m1.value), mass2=float(m2.value),
                         z1=int(float(z1.value)), z2=int(float(z2.value)),
                         radius=float(rad.value))
    return out


def _pair_to_r_map_from_azr(azr_pairs, pairs_node, pair_names, config, azr):
    """Exact ``{pair_name: R}``, built from a ``.azr``'s own per-pair
    kinematics (:func:`parse_azr_pairs`'s ``{R: AzrPair}``) matched
    against the YAML's declared ``pairs:`` kinematics -- no positional
    assumption when *building* the map.

    Matches on ``(z1, z2)`` (exact -- always integers) and mass number
    (``round(mass1)``/``round(mass2)``, since a YAML pair's ``mass1``/
    ``mass2`` may have been hand-edited from AZURE2's integer mass
    numbers to the real isotope mass in amu -- these round to the
    nearest mass number), with the channel radius as a tie-breaker for
    the rare case of more than one candidate. Refuses (before any edit
    is applied) if the two files' pairs cannot be reconciled
    one-to-one, since a wrong or partial reconciliation would silently
    swap pairs.

    Having built the exact map, this ALSO refuses (rather than silently
    using it) if it disagrees with the plain positional reading of
    ``pairs:`` (:func:`_pair_to_r_map`) -- i.e. if ``pairs:`` is not
    declared in the same order as this ``.azr``'s own R numbering. This
    is deliberately conservative: ``pairs:`` order carries no meaning
    anywhere else in the schema (reactions/widths resolve pairs by
    name), so a file where the exact and positional maps disagree is, by
    construction, exactly the failure mode this whole function exists to
    close (a hand-reordered ``pairs:`` block) -- surfacing that loudly
    and asking the user to reorder ``pairs:`` to match is safer than
    silently applying a mapping that differs from what a plain reading
    of the file would suggest, even though the exact map is right."""
    yaml_kin = _yaml_pair_kinematics(pairs_node, pair_names)
    pair_to_r, problems = {}, []
    used_r = set()
    for name in pair_names:
        kin = yaml_kin.get(name)
        if kin is None:
            problems.append(f"{name!r}: no mass1/mass2/z1/z2/radius "
                            "declared in the YAML's pairs: block")
            continue
        key = (round(kin["mass1"]), round(kin["mass2"]), kin["z1"], kin["z2"])
        candidates = [r for r, ap in azr_pairs.items()
                     if (ap.a1, ap.a2, ap.z1, ap.z2) == key]
        if len(candidates) > 1:
            close = [r for r in candidates
                    if abs(azr_pairs[r].radius - kin["radius"]) < _MATCH_TOL]
            candidates = close if len(close) == 1 else candidates
        if len(candidates) != 1:
            problems.append(
                f"{name!r} (mass1={kin['mass1']:g}, mass2={kin['mass2']:g}, "
                f"z1={kin['z1']}, z2={kin['z2']}, radius={kin['radius']:g}) "
                f"matched {len(candidates)} .azr pair(s) "
                f"(R={candidates}), not exactly one")
            continue
        r = candidates[0]
        if r in used_r:
            problems.append(f"{name!r} matched R={r}, already claimed by "
                            "another YAML pair")
            continue
        used_r.add(r)
        pair_to_r[name] = r
    if problems or len(pair_to_r) != len(azr_pairs):
        raise ValueError(
            f"{config}: could not reconcile its 'pairs:' kinematics "
            f"(mass1/mass2/z1/z2/radius) one-to-one with {azr}'s own "
            f"per-pair kinematics ({len(azr_pairs)} R declared there) -- "
            + "; ".join(problems if problems else
                        [f"only {len(pair_to_r)}/{len(azr_pairs)} R "
                         "matched"])
            + ". Fix the YAML's pairs: kinematics to match the .azr "
            "exactly, or drop --azr to fall back to the positional "
            "mapping (cross-checked against parameters.out's declared "
            "l/s per R where possible).")

    positional = _pair_to_r_map(pair_names)
    if pair_to_r != positional:
        order = sorted(pair_to_r, key=pair_to_r.get)
        raise ValueError(
            f"{config}: 'pairs:' is declared in the order {pair_names}, "
            f"but {azr}'s own per-pair kinematics resolve R in the "
            f"order {order} -- pairs: does NOT match this .azr's R "
            "numbering (e.g. it was reordered by hand since import). "
            "mrmpy could silently use the exact mapping derived above, "
            "but refuses instead: pairs: order is meaningless everywhere "
            "else in the schema, so a mismatch here is exactly the "
            "silent-corruption failure mode this check exists to close. "
            f"Reorder pairs: to {order} to match this .azr, then re-run.")
    return pair_to_r


def _widths_ls_by_pair(levels_node):
    """``{pair_name: {l, ...}}`` gathered from every level's
    already-declared ``widths:`` in the YAML -- the only independent,
    file-side signal available to cross-check the positional
    ``pairs:``<->``R`` assumption against parameters.out's own ``l``
    per ``R`` (see :func:`_check_positional_pair_mapping`).  Channel
    spin ``s`` is deliberately not part of this comparison: a YAML
    ``widths:`` entry very often does not declare an ``s:`` at all
    (:func:`_match_channels` treats that the same way, as a wildcard,
    not a mismatch), so requiring it here would false-positive on
    exactly the common case rather than the reordering this guards
    against."""
    out: dict[str, set] = {}
    for lv in levels_node.value:
        widths_node = _child(lv, "widths")
        if widths_node is None:
            continue
        for w in widths_node.value:
            pair_node = _child(w, "pair")
            l_node = _child(w, "l")
            if pair_node is None or l_node is None:
                continue
            out.setdefault(pair_node.value, set()).add(int(l_node.value))
    return out


def _channels_ls_by_r(az_levels):
    """``{R: {l, ...}}`` aggregated across every ``parameters.out``
    channel row, across every level (``s`` dropped -- see
    :func:`_widths_ls_by_pair`)."""
    out: dict[int, set] = {}
    for a in az_levels:
        for r, l, _s, _g in a.channels:
            out.setdefault(r, set()).add(l)
    return out


def _check_positional_pair_mapping(pair_names, pair_to_r, az, config,
                                   levels_node):
    """Without a ``.azr`` (``azr=`` not given), ``pair_to_r`` is only the
    POSITIONAL assumption (:func:`_pair_to_r_map`: ``pairs:`` declared in
    the same order as AZURE2's own ``R`` numbering) -- cross-check it
    against the only independent signal ``parameters.out`` carries: each
    ``R``'s declared ``l`` channels vs. what the YAML's OWN ``widths:``
    already say that pair uses (see :func:`_widths_ls_by_pair` for why
    ``s`` is not part of this comparison).

    Raises :class:`ValueError` on a genuine mismatch -- positive evidence
    the positional assumption is wrong for this file (e.g. ``pairs:`` was
    reordered by hand since the widths were transcribed). Otherwise warns
    only when the R<->pair assignment is genuinely AMBIGUOUS: when more
    than one bijection of the involved ``R`` values to pair names is
    consistent (nonempty ``l`` overlap, the same notion the refusal above
    uses) with the observed ``l``-sets. Two pairs merely sharing an ``l``
    somewhere in their widths: is not enough on its own -- e.g. pair A
    using ``l`` in ``{1, 2}`` and pair B using ``l`` in ``{1, 3}`` still
    resolves uniquely if the ``R`` each is assigned to has an observed
    ``l``-set that only one of the two can match; the warning is reserved
    for cases parameters.out truly cannot discriminate (``(R, l, s,
    g_int)`` carries no further signal), which a brute-force check over
    the (2-4 pair) permutations detects directly."""
    ls_by_r = _channels_ls_by_r(az)
    ls_by_pair = _widths_ls_by_pair(levels_node)

    for name, r in pair_to_r.items():
        want = ls_by_pair.get(name)
        have = ls_by_r.get(r)
        if not want or not have:
            continue  # nothing declared on one side yet -- nothing to check
        if not (want & have):
            raise ValueError(
                f"{config}: pairs: entry {name!r} is assumed to be "
                f"AZURE2 R={r} (positional: pairs: declaration order "
                "matches AZURE2's own R numbering), but its "
                f"already-declared widths: use l in {sorted(want)} while "
                f"parameters.out's R={r} channels use l in "
                f"{sorted(have)} -- no overlap at all. This is positive "
                "evidence the positional pairs:<->R assumption is wrong "
                "for this file (e.g. pairs: was reordered by hand since "
                "the levels/widths were transcribed); fix the pairs: "
                "declaration order, or re-run with azr= (CLI: --azr) to "
                "resolve R from the project file's own per-pair "
                "kinematics instead of position.")

    # Ambiguity is a property of the whole assignment, not of any one
    # pair in isolation: only pairs with both sides of the comparison
    # available (want and have, same skip as the refusal loop above) can
    # even be checked, and among those, more than one bijection of their
    # R values onto their names may satisfy the same nonempty-overlap
    # consistency test used above. A handful of pairs (2-4) makes a
    # brute-force permutation search entirely adequate.
    checkable = [name for name in pair_names
                if ls_by_pair.get(name) and ls_by_r.get(pair_to_r.get(name))]
    if len(checkable) >= 2:
        r_values = [pair_to_r[name] for name in checkable]
        valid_perms = [perm for perm in itertools.permutations(r_values)
                      if all(ls_by_pair[name] & ls_by_r[r]
                            for name, r in zip(checkable, perm))]
        if len(valid_perms) > 1:
            ambiguous = [name for i, name in enumerate(checkable)
                        if len({perm[i] for perm in valid_perms}) > 1]
            pairs_txt = ", ".join(f"{n!r}" for n in ambiguous)
            warnings.warn(
                f"{config}: pair(s) {pairs_txt} declare overlapping l "
                "values in their widths: -- the positional pairs:<->R "
                "assumption cannot be verified from parameters.out alone "
                "for them (it carries only (R, l, s, g_int), and more "
                "than one assignment of R values to these pair names is "
                "consistent with the observed l-sets). If pairs: has "
                "ever been reordered since these widths were "
                "transcribed, g_int values may already be silently "
                "swapped between these pairs with no error. Re-run with "
                "azr= (CLI: --azr) to resolve R from the project file's "
                "own per-pair kinematics and remove the ambiguity.",
                stacklevel=2)


def _jpi_label(J, parity):
    fr = Fraction(J).limit_denominator(16)
    j = (str(fr.numerator) if fr.denominator == 1
         else f"{fr.numerator}/{fr.denominator}")
    return j + ("+" if parity > 0 else "-")


def _strip_leading_indent(block, indent="  "):
    """A composed node's span starts *after* its own line's leading
    whitespace (already present, untouched, in the surrounding text) --
    strip that same indent from a freshly built replacement block's first
    line so a span-replace doesn't double it up."""
    return block[len(indent):] if block.startswith(indent) else block


def _replace_node_block(text, node, new_block, indent="  "):
    """Replacement text for a whole-node span-replace: strips the
    already-present leading indent from ``new_block``'s first line, and
    keeps the original span's trailing whitespace (a block mapping/
    sequence node's end mark reaches past any blank line up to the next
    top-level key, so that whitespace must be preserved, not just
    dropped)."""
    start, end = _span(node)
    trailing = re.search(r"\s*\Z", text[start:end]).group()
    return _strip_leading_indent(new_block, indent) + trailing


def _pair_names(n_pairs):
    return (["entrance", "exit"] if n_pairs == 2
            else [f"pair{i + 1}" for i in range(n_pairs)])


# ---------------------------------------------------------------------------
# 1. mrmpy import-azure2 project.azr [-o case.yaml] [--force]
# ---------------------------------------------------------------------------
def import_azure2_project(azr, out=None, overwrite=False) -> dict:
    """Build or refresh a case YAML's ``pairs:``, ``levels:`` (``J^pi``,
    energy) and the first reaction's ``entrance``/``exit`` from an AZURE2
    project file (``.azr``).

    ``out`` defaults to ``azr`` with its extension replaced by
    ``.yaml``. If ``out`` does not exist, a new scaffold is written (see
    :func:`_azr_scaffold`): the levels are fully populated with zero,
    fixed, placeholder (``l: 0``) widths -- run
    :func:`update_config_from_azure2` afterwards to fill in the real
    per-channel ``l``/``s``/value from ``parameters.out``.

    If ``out`` **exists**, ``overwrite`` must be ``True`` (the CLI prompts
    for this; the library raises :class:`TargetExistsError` otherwise). In
    that case only ``pairs:``, ``levels:`` and the first ``reactions:``
    entry's ``entrance``/``exit`` are touched, at the character level:
    matched old levels (by ``J^pi``+energy, tolerance ``LEVEL_TOL`` MeV) keep
    their existing ``widths:`` verbatim; unmatched new levels get
    zero-placeholder widths; old levels absent from this ``.azr`` are
    dropped and reported. Every other section (``name:``, ``model:``,
    ``datasets:``, ``fit:``, ``normalization_anchor:`` and every other
    ``reactions:`` key) is left byte-for-byte untouched.

    Returns a summary dict and prints a human-readable report.
    """
    out = out or os.path.splitext(azr)[0] + ".yaml"
    pairs = parse_azr_pairs(azr)
    az_levels = parse_azr_levels(azr)
    n_pairs = max(pairs) if pairs else 0
    names = _pair_names(n_pairs)

    if not os.path.exists(out):
        text, summary = _azr_scaffold(az_levels, pairs, names)
    else:
        if not overwrite:
            raise TargetExistsError(
                f"{out} exists; pass overwrite=True (CLI: --force or "
                "confirm the prompt) to refresh pairs/levels/reaction "
                "entrance+exit (widths are preserved)")
        text, summary = _azr_overwrite(out, az_levels, pairs, names)

    write_text_atomic(out, text)
    summary["out"] = out
    _report_import(azr, summary)
    return summary


def _pairs_block_text(pairs, names, indent="  "):
    lines = []
    for i, nm in enumerate(names):
        p = pairs.get(i + 1)
        if p is not None:
            m1 = ame2020_mass(p.z1, p.a1)
            m2 = ame2020_mass(p.z2, p.a2)
            lines.append(
                f"{indent}{nm}: {{mass1: {m1!r}, mass2: {m2!r}, "
                f"z1: {p.z1}, z2: {p.z2}, radius: {p.radius:g}, "
                f"separation_energy: {p.separation_energy:g}}}")
        else:
            lines.append(
                f"{indent}{nm}: {{mass1: 1.0, mass2: 1.0, z1: 0, z2: 0, "
                "radius: 5.0, separation_energy: 0.0}")
    return "\n".join(lines)


def _level_widths_placeholder_lines(level, names, indent="    "):
    lines = [f"{indent}widths:"]
    for i, (R, _l, _s, value_str, _wf) in enumerate(level.channels):
        pair = names[R - 1] if 0 < R <= len(names) else (
            names[i] if i < len(names) else f"pair{i + 1}")
        lines.append(
            f"{indent}  - {{pair: {pair}, l: 0, "
            "# >>> EDIT: l unknown from .azr alone, corrected by "
            "update-par-azr2out\n"
            f"{indent}      value: {value_str}}}")
    return lines


def _level_block_lines(level, names, widths_raw=None):
    jpi = _jpi_label(level.J, level.parity)
    lines = [f"  - jpi: {jpi}"]
    lines.append(f"    # interference is automatic: all {jpi} levels "
                 "interfere (AZURE2 convention)")
    lines.append(f"    energy: {level.energy_str}")
    if widths_raw is not None:
        lines.append(widths_raw.rstrip("\n"))
    else:
        lines += _level_widths_placeholder_lines(level, names)
    return lines


def _azr_scaffold(az_levels, pairs, names):
    energies = [lv.energy for lv in az_levels]
    lo = round(min(energies) - 0.2, 4)
    hi = round(max(energies) + 0.2, 4)

    lines = [
        "# Case scaffold generated from an AZURE2 project file (.azr).",
        "#",
        "# pairs: (kinematics) and levels: (J^pi, energy) below are",
        "# transcribed from the .azr; widths are zero, fixed placeholders",
        "# with l: 0 -- run `mrmpy update-par-azr2out parameters.out "
        "THIS.yaml`",
        "# to fill in the real per-channel l/s/value. Everything else is",
        "# a >>> EDIT placeholder: parameters.out/.azr cannot supply the",
        "# reaction binding energy, the model grid or the dataset.",
        "",
        "name: AZURE2 import            # >>> EDIT display name",
        "",
        "pairs:",
        "  # mass1/mass2 are AME2020 atomic masses (u) looked up from .azr "
        "(Z, A)",
        "  # (Wang et al., Chin. Phys. C 45, 030003 (2021)); z1/z2/radius/",
        "  # separation_energy are from the .azr project.",
        _pairs_block_text(pairs, names),
        "",
        "levels:",
    ]
    for lv in az_levels:
        lines += _level_block_lines(lv, names)
    lines += [
        "",
        "reactions:",
        "  - label: main",
        "    # >>> EDIT binding_energy (must be > 0 MeV for HOES reactions; "
        "omit for on-shell)",
        f"    entrance: {names[0]}",
        f"    exit: {names[1] if len(names) > 1 else names[0]}",
        "    binding_energy: 0.0        # >>> EDIT: THM transferred-particle "
        "binding (> 0 MeV)",
        "",
        "model:",
        "  # >>> EDIT the entrance-c.m. e_grid to span your data",
        "  e_grid: [{start: 0.0, stop: 1.0, step: 1.0e-3}]",
        f"  er_bounds: [{lo}, {hi}]      # brackets every level energy",
        "  energy_frame: excitation     # AZURE2 E_level are excitation "
        "energies",
        "  parametrization: brune",
        "",
        "datasets:",
        "  - label: main",
        "    reaction: main",
        "    # >>> EDIT sigma_res/norm",
        "    sigma_res: 0.0             # Gaussian resolution (1 sigma, MeV)",
        "    norm: 1.0",
        "    data:",
        "      # >>> EDIT: a CSV with columns E, Y, DY, or inline E/Y/DY",
        "      file: data/REPLACE_ME.csv",
        "",
    ]
    text = "\n".join(lines)
    summary = dict(created=True, n_levels=len(az_levels), pairs=names)
    return text, summary


def _azr_overwrite(out, az_levels, pairs, names):
    with open(out) as f:
        text = f.read()
    root = yaml.compose(text)
    pairs_node = _child(root, "pairs")
    levels_node = _child(root, "levels")
    reactions_node = _child(root, "reactions")
    reaction_node = (reactions_node.value[0]
                     if isinstance(reactions_node, yaml.SequenceNode)
                     and reactions_node.value else None)
    if pairs_node is None or levels_node is None:
        raise ValueError(f"{out}: missing 'pairs:' or 'levels:' block")

    edits = []  # (start, end, replacement)

    # (a) pairs:
    edits.append((*_span(pairs_node),
                 _replace_node_block(text, pairs_node,
                                     _pairs_block_text(pairs, names))))

    # (b) levels: -- match old levels to new az_levels by (J^pi, energy)
    old_levels = list(levels_node.value)
    old_used = [False] * len(old_levels)
    matched, new_only, old_only_idx = [], [], set(range(len(old_levels)))
    lines = []
    for lv in az_levels:
        best = _closest_unused_level(
            levels_node, lambda v, lv=lv: _jpi_matches(v, lv.J, lv.parity),
            lv.energy, LEVEL_TOL, {i for i, u in enumerate(old_used) if u})
        best = None if best is None else best[0]
        widths_raw = None
        if best is not None:
            old_used[best] = True
            old_only_idx.discard(best)
            wk, wv = _child_kv(old_levels[best], "widths")
            if wk is not None:
                start = _line_start(text, wk.start_mark.index)
                widths_raw = text[start:wv.end_mark.index]
            matched.append(f"{_jpi_label(lv.J, lv.parity)} @ "
                          f"{lv.energy_str}")
        else:
            new_only.append(f"{_jpi_label(lv.J, lv.parity)} @ "
                            f"{lv.energy_str}")
        lines += _level_block_lines(lv, names, widths_raw=widths_raw)
    dropped = [f"{_child(old_levels[i], 'jpi').value} @ "
              f"{_prior_nodes(_child(old_levels[i], 'energy'), 'normal')[0].value}"
              for i in sorted(old_only_idx)]
    edits.append((*_span(levels_node),
                 _replace_node_block(text, levels_node,
                                     "\n".join(lines))))

    # (c) reactions[0].entrance / reactions[0].exit
    if reaction_node is not None:
        ent = _child(reaction_node, "entrance")
        exi = _child(reaction_node, "exit")
        if ent is not None:
            edits.append((*_span(ent), names[0]))
        if exi is not None:
            edits.append((*_span(exi),
                         names[1] if len(names) > 1 else names[0]))

    text = apply_edits(text, edits)

    summary = dict(created=False, n_levels=len(az_levels), pairs=names,
                   matched=matched, new_levels=new_only, dropped=dropped)
    return text, summary


def _report_import(azr, s):
    if s.get("created"):
        print(f"created {s['out']} from {azr}", flush=True)
        print(f"  {s['n_levels']} level(s) transcribed; pairs: "
              f"{', '.join(s['pairs'])}", flush=True)
        print("  widths are zero placeholders (l: 0) -- run "
              "`mrmpy update-par-azr2out parameters.out "
              f"{s['out']}` next", flush=True)
        return
    print(f"refreshed {s['out']} from {azr}", flush=True)
    print(f"  {len(s['matched'])} level(s) matched (widths preserved), "
          f"{len(s['new_levels'])} new level(s) (zero-placeholder widths)",
          flush=True)
    if s["dropped"]:
        print("  dropped (in the YAML but not this .azr): "
              + ", ".join(s["dropped"]), flush=True)


# ---------------------------------------------------------------------------
# 2. mrmpy update-par-azr2out parameters.out case.yaml
# ---------------------------------------------------------------------------
# A width transcribed from parameters.out with no prior at all yet (fresh
# out of an import-azure2 scaffold, or a hand-added bare `value:` width)
# would otherwise stay permanently unfittable -- give it a generic,
# deliberately loose default Gaussian instead, centred on the new g_int,
# so the level is immediately fittable; tune with --prior-frac/--floor or
# by hand before a real fit.
_DEFAULT_PRIOR_FRAC = 0.5

# Likewise for a level energy transcribed with no prior at all yet --
# unlike a width, a fixed *energy* is a common, deliberate choice (it's
# usually the best-known quantity), so the default here is a narrow
# absolute sigma rather than a loose fraction of the value (which would
# misbehave for energies near zero); ``tol`` (the level-matching
# tolerance, already user-facing) is used as that narrow default sigma
# unless ``energy_prior_sigma`` is given explicitly.


def update_config_from_azure2(parameters, config, *, out=None,
                              tol=LEVEL_TOL, prior_frac=None,
                              prior_floor=0.0,
                              energy_prior_sigma=None, azr=None) -> dict:
    """Transcribe AZURE2 ``parameters.out`` into an **existing** case YAML.

    ``parameters`` is the AZURE2 ``parameters.out`` path; ``config`` must
    already exist (use :func:`import_azure2_project` first to create it
    from a ``.azr`` project file); ``config``'s ``model.parametrization``
    must be ``brune`` -- ``parameters.out`` carries AZURE2's PHYSICAL
    (Brune) reduced-width amplitudes, and transcribing them into any
    other parametrization would silently reinterpret them as different
    physics, so this refuses (before anything is written) otherwise.
    Matching levels are updated in place, at the character level (only
    the affected numeric literals change): levels are matched by
    ``J^pi`` and energy to within ``tol`` MeV, channels to AZURE2 ``R``
    rows via AZURE2's own pair index ``R``, refusing rather than
    guessing when an ``R`` has no corresponding declared pair. A matched
    level with no ``widths:`` key yet has one inserted, with
    ``pair``/``l``/``s`` taken from AZURE2's ``R``/``l``/``s`` via that
    same mapping. Only levels in *both* files are touched; anything
    unmatched on either side is reported, never guessed at.

    ``R``\\ -to-pair resolution: by default (``azr=None``) the YAML's declared
    ``pairs:`` order is *assumed* to match AZURE2's own ``R`` numbering positionally
    (true whenever the pairs came from :func:`import_azure2_project` and
    weren't reordered by hand since) -- this assumption is cross-checked
    against the only independent signal ``parameters.out`` itself
    carries (each ``R``'s declared ``(l, s)`` vs. what the YAML's own
    already-declared ``widths:`` say that pair uses), raising on a
    detectable mismatch but only warning when it cannot be verified
    (e.g. two pairs share an ``l``, which ``parameters.out`` alone cannot
    disambiguate). Passing ``azr=`` (CLI: ``--azr``), the ``.azr``
    project file the pairs originally came from, resolves ``R`` from
    that file's own per-pair kinematics instead -- exact, no positional
    assumption at all; refuses (before anything is written) if the
    YAML's declared pair kinematics cannot be reconciled one-to-one with
    the project file's.

    Each updated energy/width's prior is updated in place:

    * ``normal``: the mean is moved to the new value (``delta``-shift);
      the sigma is left unchanged unless ``prior_frac`` is given (widths
      only), in which case it is recomputed as ``|value| * prior_frac +
      prior_floor``.
    * ``uniform``: both bounds are shifted by the same ``delta = new -
      old`` (preserving the range width), unless ``prior_frac`` is given
      (widths only), in which case the half-width is recomputed as
      ``|value| * prior_frac + prior_floor`` around the new value.
    * **no prior at all** (a bare ``value:``, e.g. straight out of an
      ``import-azure2`` scaffold): a width gets a brand-new default
      ``{normal: [g_int, sigma]}`` prior, ``sigma = |g_int| * prior_frac +
      prior_floor`` (``prior_frac`` defaults to 0.5 when not given) --
      otherwise it would silently stay fixed and unfittable forever. This
      also applies to widths inserted because the level had no
      ``widths:`` key at all yet. A level *energy* with no prior at all
      gets a brand-new, deliberately **narrow** ``{normal: [E_level,
      energy_prior_sigma]}`` prior instead -- ``energy_prior_sigma``
      defaults to ``tol`` (MeV) when not given, since an energy is
      usually the best-known quantity and only needs a small nudge
      radius, not a loose one.

    Energy prior *sigma* is otherwise never rescaled by ``prior_frac``
    (which only ever applies to widths) -- an already-existing energy
    prior's mean is re-centred (or its ``uniform`` bounds delta-shifted)
    but its width is always left alone.

    Returns a summary dict (``{created: False, updated, unmatched_config,
    unmatched_azure, n_values, out}``) and prints a human-readable report.
    """
    az = parse_parameters_out(parameters)
    if not os.path.exists(config):
        raise ValueError(
            f"{config} does not exist; create it first with "
            "`mrmpy import-azure2 project.azr -o " + config + "`")
    text, summary = _update_existing(config, az, tol, prior_frac,
                                     prior_floor, energy_prior_sigma,
                                     azr=azr)

    out = out or config
    write_text_atomic(out, text)
    summary["out"] = out
    _report(config, parameters, summary)
    return summary


def _default_width_prior(g, prior_frac, prior_floor):
    """``, prior: {normal: [g, sigma]}`` text for a brand-new width prior
    (see ``_DEFAULT_PRIOR_FRAC``)."""
    frac = prior_frac if prior_frac is not None else _DEFAULT_PRIOR_FRAC
    sigma = abs(float(g)) * frac + prior_floor
    return _prior_text(g, f"{sigma:.7g}")


def _default_energy_prior_edit(energy_node, energy_str, sigma):
    """Edits (list of ``(start, end, replacement)``) giving a level's
    ``energy:`` its updated value *and* a brand-new, narrow ``{normal:
    [energy_str, sigma]}`` prior, when it had none at all yet. Handles
    both shapes a prior-less energy can take: a bare scalar (``energy:
    0.5``), replaced wholesale with a ``{value:, prior:}`` mapping since
    a bare scalar can't have text appended after it without corrupting
    the YAML; and a mapping without a ``prior:`` key yet (``energy:
    {value: 0.5}``), where the value is updated in place and the prior
    inserted right after it (same two-edit pattern as
    ``_default_width_prior``'s callers)."""
    if isinstance(energy_node, yaml.ScalarNode):
        return [(*_span(energy_node),
                f"{{value: {energy_str}"
                f"{_prior_text(energy_str, f'{sigma:.7g}')}}}")]
    # the sole caller validated energy_node via _prior_nodes
    value_node = _child(energy_node, "value")
    insert_at = value_node.end_mark.index
    return [(*_span(value_node), energy_str),
           (insert_at, insert_at,
            _prior_text(energy_str, f"{sigma:.7g}"))]


def _insert_widths_edit(text, energy_node, az_channels, pair_to_r,
                        prior_frac, prior_floor):
    """Build the (start, start, block_text) insertion edit for a level
    that has no ``widths:`` key yet, matching each ``az_channels`` row to
    the YAML's declared pairs via AZURE2's own pair index ``R`` and the
    resolved ``pair_to_r`` mapping in effect (see
    :func:`_pair_for_r_via_map`) rather than by position in this row
    list. Each new width gets a default prior (see
    ``_default_width_prior``) so it is immediately fittable."""
    indent = _indent_of(text, energy_node.start_mark.index)
    end = energy_node.end_mark.index
    insert_at = text.index("\n", end) + 1
    lines = [f"{indent}widths:"]
    for r, l, s, g in az_channels:
        pair = _pair_for_r_via_map(r, pair_to_r)
        spart = f", s: {s:g}" if s else ""
        prior = _default_width_prior(g, prior_frac, prior_floor)
        lines.append(f"{indent}  - {{pair: {pair}, l: {l}{spart}, "
                     f"value: {g}{prior}}}")
    block = "\n".join(lines) + "\n"
    return insert_at, insert_at, block


def _check_parametrization_is_brune(config, root):
    model_node = _child(root, "model")
    if model_node is None:
        raise ValueError(
            f"{config}: no 'model:' block -- cannot verify "
            "model.parametrization before transcribing parameters.out's "
            "g_int values, which are AZURE2's PHYSICAL (Brune) "
            "reduced-width amplitudes")
    param_node = _child(model_node, "parametrization")
    mode = param_node.value if param_node is not None else "formal"
    if mode != "brune":
        raise ValueError(
            f"{config}: model.parametrization is {mode!r}, but "
            "parameters.out g_int values are AZURE2's PHYSICAL (Brune) "
            "reduced-width amplitudes -- transcribing them into a "
            f"{mode!r}-parametrization config silently reinterprets them "
            f"as {mode!r} amplitudes, which is different physics with no "
            "error or warning. Set 'parametrization: brune' in the config "
            "(the primary remedy -- no conversion needed). If you must "
            "keep this config in formal mode, MRMModel.to_formal can "
            "convert the values first (its formal boundary constants are "
            "taken at each J^pi group's lowest-energy level, or at the "
            "level flagged boundary_level with M_boundary: ref-level), "
            "but it may raise "
            "(scipy.linalg.eigh: mass matrix not positive definite) for "
            "level schemes where one level's reduced width is far larger "
            "than the others' in the same J^pi group, or for near-"
            "degenerate levels -- a large reduced width is not itself an "
            "error (molecular resonances and background poles "
            "legitimately carry large widths); the refusal is settled by "
            "M's positive-definiteness (Brune Eq. 20), not an open "
            "question -- b^T M b < 0 there would require imaginary "
            "formal reduced widths.")


def _check_energy_frame_is_excitation(config, root):
    model_node = _child(root, "model")
    if model_node is None:
        raise ValueError(
            f"{config}: no 'model:' block -- cannot verify "
            "model.energy_frame before transcribing AZURE2/pyazr "
            "level energies (excitation frame)")
    ef_node = _child(model_node, "energy_frame")
    frame = ef_node.value if ef_node is not None else "cm"
    if frame != "excitation":
        raise ValueError(
            f"{config}: model.energy_frame is {frame!r} (default when "
            "omitted is 'cm'), but AZURE2/pyazr MCMC chains store level "
            "energies in the compound-nucleus 'excitation' frame (MeV) -- "
            "transcribing them into a 'cm'-frame config would shift every "
            "level energy by the entrance separation energy. Set "
            "'energy_frame: excitation' in the config (matching "
            "`mrmpy import-azure2`).")


def _check_levels_interfere(config, root):
    """Refuse a config whose levels are not all one-matrix-per-J^pi:
    AZURE2 always makes same-J^pi levels interfere, so its parameters and
    posteriors do not describe a model with non-interfering levels or
    ``interference_group`` tags."""
    def scalar(node, key):
        n = _child(node, key)
        return None if n is None or n.value in ("null", "~", "") \
            else yaml.safe_load(n.value)

    mnode = _child(root, "model")
    default = True if mnode is None else scalar(mnode, "interference")
    default = True if default is None else bool(default)
    tags = {}
    for lv in _child(root, "levels").value:
        tag = scalar(lv, "interference_group")
        if not level_interferes(scalar(lv, "interference"), tag, default,
                                f"{config}: level {scalar(lv, 'jpi')}"):
            break
        tags.setdefault(parse_jpi(str(scalar(lv, "jpi"))), set()).add(tag)
    else:
        if all(len(t) < 2 for t in tags.values()):
            return
    raise ValueError(
        f"{config}: the levels use non-interfering levels or "
        "interference_group tags (a J^pi split over several level "
        "matrices), but AZURE2 always makes same-J^pi levels interfere, so "
        "AZURE2 parameters/posteriors cannot be transcribed into this "
        "model; use a config in which every level interferes")


def _resolve_pair_map(config, root, az, azr):
    """``{pair_name: R}`` for the YAML's pairs: exact from the ``.azr`` when
    given, otherwise positional (cross-checked against ``az``)."""
    levels_node = _child(root, "levels")
    pairs_node = _child(root, "pairs")
    pair_names = ([k.value for k, _ in pairs_node.value]
                  if pairs_node is not None else [])
    if azr is not None:
        # exact: resolve R from the .azr's own per-pair kinematics, no
        # positional assumption at all
        azr_pairs = parse_azr_pairs(azr)
        return _pair_to_r_map_from_azr(azr_pairs, pairs_node,
                                       pair_names, config, azr)
    # positional (the only mrmpy-side assumption without a .azr):
    # cross-check against parameters.out's own (l, s) per R vs. what
    # the YAML's existing widths: already declare for that pair --
    # raises on a detectable mismatch, warns when undetectable
    pair_to_r = _pair_to_r_map(pair_names)
    _check_positional_pair_mapping(pair_names, pair_to_r, az, config,
                                   levels_node)
    return pair_to_r


def _update_level_energy(energy_node, a, e_cfg, tol, energy_prior_sigma):
    """Edits giving a level's ``energy:`` the AZURE2 value ``a.energy_str``
    (+ re-centring its prior, or giving it a narrow default one)."""
    ev_node, ep_node, _ = _prior_nodes(energy_node, "normal")
    delta = a.energy - e_cfg
    if ep_node is not None:
        return [(*_span(ev_node), a.energy_str),
                (*_span(ep_node), a.energy_str)]
    lo_node, hi_node = _prior_nodes(energy_node, "uniform")[1:]
    if lo_node is not None:
        new_lo = float(lo_node.value) + delta
        new_hi = float(hi_node.value) + delta
        return [(*_span(ev_node), a.energy_str),
                (*_span(lo_node), f"{new_lo:.7g}"),
                (*_span(hi_node), f"{new_hi:.7g}")]
    sigma = energy_prior_sigma if energy_prior_sigma is not None else tol
    return _default_energy_prior_edit(energy_node, a.energy_str, sigma)


def _update_level_widths(text, lv, energy_node, a, pair_to_r, prior_frac,
                         prior_floor):
    """``(edits, n_channels)`` transcribing AZURE2 level ``a``'s channel
    values into the YAML level ``lv``'s ``widths:`` (inserting the block
    when it has none)."""
    widths_node = _child(lv, "widths")
    if widths_node is None:
        return ([_insert_widths_edit(text, energy_node, a.channels,
                                     pair_to_r, prior_frac, prior_floor)],
                len(a.channels))
    edits, n_ch = [], 0
    wmeta, wnodes = [], []
    for w in widths_node.value:
        l_node = _child(w, "l")
        s_node = _child(w, "s")
        pair_node = _child(w, "pair")
        wmeta.append((int(l_node.value),
                      float(s_node.value) if s_node is not None else None,
                      pair_node.value if pair_node is not None else None))
        wnodes.append(w)
    gmatch = _match_channels(wmeta, a.channels, pair_to_r)
    for w, g in zip(wnodes, gmatch):
        if g is None:
            continue
        wv, wp, wsig = _prior_nodes(w, "normal")
        w_delta = float(g) - float(wv.value)
        edits.append((*_span(wv), g))
        if wp is not None:
            edits.append((*_span(wp), g))
            if wsig is not None and prior_frac is not None:
                sigma = abs(float(g)) * prior_frac + prior_floor
                edits.append((*_span(wsig), f"{sigma:.7g}"))
        else:
            lo_node, hi_node = _prior_nodes(w, "uniform")[1:]
            if lo_node is not None:
                if prior_frac is not None:
                    hw = abs(float(g)) * prior_frac + prior_floor
                    new_lo, new_hi = float(g) - hw, float(g) + hw
                else:
                    new_lo = float(lo_node.value) + w_delta
                    new_hi = float(hi_node.value) + w_delta
                edits.append((*_span(lo_node), f"{new_lo:.7g}"))
                edits.append((*_span(hi_node), f"{new_hi:.7g}"))
            else:
                # no prior at all yet -- give it a default Gaussian
                # (see _DEFAULT_PRIOR_FRAC) so it doesn't silently
                # stay fixed/unfittable
                insert_at = wv.end_mark.index
                edits.append((insert_at, insert_at,
                             _default_width_prior(g, prior_frac,
                                                  prior_floor)))
        n_ch += 1
    return edits, n_ch


def _update_existing(config, az, tol, prior_frac, prior_floor,
                     energy_prior_sigma=None, azr=None):
    with open(config) as f:
        text = f.read()
    root = yaml.compose(text)
    _check_parametrization_is_brune(config, root)
    levels_node = _child(root, "levels")
    if levels_node is None:
        raise ValueError(f"{config}: no 'levels:' block")
    _check_levels_interfere(config, root)
    pair_to_r = _resolve_pair_map(config, root, az, azr)

    az_used = [False] * len(az)
    edits = []                      # (start, end, replacement)
    updated, unmatched_cfg = [], []

    for lv in levels_node.value:
        jpi_node = _child(lv, "jpi")
        energy_node = _child(lv, "energy")
        jval, jpar = parse_jpi(jpi_node.value)
        ev_node = _prior_nodes(energy_node, "normal")[0]
        e_cfg = float(ev_node.value)

        # find the nearest unused AZURE2 level of the same J^pi
        best, best_de = None, tol
        for i, a in enumerate(az):
            if az_used[i] or a.J != jval:
                continue
            if jpar is not None and a.parity != jpar:
                continue
            de = abs(a.energy - e_cfg)
            if de <= best_de:
                best, best_de = i, de
        if best is None:
            unmatched_cfg.append(f"{jpi_node.value} @ {e_cfg:g}")
            continue
        a = az[best]
        az_used[best] = True

        edits += _update_level_energy(energy_node, a, e_cfg, tol,
                                      energy_prior_sigma)
        w_edits, n_ch = _update_level_widths(text, lv, energy_node, a,
                                             pair_to_r, prior_frac,
                                             prior_floor)
        edits += w_edits
        updated.append((f"{jpi_node.value} @ {a.energy_str}", n_ch))

    # apply edits right-to-left so earlier offsets stay valid
    text = apply_edits(text, edits)

    unmatched_az = [f"{_jpi_label(a.J, a.parity)} @ {a.energy_str}"
                    for i, a in enumerate(az) if not az_used[i]]
    summary = dict(created=False, updated=updated,
                   unmatched_config=unmatched_cfg,
                   unmatched_azure=unmatched_az, n_values=len(edits))
    return text, summary


def _report(config, parameters, s):
    print(f"updated {config} from {parameters}", flush=True)
    print(f"  {len(s['updated'])} level(s) updated, "
          f"{s['n_values']} value(s) rewritten -> {s['out']}", flush=True)
    for name, n in s["updated"]:
        print(f"    {name:>18s}  ({n} channel value(s))", flush=True)
    if s["unmatched_config"]:
        print("  NOT in parameters.out (left unchanged): "
              + ", ".join(s["unmatched_config"]), flush=True)
    if s["unmatched_azure"]:
        print("  in parameters.out but not the YAML (not added): "
              + ", ".join(s["unmatched_azure"]), flush=True)


# ---------------------------------------------------------------------------
# 3. mrmpy update-par-azr2mcmc chain.h5 case.yaml
# ---------------------------------------------------------------------------
# Self-describing column labels: kind + the level's own (J^pi, energy),
# not just a positional index -- so a label is meaningful without also
# needing the .azr again at match time (--labels works standalone).
_LABEL_RE = re.compile(
    r"^(E|W):(?P<jpi>[0-9./]+[+-])@(?P<energy>-?[\d.]+)"
    r"(?::c(?P<c>\d+))?$")


def azure2_mcmc_labels(azr) -> list[str]:
    """Reconstruct an AZURE2+emcee chain's column labels from a project
    file (``.azr``).

    The chain's columns are exactly the fit's floated variables, level by
    level, with levels taken in ``.azr`` **file order** (the same order
    :func:`parse_azr_levels` returns them in -- deliberately *not*
    re-sorted by ``(J^pi, energy)`` or anything else): each level
    contributes its energy (iff not ``ENERGY_FIXED_INDEX``) followed by
    one entry per ``<levels>`` channel row, in ``.azr`` row order (iff
    not ``WIDTH_FIXED_INDEX``) -- confirmed convention. File order is
    authoritative, not just a convenient proxy for ``(J^pi, energy)``
    order: reading a chain always requires the *same* ``.azr`` that
    produced it (via ``azr=``/``--azr``), which is the one AZURE2 itself
    walked, in its own on-disk order, to build the column list in the
    first place. This matters because two distinct levels can
    legitimately share both ``J`` *and* energy (to within the levels'
    own precision) with different parity -- e.g. while the analyst is
    still deciding between the two and hasn't yet excluded one from the
    fit -- in which case re-sorting could silently disagree with
    AZURE2's own (file-order) column order; trusting file order avoids
    that failure mode entirely.

    Labels are mrmpy's own self-describing scheme -- ``E:{J^pi}@{energy}``
    for a level's energy, ``W:{J^pi}@{energy}:c{c}`` for its c-th channel
    row (1-based) -- not AZURE2's native label strings (those have not
    been cross-checked against a real label file; see the module
    docstring).
    """
    az_levels = parse_azr_levels(azr)
    labels = []
    for lv in az_levels:
        jpi = _jpi_label(lv.J, lv.parity)
        if not lv.energy_fixed:
            labels.append(f"E:{jpi}@{lv.energy_str}")
        for c, (_R, _l, _s, _v, width_fixed) in enumerate(lv.channels,
                                                          start=1):
            if width_fixed:
                continue
            labels.append(f"W:{jpi}@{lv.energy_str}:c{c}")
    return labels


def update_config_from_mcmc_chain(chain, config, *, out=None, azr=None,
                                  labels=None,
                                  discard=0, thin=1, tol=LEVEL_TOL) -> dict:
    """Copy a ``pyazr`` RWA (``params_rwa``) emcee posterior chain's
    marginal mean/std into a case YAML's ``prior: {normal: [mean, std]}``.

    .. warning::
       This function transcribes chain columns **verbatim** into YAML
       Brune level energies (MeV) and reduced-width amplitudes
       (:math:`\\mathrm{MeV}^{1/2}`), with **no** unit or width-to-RWA
       conversion. It expects ``pyazr`` RWA chains (``params_rwa`` in
       MeV / :math:`\\mathrm{MeV}^{1/2}`), **NOT** BRICK or AZURE2
       observed-width chains (which store observed partial widths
       :math:`\\pm\\Gamma` in eV and ANCs :math:`\\pm C` in
       :math:`\\mathrm{fm}^{-1/2}`, or formal reduced widths under
       ``--no-transform``). A :class:`UserWarning` is always emitted as a
       reminder to verify the chain's parametrization and units.

    ``config`` must declare ``model.parametrization: brune`` and
    ``model.energy_frame: excitation`` (refused with :class:`ValueError`
    before any file is written otherwise).

    ``chain`` is an emcee ``HDFBackend`` ``.h5`` file. One of
    ``labels`` (explicit column labels, see :func:`azure2_mcmc_labels` for
    the format) or ``azr`` (reconstruct via :func:`azure2_mcmc_labels`)
    must be given (if both are, ``labels`` wins). Labels starting with
    ``n_``/``TT_`` (AZURE2 normalization/target-integration columns -- not
    applicable to mrmpy) are always skipped, counted and reported, never
    an error.

    For each remaining label: an ``E:...`` label targets the matching
    closest not-yet-used level's (by ``J^pi`` + energy, tolerance ``tol``
    MeV) ``energy:`` node; a ``W:...:c{c}`` label targets its c-th
    declared ``widths:`` entry (matched positionally -- the same fallback
    :func:`update_config_from_azure2` uses when it cannot resolve
    ``l``/``s`` unambiguously).

    Every matched parameter's ``value:`` is set to the column mean and
    its ``prior:`` to ``{normal: [mean, std]}`` (``std`` with ``ddof=1``),
    inserting a ``prior:`` node if one is not already there. Unmatched
    labels or YAML parameters with no corresponding column are reported,
    never guessed at.

    Returns a summary dict and prints a human-readable report.
    """
    if labels is None and azr is None:
        raise ValueError("give one of labels= or azr=")
    if labels is None:
        labels = azure2_mcmc_labels(azr)

    import emcee

    backend = emcee.backends.HDFBackend(chain, read_only=True)
    samples = backend.get_chain(discard=discard, thin=thin, flat=True)
    if samples.shape[1] != len(labels):
        raise ValueError(
            f"{chain}: chain has {samples.shape[1]} columns but "
            f"{len(labels)} labels were given/reconstructed -- pass "
            "--labels explicitly (see azure2_mcmc_labels caveats)")

    with open(config) as f:
        text = f.read()
    root = yaml.compose(text)
    _check_parametrization_is_brune(config, root)
    _check_energy_frame_is_excitation(config, root)
    levels_node = _child(root, "levels")
    if levels_node is None:
        raise ValueError(f"{config}: no 'levels:' block")
    _check_levels_interfere(config, root)

    warnings.warn(
        "update_config_from_mcmc_chain transcribes chain columns verbatim "
        "into Brune reduced-width amplitudes (MeV^(1/2)) and excitation "
        "energies (MeV). It expects pyazr RWA chains ('params_rwa' in MeV / "
        "MeV^(1/2)), NOT BRICK or AZURE2 observed-width chains (+/-Gamma in "
        "eV, ANCs +/-C in fm^(-1/2), or --no-transform formal widths). "
        "Verify the chain's parametrization and units before fitting.",
        UserWarning, stacklevel=2)

    edits = []
    matched, unmatched, n_skipped_norm = [], [], 0
    used, level_of = set(), {}  # chain level (jpi, energy) -> (index, node)

    for col, label in enumerate(labels):
        if label.startswith("n_") or label.startswith("TT_"):
            n_skipped_norm += 1
            continue
        m = _LABEL_RE.match(label)
        if not m:
            unmatched.append(label)
            continue
        kind, jpi_str, energy_str, c_str = (m.group(1), m.group("jpi"),
                                            m.group("energy"), m.group("c"))
        key = (jpi_str, energy_str)
        if key not in level_of:
            hit = _closest_unused_level(
                levels_node, jpi_str.__eq__, float(energy_str), tol, used)
            if hit is not None:
                used.add(hit[0])
            level_of[key] = hit
        if level_of[key] is None:
            unmatched.append(label)
            continue
        target_lv = level_of[key][1]

        mean = float(np.mean(samples[:, col]))
        std = float(np.std(samples[:, col], ddof=1))

        if kind == "E":
            node = _child(target_lv, "energy")
            edits += _set_value_and_normal_prior(node, mean, std)
            matched.append(label)
            continue

        # width: c-th declared width, 1-based
        c = int(c_str)
        widths_node = _child(target_lv, "widths")
        if widths_node is None or c > len(widths_node.value):
            unmatched.append(label)
            continue
        w = widths_node.value[c - 1]
        edits += _set_value_and_normal_prior(w, mean, std)
        matched.append(label)

    text = apply_edits(text, edits)

    out = out or config
    write_text_atomic(out, text)
    summary = dict(matched=matched, unmatched=unmatched,
                   n_skipped_norm=n_skipped_norm, n_labels=len(labels),
                   out=out)
    _report_mcmc(config, chain, summary)
    return summary


def _set_value_and_normal_prior(node, mean, std):
    """Edits to set a value/width node's ``value:`` to ``mean`` and its
    ``prior:`` to ``{normal: [mean, std]}``, inserting either if absent."""
    edits = []
    if isinstance(node, yaml.ScalarNode):
        # bare scalar -> rewrite as {value: mean, prior: {normal: [...]}}
        edits.append((*_span(node),
                     f"{{value: {mean:.7g}"
                     f"{_prior_text(f'{mean:.7g}', f'{std:.7g}')}}}"))
        return edits
    value_node, mnode, snode = _prior_nodes(node, "normal")
    edits.append((*_span(value_node), f"{mean:.7g}"))
    if mnode is not None:
        edits.append((*_span(mnode), f"{mean:.7g}"))
        edits.append((*_span(snode), f"{std:.7g}"))
    else:
        # no prior node yet -- append one right after the value node
        insert_at = value_node.end_mark.index
        edits.append((insert_at, insert_at,
                     _prior_text(f"{mean:.7g}", f"{std:.7g}")))
    return edits


def _report_mcmc(config, chain, s):
    print(f"updated {config} from {chain}", flush=True)
    print(f"  {len(s['matched'])}/{s['n_labels']} column(s) matched "
          f"-> {s['out']}", flush=True)
    if s["n_skipped_norm"]:
        print(f"  {s['n_skipped_norm']} normalization/target-integration "
              "column(s) ignored (not applicable to mrmpy)", flush=True)
    if s["unmatched"]:
        print("  unmatched columns: " + ", ".join(s["unmatched"]),
              flush=True)
