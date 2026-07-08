"""Import/refresh a case YAML from AZURE2 artifacts.

AZURE2 analyses live in three separate files, and this module offers one
verb per artifact rather than one verb overloading all three:

* :func:`import_azure2_project` (CLI: ``mrmpy import-azure2 project.azr``)
  reads the AZURE2 **project file** (``.azr``) and builds/refreshes a case
  YAML's ``pairs:``, ``levels:`` (``J^pi`` and energy only) and
  ``reaction.entrance``/``reaction.exit``. This is the only place pair
  kinematics and the level list come from -- ``parameters.out`` does not
  carry them, and a ``.h5`` posterior chain carries no labels at all.

* :func:`update_config_from_azure2` (CLI: ``mrmpy update-par-azr2out
  parameters.out case.yaml``) transcribes AZURE2's *physical* (Brune)
  level parameters -- each level's ``E_level`` and per-channel internal
  reduced-width amplitude ``g_int`` -- from ``parameters.out`` into an
  **existing** case YAML's matching levels, at the character level (only
  the affected numeric literals change; comments/formatting survive).
  If a matched level has no ``widths:`` key yet, one is inserted.

* :func:`update_config_from_mcmc_chain` (CLI: ``mrmpy update-par-azr2mcmc
  chain.h5 case.yaml``) copies an AZURE2+emcee posterior chain's marginal
  mean/std per column into the corresponding YAML parameter's ``prior:
  {normal: [mean, std]}``. The ``.h5`` file itself carries no column
  labels (they are an AZURE2-side artifact); give them explicitly with
  ``--labels`` or best-effort reconstruct them from the project file with
  ``--azr`` (recommended together with ``--parameters`` to also resolve
  each width's ``l``/``s``). The chain's columns are the fit's floated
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

import os
import re
from fractions import Fraction
from typing import NamedTuple

import yaml

from .channels import parse_jpi

_HEADER = re.compile(
    r"J\s*=\s*([\d.]+)\s*([+-])\s+E_level\s*=\s*(-?[\d.]+)\s*MeV")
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
                              # not named in the reviewed column list but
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
SEPARATION_ENERGY_INDEX = 22  # confirmed against real S_n/S_alpha(18O)
                              # values; column 21 is a compound-nucleus-
                              # wide reference AZURE2 uses internally and
                              # is NOT the per-pair separation energy --
                              # never parse it
CHANNEL_RADIUS_INDEX = 27

# .azr <segmentsData> row indices -- parsed only insofar as needed to
# *skip* dataset-normalization columns; mrmpy never imports these (direct-
# data AZURE2 normalizations have no THM/mrmpy counterpart)
DATA_INCLUDE_INDEX = 0
DATA_IN_CHANNEL_INDEX = 1
DATA_OUT_CHANNEL_INDEX = 2
DATA_NORM_FACTOR_INDEX = 8
DATA_VARY_NORM_INDEX = 9
DATA_FILEPATH_INDEX = 11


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
        # channels: list of (l, s, g_int_str)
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
            if c is not None and cur is not None:
                cur.channels.append(
                    (int(c.group(2)), float(c.group(3)), c.group(4)))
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
    with open(path) as f:
        text = f.read()
    m = _LEVELS_BLOCK.search(text)
    if m is None:
        raise ValueError(f"{path}: no <levels>...</levels> block found "
                         "(not an AZURE2 .azr project file)")
    pairs: dict[int, AzrPair] = {}
    for line in m.group(1).splitlines():
        tok = line.split()
        if len(tok) < 28:
            continue
        R = int(tok[CHANNEL_INDEX])
        if R in pairs:
            continue
        pairs[R] = AzrPair(a1=int(tok[17]), a2=int(tok[18]),
                           z1=int(tok[19]), z2=int(tok[20]),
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
    with open(path) as f:
        text = f.read()
    m = _LEVELS_BLOCK.search(text)
    if m is None:
        raise ValueError(f"{path}: no <levels>...</levels> block found "
                         "(not an AZURE2 .azr project file)")
    levels: dict[int, dict] = {}
    order: list[int] = []
    for line in m.group(1).splitlines():
        tok = line.split()
        if len(tok) < WIDTH_INDEX + 1:
            continue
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
def _child(mapping, key):
    """Value node for ``key`` in a compose()d MappingNode, or None."""
    if not isinstance(mapping, yaml.MappingNode):
        return None
    for k, v in mapping.value:
        if k.value == key:
            return v
    return None


def _child_kv(mapping, key):
    """``(key_node, value_node)`` for ``key`` in a MappingNode, or
    ``(None, None)``."""
    if not isinstance(mapping, yaml.MappingNode):
        return None, None
    for k, v in mapping.value:
        if k.value == key:
            return k, v
    return None, None


def _span(node):
    """(start, end) character offsets of a node in the source."""
    return node.start_mark.index, node.end_mark.index


def _line_start(text, index):
    """Character offset of the start of the line containing ``index``."""
    return text.rfind("\n", 0, index) + 1


def _indent_of(text, index):
    """Leading whitespace of the line containing ``index``."""
    start = _line_start(text, index)
    line = text[start:text.index("\n", start) if "\n" in text[start:]
                else len(text)]
    return line[:len(line) - len(line.lstrip(" "))]


def _value_and_prior_nodes(node):
    """For an ``energy``/``width`` value that is either a bare scalar or a
    ``{value:, prior: {normal: [mean, sigma]}}`` mapping, return
    ``(value_node, prior_mean_node_or_None, prior_sigma_node_or_None)``."""
    if isinstance(node, yaml.ScalarNode):
        return node, None, None
    value_node = _child(node, "value")
    prior_mean = prior_sigma = None
    prior = _child(node, "prior")
    normal = _child(prior, "normal") if prior is not None else None
    if isinstance(normal, yaml.SequenceNode) and len(normal.value) == 2:
        prior_mean, prior_sigma = normal.value
    return value_node, prior_mean, prior_sigma


def _prior_bounds_nodes(node):
    """Like :func:`_value_and_prior_nodes`, but for a ``uniform`` prior:
    returns ``(value_node, lo_node_or_None, hi_node_or_None)``."""
    if isinstance(node, yaml.ScalarNode):
        return node, None, None
    value_node = _child(node, "value")
    lo = hi = None
    prior = _child(node, "prior")
    uniform = _child(prior, "uniform") if prior is not None else None
    if isinstance(uniform, yaml.SequenceNode) and len(uniform.value) == 2:
        lo, hi = uniform.value
    return value_node, lo, hi


def _match_channels(width_meta, az_channels):
    """Align each YAML width to an AZURE2 channel.

    ``width_meta`` is ``[(l, s_or_None), ...]`` per YAML width;
    ``az_channels`` is the level's ``[(l, s, g_str), ...]``.  Returns a
    list, one entry per width: the matching ``g_str`` or None.  Matches on
    ``l`` (and ``s`` when the YAML gives it), consuming AZURE2 rows in
    order so several same-``l`` channels map by position."""
    used = [False] * len(az_channels)
    out = []
    for wl, ws in width_meta:
        g = None
        for i, (al, as_, gi) in enumerate(az_channels):
            if used[i] or al != wl:
                continue
            if ws is not None and abs(ws - as_) > 1e-6:
                continue
            used[i] = True
            g = gi
            break
        out.append(g)
    return out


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
class TargetExistsError(FileExistsError):
    """Raised by :func:`import_azure2_project` when ``out`` exists and
    ``overwrite`` is not set."""


def import_azure2_project(azr, out=None, overwrite=False) -> dict:
    """Build or refresh a case YAML's ``pairs:``, ``levels:`` (``J^pi``,
    energy) and ``reaction.entrance``/``reaction.exit`` from an AZURE2
    project file (``.azr``).

    ``out`` defaults to ``azr`` with its extension replaced by
    ``.yaml``. If ``out`` does not exist, a new scaffold is written (see
    :func:`_azr_scaffold`): the levels are fully populated with zero,
    fixed, placeholder (``l: 0``) widths -- run
    :func:`update_config_from_azure2` afterwards to fill in the real
    per-channel ``l``/``s``/value from ``parameters.out``.

    If ``out`` **exists**, ``overwrite`` must be ``True`` (the CLI prompts
    for this; the library raises :class:`TargetExistsError` otherwise). In
    that case only ``pairs:``, ``levels:`` and
    ``reaction.entrance``/``reaction.exit`` are touched, at the character
    level: matched old levels (by ``J^pi``+energy, tolerance ``1e-3``
    MeV) keep their existing ``widths:`` verbatim; unmatched new levels
    get zero-placeholder widths; old levels absent from this ``.azr`` are
    dropped and reported. Every other section (``name:``, ``model:``,
    ``data:``, ``fit:``, ``normalization_anchor:`` and every other
    ``reaction:`` key) is left byte-for-byte untouched.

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

    with open(out, "w") as f:
        f.write(text)
    summary["out"] = out
    _report_import(azr, summary)
    return summary


def _pairs_block_text(pairs, names, indent="  "):
    lines = []
    for i, nm in enumerate(names):
        p = pairs.get(i + 1)
        if p is not None:
            lines.append(
                f"{indent}{nm}: {{mass1: {p.a1}, mass2: {p.a2}, "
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
    lines.append(f'    group: "{jpi}"    # same-J^pi levels interfere '
                 "(AZURE2 convention)")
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
        "# reaction binding energy, the model grid or the data.",
        "",
        "name: AZURE2 import            # >>> EDIT display name",
        "",
        "pairs:",
        "  # mass1/mass2 are AZURE2 mass numbers (A), not exact atomic",
        "  # masses -- >>> EDIT to the real isotope masses in amu if "
        "precision",
        "  # matters; z1/z2/radius/separation_energy are from the "
        ".azr project.",
        _pairs_block_text(pairs, names),
        "",
        "levels:",
    ]
    for lv in az_levels:
        lines += _level_block_lines(lv, names)
    lines += [
        "",
        "reaction:",
        "  # >>> EDIT binding_energy/sigma_res/norm",
        f"  entrance: {names[0]}",
        f"  exit: {names[1] if len(names) > 1 else names[0]}",
        "  binding_energy: 0.0          # THM transferred-particle binding",
        "  sigma_res: 0.0               # Gaussian resolution (1 sigma, MeV)",
        "  norm: 1.0",
        "",
        "model:",
        "  # >>> EDIT the entrance-c.m. e_grid to span your data",
        "  e_grid: [{start: 0.0, stop: 1.0, step: 1.0e-3}]",
        f"  er_bounds: [{lo}, {hi}]      # brackets every level energy",
        "  energy_frame: excitation     # AZURE2 E_level are excitation "
        "energies",
        "  parametrization: brune",
        "",
        "data:",
        "  # >>> EDIT: a CSV with columns E, Y, DY, or inline E/Y/DY lists",
        "  file: data/REPLACE_ME.csv",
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
    reaction_node = _child(root, "reaction")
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
        best, best_de = None, 1e-3
        for i, old in enumerate(old_levels):
            if old_used[i]:
                continue
            jpi_node = _child(old, "jpi")
            jval, jpar = parse_jpi(jpi_node.value)
            if jval != lv.J or (jpar is not None and jpar != lv.parity):
                continue
            ev_node, _, _ = _value_and_prior_nodes(_child(old, "energy"))
            de = abs(float(ev_node.value) - lv.energy)
            if de <= best_de:
                best, best_de = i, de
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
              f"{_value_and_prior_nodes(_child(old_levels[i], 'energy'))[0].value}"
              for i in sorted(old_only_idx)]
    edits.append((*_span(levels_node),
                 _replace_node_block(text, levels_node,
                                     "\n".join(lines))))

    # (c) reaction.entrance / reaction.exit
    if reaction_node is not None:
        ent = _child(reaction_node, "entrance")
        exi = _child(reaction_node, "exit")
        if ent is not None:
            edits.append((*_span(ent), names[0]))
        if exi is not None:
            edits.append((*_span(exi),
                         names[1] if len(names) > 1 else names[0]))

    for start, end, repl in sorted(edits, key=lambda e: e[0], reverse=True):
        text = text[:start] + repl + text[end:]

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
                              tol=1e-3, prior_frac=None,
                              prior_floor=0.0,
                              energy_prior_sigma=None) -> dict:
    """Transcribe AZURE2 ``parameters.out`` into an **existing** case YAML.

    ``parameters`` is the AZURE2 ``parameters.out`` path; ``config`` must
    already exist (use :func:`import_azure2_project` first to create it
    from a ``.azr`` project file). Matching levels are updated in place,
    at the character level (only the affected numeric literals change):
    levels are matched by ``J^pi`` and energy to within ``tol`` MeV,
    channels to AZURE2 ``R`` rows by orbital ``l`` (and channel spin
    ``s``), falling back to declaration order when several channels share
    ``l``. A matched level with no ``widths:`` key yet has one inserted,
    with ``l``/``s`` taken positionally from the YAML's own declared pair
    order. Only levels in *both* files are touched; anything unmatched on
    either side is reported, never guessed at.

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
                                     prior_floor, energy_prior_sigma)

    out = out or config
    with open(out, "w") as f:
        f.write(text)
    summary["out"] = out
    _report(config, parameters, summary)
    return summary


def _default_width_prior(g, prior_frac, prior_floor):
    """``, prior: {normal: [g, sigma]}`` text for a brand-new width prior
    (see ``_DEFAULT_PRIOR_FRAC``)."""
    frac = prior_frac if prior_frac is not None else _DEFAULT_PRIOR_FRAC
    sigma = abs(float(g)) * frac + prior_floor
    return f", prior: {{normal: [{g}, {sigma:.7g}]}}"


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
                f"{{value: {energy_str}, prior: {{normal: "
                f"[{energy_str}, {sigma:.7g}]}}}}")]
    value_node = _child(energy_node, "value")
    insert_at = value_node.end_mark.index
    return [(*_span(value_node), energy_str),
           (insert_at, insert_at,
            f", prior: {{normal: [{energy_str}, {sigma:.7g}]}}")]


def _insert_widths_edit(text, lv, energy_node, az_channels, pair_names,
                        prior_frac, prior_floor):
    """Build the (start, start, block_text) insertion edit for a level
    that has no ``widths:`` key yet, positionally matching ``az_channels``
    to the YAML's declared pair order. Each new width gets a default
    prior (see ``_default_width_prior``) so it is immediately fittable."""
    indent = _indent_of(text, energy_node.start_mark.index)
    end = energy_node.end_mark.index
    insert_at = text.index("\n", end) + 1
    lines = [f"{indent}widths:"]
    for i, (l, s, g) in enumerate(az_channels):
        pair = pair_names[i] if i < len(pair_names) else f"pair{i + 1}"
        spart = f", s: {s:g}" if s else ""
        prior = _default_width_prior(g, prior_frac, prior_floor)
        lines.append(f"{indent}  - {{pair: {pair}, l: {l}{spart}, "
                     f"value: {g}{prior}}}")
    block = "\n".join(lines) + "\n"
    return insert_at, insert_at, block


def _update_existing(config, az, tol, prior_frac, prior_floor,
                     energy_prior_sigma=None):
    with open(config) as f:
        text = f.read()
    root = yaml.compose(text)
    levels_node = _child(root, "levels")
    if levels_node is None:
        raise ValueError(f"{config}: no 'levels:' block")
    pairs_node = _child(root, "pairs")
    pair_names = ([k.value for k, _ in pairs_node.value]
                  if pairs_node is not None else [])

    az_used = [False] * len(az)
    edits = []                      # (start, end, replacement)
    updated, unmatched_cfg = [], []

    for lv in levels_node.value:
        jpi_node = _child(lv, "jpi")
        energy_node = _child(lv, "energy")
        jval, jpar = parse_jpi(jpi_node.value)
        ev_node, ep_node, _ = _value_and_prior_nodes(energy_node)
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

        # energy (+ re-centre its prior, or give it a narrow default one)
        n_ch = 0
        delta = a.energy - e_cfg
        if ep_node is not None:
            edits.append((*_span(ev_node), a.energy_str))
            edits.append((*_span(ep_node), a.energy_str))
        else:
            lo_node, hi_node = _prior_bounds_nodes(energy_node)[1:]
            if lo_node is not None:
                edits.append((*_span(ev_node), a.energy_str))
                new_lo = float(lo_node.value) + delta
                new_hi = float(hi_node.value) + delta
                edits.append((*_span(lo_node), f"{new_lo:.7g}"))
                edits.append((*_span(hi_node), f"{new_hi:.7g}"))
            else:
                sigma = (energy_prior_sigma if energy_prior_sigma is not None
                        else tol)
                edits.extend(_default_energy_prior_edit(
                    energy_node, a.energy_str, sigma))

        # widths
        widths_node = _child(lv, "widths")
        if widths_node is None:
            edits.append(_insert_widths_edit(text, lv, energy_node,
                                             a.channels, pair_names,
                                             prior_frac, prior_floor))
            n_ch = len(a.channels)
            updated.append((f"{jpi_node.value} @ {a.energy_str}", n_ch))
            continue

        wmeta, wnodes = [], []
        for w in widths_node.value:
            l_node = _child(w, "l")
            s_node = _child(w, "s")
            wmeta.append((int(l_node.value),
                          float(s_node.value) if s_node is not None else None))
            wnodes.append(w)
        gmatch = _match_channels(wmeta, a.channels)
        for w, g in zip(wnodes, gmatch):
            if g is None:
                continue
            wv, wp, wsig = _value_and_prior_nodes(w)
            w_delta = float(g) - float(wv.value)
            edits.append((*_span(wv), g))
            if wp is not None:
                edits.append((*_span(wp), g))
                if wsig is not None and prior_frac is not None:
                    sigma = abs(float(g)) * prior_frac + prior_floor
                    edits.append((*_span(wsig), f"{sigma:.7g}"))
            else:
                lo_node, hi_node = _prior_bounds_nodes(w)[1:]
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
        updated.append((f"{jpi_node.value} @ {a.energy_str}", n_ch))

    # apply edits right-to-left so earlier offsets stay valid
    for start, end, repl in sorted(edits, key=lambda e: e[0], reverse=True):
        text = text[:start] + repl + text[end:]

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


def azure2_mcmc_labels(azr, parameters=None) -> list[str]:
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
    docstring). ``parameters`` is accepted for API symmetry with the
    other verbs but currently unused (``.azr`` alone gives everything
    this scheme needs).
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
                                  parameters=None, labels=None,
                                  discard=0, thin=1) -> dict:
    """Copy an AZURE2+emcee posterior chain's marginal mean/std into a
    case YAML's ``prior: {normal: [mean, std]}``.

    ``chain`` is an emcee ``HDFBackend`` ``.h5`` file. Exactly one of
    ``labels`` (explicit column labels, see :func:`azure2_mcmc_labels` for
    the format) or ``azr`` (reconstruct via :func:`azure2_mcmc_labels`)
    must be given; ``parameters`` is accepted for CLI symmetry but not
    currently used by the reconstruction. Labels starting with
    ``n_``/``TT_`` (AZURE2 normalization/target-integration columns -- not
    applicable to mrmpy) are always skipped, counted and reported, never
    an error.

    For each remaining label: an ``E:...`` label targets the matching
    level's (by ``J^pi`` + energy, tolerance 1e-3 MeV) ``energy:`` node; a
    ``W:...:c{c}`` label targets its c-th declared ``widths:`` entry
    (matched positionally -- the same fallback
    :func:`update_config_from_azure2` uses when it cannot resolve
    ``l``/``s`` unambiguously). No further distinction is made between
    AZURE2's open-channel ``Gamma`` and bound-channel ANC-like ``C``
    columns -- both are transcribed identically (confirmed: no unit
    conversion between them for this purpose).

    Every matched parameter's ``value:`` is set to the column mean and
    its ``prior:`` to ``{normal: [mean, std]}`` (``std`` with ``ddof=1``),
    inserting a ``prior:`` node if one is not already there. Unmatched
    labels or YAML parameters with no corresponding column are reported,
    never guessed at.

    Returns a summary dict and prints a human-readable report.
    """
    import numpy as np

    if (labels is None) == (azr is None):
        if labels is None:
            raise ValueError("give one of labels= or azr=")
    if labels is None:
        labels = azure2_mcmc_labels(azr, parameters=parameters)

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
    levels_node = _child(root, "levels")
    if levels_node is None:
        raise ValueError(f"{config}: no 'levels:' block")

    edits = []
    matched, unmatched, n_skipped_norm = [], [], 0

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
        target_lv = None
        for lv in levels_node.value:
            jpi_node = _child(lv, "jpi")
            if jpi_node.value != jpi_str:
                continue
            e_node, _, _ = _value_and_prior_nodes(_child(lv, "energy"))
            if abs(float(e_node.value) - float(energy_str)) <= 1e-3:
                target_lv = lv
                break
        if target_lv is None:
            unmatched.append(label)
            continue

        mean = float(np.mean(samples[:, col]))
        std = float(np.std(samples[:, col], ddof=1))

        if kind == "E":
            node = _child(target_lv, "energy")
            edits += _set_value_and_normal_prior(text, node, mean, std)
            matched.append(label)
            continue

        # width: c-th declared width, 1-based
        c = int(c_str)
        widths_node = _child(target_lv, "widths")
        if widths_node is None or c > len(widths_node.value):
            unmatched.append(label)
            continue
        w = widths_node.value[c - 1]
        edits += _set_value_and_normal_prior(text, w, mean, std)
        matched.append(label)

    for start, end, repl in sorted(edits, key=lambda e: e[0], reverse=True):
        text = text[:start] + repl + text[end:]

    out = out or config
    with open(out, "w") as f:
        f.write(text)
    summary = dict(matched=matched, unmatched=unmatched,
                   n_skipped_norm=n_skipped_norm, n_labels=len(labels),
                   out=out)
    _report_mcmc(config, chain, summary)
    return summary


def _set_value_and_normal_prior(text, node, mean, std):
    """Edits to set a value/width node's ``value:`` to ``mean`` and its
    ``prior:`` to ``{normal: [mean, std]}``, inserting either if absent."""
    edits = []
    if isinstance(node, yaml.ScalarNode):
        # bare scalar -> rewrite as {value: mean, prior: {normal: [...]}}
        edits.append((*_span(node),
                     f"{{value: {mean:.7g}, prior: {{normal: "
                     f"[{mean:.7g}, {std:.7g}]}}}}"))
        return edits
    value_node = _child(node, "value")
    edits.append((*_span(value_node), f"{mean:.7g}"))
    prior = _child(node, "prior")
    normal = _child(prior, "normal") if prior is not None else None
    if isinstance(normal, yaml.SequenceNode) and len(normal.value) == 2:
        mnode, snode = normal.value
        edits.append((*_span(mnode), f"{mean:.7g}"))
        edits.append((*_span(snode), f"{std:.7g}"))
    else:
        # no prior node yet -- append one right after the value node
        insert_at = value_node.end_mark.index
        edits.append((insert_at, insert_at,
                     f", prior: {{normal: [{mean:.7g}, {std:.7g}]}}"))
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
