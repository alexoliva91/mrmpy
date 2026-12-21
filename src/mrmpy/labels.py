r"""Publication-quality (LaTeX) axis labels for the corner plots.

The analysis-facing parameter names (``"2+@0.25.E"``,
``"2+@0.25.alpha_l5"``, ...) are unambiguous and greppable, but not what
belongs on a figure in a paper.  :func:`tex_labels` builds
matplotlib-mathtext labels for every parameter instead, following the
standard R-matrix notation:

* resonance energies         ``$E_{2^+_1}$``
* reduced-width amplitudes   ``$\gamma_{\alpha,2^+_1}$``
* observed partial widths    ``$\Gamma_{\alpha,2^+_1}$``
* squared ANCs               ``$C^2_{\alpha,2^+_1}$``
* normalizations             ``$N_{\mathrm{exp1}}$``

The width subscripts run *channel first, then level*: the emitting
channel (particle symbol, with the orbital ``l`` appended only when a
level couples to that pair through more than one partial wave), then
the level as ``J^pi`` with a 1-based per-``J^pi`` index (the i-th level
of that ``J^pi``), so several same-``J^pi`` levels stay distinct.  The
tokens compose: overriding a pair's token (e.g. ``alpha`` -> ``\alpha``)
or a level's token (``2^+_2``) propagates consistently into every
gamma/Gamma/ANC/energy label built from it.  Overrides come from the
YAML config's ``tex:`` keys on pairs, levels and datasets (see
``examples/cases/template.yaml``), or directly through this function's
arguments.

Enable on the command line with ``--labels tex`` (``mrmpy fit`` /
``plot`` / ``widths``) or persistently with ``fit: {labels: tex}`` in
the config; the default (``plain``) keeps the parameter names.  The
labels are plain matplotlib mathtext -- no LaTeX installation needed.
"""

from __future__ import annotations

from fractions import Fraction

from .model import _pair_label

_PARITY = {1: "^{+}", -1: "^{-}", None: ""}


def _tex_j(jr):
    """``0.5 -> "1/2"``, ``2.0 -> "2"``."""
    fr = Fraction(jr).limit_denominator(16)
    return (str(fr.numerator) if fr.denominator == 1
            else f"{fr.numerator}/{fr.denominator}")


def _channel_token(g, ch, pair_tex):
    """Particle token for a channel, with the orbital ``l`` (and channel
    spin ``s``) appended only when it is needed to tell this pair's
    channels within the group apart -- so a pair feeding the level
    through a single partial wave shows just its symbol."""
    pt = pair_tex.get(_pair_label(ch.pair),
                      rf"\mathrm{{{_pair_label(ch.pair)}}}")
    if sum(1 for c in g.channels if c.pair == ch.pair) == 1:
        return pt                                    # pair is unambiguous
    if sum(1 for c in g.channels
           if (c.pair, c.l) == (ch.pair, ch.l)) > 1:
        return rf"{pt}_{{{ch.l},s={ch.s:g}}}"        # also split on s
    return rf"{pt}_{{{ch.l}}}"


def tex_labels(model, datasets=None, pair_tex=None, level_tex=None,
              dataset_tex=None):
    r"""Mathtext labels for every parameter of ``model`` (physics) and,
    if given, ``datasets`` (the per-dataset normalisation nuisances --
    normalisation lives on ``mrmpy.spec.DataSet``, not on ``Reaction``).

    Returns ``{"sampled": {...}, "width": {...}, "anc2": {...}, "anc2t":
    {...}}``, each
    mapping every physics entry of ``model.param_names`` (plus, if
    ``datasets`` is given, each dataset's ``f"{label}.norm"``) to a label:
    ``sampled`` for the posterior corner (``E``/``gamma``/``N``),
    ``width``/``anc2``/``anc2t`` for the derived-width corner (same
    energies, ``Gamma``, ``C^2`` or ``\tilde{C}^2`` for the channels).

    Reduced/observed widths read ``\gamma_{channel, level}`` /
    ``\Gamma_{channel, level}`` -- emitting channel first, then the
    level, which is ``J^pi`` with a 1-based index (the i-th level of
    that ``J^pi``, so several same-``J^pi`` levels stay distinct).

    ``pair_tex`` maps a pair name to its particle token (e.g.
    ``{"alpha": r"\alpha"}``); ``level_tex`` maps a flattened level
    position ``(group_index, level_index)`` to its level token (e.g.
    ``"2^+_2"``, replacing the auto ``J^pi``-with-index); ``dataset_tex``
    maps a dataset's label to its normalization token.  Anything not
    overridden is auto-generated.
    """
    pair_tex = dict(pair_tex or {})
    level_tex = dict(level_tex or {})
    dataset_tex = dict(dataset_tex or {})
    names = model.param_names

    # level tokens: J^pi with a 1-based per-J^pi index, so several levels
    # of the same J^pi read 5^-_1, 5^-_2, ... (overridable via level_tex)
    flat_levels = [(gi, li) for gi, g in enumerate(model.groups)
                   for li in range(len(g.levels))]
    seen, ltok = {}, {}
    for gi, li in flat_levels:
        jp = (model.groups[gi].jr, model.groups[gi].parity)
        seen[jp] = seen.get(jp, 0) + 1
        tok = _tex_j(jp[0]) + _PARITY[jp[1]] + f"_{{{seen[jp]}}}"
        ltok[(gi, li)] = level_tex.get((gi, li), tok)

    out = {"sampled": {}, "width": {}, "anc2": {}, "anc2t": {}}
    for gi, li in flat_levels:
        g = model.groups[gi]
        lt = ltok[(gi, li)]
        ename = names[model.param_index((gi, li), "E")]
        for d in out.values():
            d[ename] = rf"$E_{{{lt}}}$"
        for ci, ch in enumerate(g.channels):
            nm = names[model.param_index((gi, li), ci)]
            ct = _channel_token(g, ch, pair_tex)
            out["sampled"][nm] = rf"$\gamma_{{{ct},{lt}}}$"
            out["width"][nm] = rf"$\Gamma_{{{ct},{lt}}}$"
            out["anc2"][nm] = rf"$C^2_{{{ct},{lt}}}$"
            out["anc2t"][nm] = rf"$\tilde{{C}}^2_{{{ct},{lt}}}$"
    for ds in datasets or []:
        base = ds.name
        nm = f"{base}.norm"
        rt = dataset_tex.get(base, rf"\mathrm{{{base}}}")
        for d in out.values():
            d[nm] = rf"$N_{{{rt}}}$"
    return out
