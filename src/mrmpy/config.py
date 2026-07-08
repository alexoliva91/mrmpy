"""Build a complete :class:`~mrmpy.spec.FitSpec` from one YAML config file.

The YAML file is the single user-facing description of a fit: particle
pairs, levels (values *and* priors in place), the measured reaction(s),
the model grid/parametrization, the experimental data (inline or in a
CSV next to the config) and the sampler settings.  ``examples/cases/``
ships one such file per worked reaction; ``template.yaml`` there is the
commented skeleton to copy for a new one.

Schema summary (see ``examples/cases/template.yaml`` for the full
commented version), for a generic A(x,y)B transfer reaction::

    name: A(x,y)B
    pairs:
      xA: {mass1: 1.0, mass2: 12.0, z1: 1, z2: 6, radius: 4.3,
           separation_energy: 1.5}
      yB: {mass1: 4.0, mass2: 9.0, z1: 2, z2: 4, radius: 5.0}
    levels:
      - jpi: 1-
        group: g1
        energy: {value: -0.05, prior: {normal: [-0.05, 0.002]}}
        widths:
          - {pair: xA, l: 1, value: 0.40, prior: {uniform: [0.0, 1.5]}}
          - {pair: yB, l: 1, value: 0.30}
    reaction:
      entrance: xA
      exit: yB
      binding_energy: 2.225
      sigma_res: 0.020
      norm: {value: 1.0e4, prior: {normal: [1.0e4, 200.0]}}
    model:
      e_grid: [{start: -0.3, stop: 0.8, step: 1.0e-3}]
      er_bounds: [-1.0, 1.0]
      parametrization: brune
    data:
      file: data/mycase.csv       # columns E,Y,DY, relative to the YAML
    fit:
      e_plot: {start: -0.1, stop: 0.6, n: 400}

A parameter (level energy, width, reaction norm) is **sampled** iff it
declares a ``prior:``; otherwise it is held fixed at ``value``.  Priors:
``{normal: [mu, sigma]}`` or ``{uniform: [lo, hi]}``.  An optional
``scatter:`` sets that parameter's walker-ball 1-sigma.
"""

from __future__ import annotations

import os

import numpy as np
from scipy import stats

from .channels import Level, Pair, Reaction
from .model import MRMModel
from .spec import FIT_DEFAULTS, FitSpec, flat

_TOP_KEYS = {"name", "pairs", "levels", "reaction", "reactions", "model",
             "data", "fit", "normalization_anchor"}
_PAIR_KEYS = {"mass1", "mass2", "z1", "z2", "radius", "spin1", "parity1",
              "spin2", "parity2", "separation_energy", "excitation_energy",
              "closed_channel", "tex"}
_LEVEL_KEYS = {"jpi", "energy", "widths", "group", "scale", "label", "tex"}
_PARAM_KEYS = {"value", "prior", "scatter"}
_WIDTH_KEYS = {"pair", "l", "s", "value", "prior", "scatter"}
_RXN_KEYS = {"entrance", "exit", "binding_energy", "norm", "sigma_res",
             "smear_windows", "extrapolate", "label", "tex"}
_MODEL_KEYS = {"e_grid", "er_bounds", "energy_frame", "parametrization",
               "vertex_boundary", "b_step", "cache", "e_grid_decimals"}
_DATA_KEYS = {"file", "yield_scale", "E", "Y", "DY"}
# the fit: section accepts e_plot plus exactly the driver options fit.py
# understands -- derived from the shared FIT_DEFAULTS so the schema and
# the pipeline can't drift apart
_FIT_KEYS = set(FIT_DEFAULTS) | {"e_plot"}
_ANCHOR_KEYS = {"ref_levels", "window"}
_SEGMENT_KEYS = {"start", "stop", "step"}
_PRIOR_NAMES = {"normal", "uniform"}


def _check_keys(mapping, allowed, ctx):
    if not isinstance(mapping, dict):
        raise ValueError(f"{ctx}: expected a mapping, got "
                         f"{type(mapping).__name__}")
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ValueError(f"{ctx}: unknown key(s) {unknown}; "
                         f"allowed: {sorted(allowed)}")


def _require(mapping, key, ctx):
    if key not in mapping:
        raise ValueError(f"{ctx}: missing required key {key!r}")
    return mapping[key]


def _build_prior(node, ctx):
    _check_keys(node, _PRIOR_NAMES, f"{ctx}.prior")
    if len(node) != 1:
        raise ValueError(f"{ctx}.prior: exactly one of "
                         f"{sorted(_PRIOR_NAMES)} expected")
    (kind, args), = node.items()
    args = [float(a) for a in args]
    if len(args) != 2:
        raise ValueError(f"{ctx}.prior.{kind}: expected two numbers")
    if kind == "normal":
        return stats.norm(args[0], args[1])
    return flat(args[0], args[1])


def _parse_param(node, ctx):
    """A fit parameter: scalar shorthand or {value, prior?, scatter?}.

    Returns ``(value, prior_or_None, scatter_or_None)``.
    """
    if isinstance(node, (int, float)):
        return float(node), None, None
    _check_keys(node, _PARAM_KEYS, ctx)
    value = float(_require(node, "value", ctx))
    prior = (_build_prior(node["prior"], ctx) if node.get("prior") is not None
             else None)
    scatter = node.get("scatter")
    if scatter is not None and prior is None:
        raise ValueError(f"{ctx}: 'scatter' given for a fixed parameter "
                         "(no 'prior'); remove it or add a prior")
    return value, prior, None if scatter is None else float(scatter)


def _expand_grid(spec, decimals, ctx):
    """A grid declared as segment mappings and/or explicit numbers."""
    if not isinstance(spec, list) or not spec:
        raise ValueError(f"{ctx}: expected a non-empty list of "
                         "{start, stop, step} segments and/or numbers")
    parts = []
    for seg in spec:
        if isinstance(seg, dict):
            _check_keys(seg, _SEGMENT_KEYS, f"{ctx} segment")
            start, stop, step = (float(_require(seg, k, f"{ctx} segment"))
                                 for k in ("start", "stop", "step"))
            n = int(round((stop - start) / step)) + 1
            if n < 2:
                raise ValueError(f"{ctx} segment: needs at least two points")
            parts.append(start + step * np.arange(n))
        else:
            parts.append(np.atleast_1d(np.asarray(seg, dtype=float)))
    return np.unique(np.round(np.concatenate(parts), decimals))


def _load_data(node, base_dir, ctx):
    _check_keys(node, _DATA_KEYS, ctx)
    if "file" in node:
        if any(k in node for k in ("E", "Y", "DY")):
            raise ValueError(f"{ctx}: give either 'file' or inline "
                             "E/Y/DY, not both")
        path = os.path.join(base_dir, node["file"])
        if not os.path.exists(path):
            raise ValueError(f"{ctx}.file: {path} does not exist")
        try:
            arr = np.loadtxt(path, delimiter=",", ndmin=2)
        except ValueError:
            try:
                arr = np.loadtxt(path, ndmin=2)
            except ValueError as exc:
                raise ValueError(
                    f"{ctx}.file: {path}: could not parse as numeric "
                    "columns (E, Y, DY); a header line must start "
                    "with '#'") from exc
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"{ctx}.file: {path} must have exactly three "
                             "columns (E, Y, DY)")
        e, y, dy = arr[:, 0], arr[:, 1], arr[:, 2]
    else:
        try:
            e, y, dy = (np.asarray(_require(node, k, ctx), dtype=float)
                        for k in ("E", "Y", "DY"))
        except ValueError as exc:
            raise ValueError(f"{ctx}: inline E/Y/DY must be numeric lists "
                             f"({exc})") from None
        if not (e.shape == y.shape == dy.shape) or e.ndim != 1:
            raise ValueError(f"{ctx}: E, Y and DY must be 1-D lists of "
                             "equal length")
    scale = float(node.get("yield_scale", 1.0))
    return e, scale * y, scale * dy


def _parse_e_plot(node, e_data, ctx):
    if node is None:
        return np.linspace(float(np.min(e_data)), float(np.max(e_data)), 400)
    if isinstance(node, dict):
        _check_keys(node, {"start", "stop", "n"}, ctx)
        return np.linspace(float(_require(node, "start", ctx)),
                           float(_require(node, "stop", ctx)),
                           int(node.get("n", 400)))
    return np.asarray(node, dtype=float)


def _strict_loader(yaml, ctx):
    """A SafeLoader that rejects duplicate mapping keys.

    PyYAML's default silently keeps the *last* duplicate -- a copy-paste
    footgun in configs (a second ``pairs:`` entry under an already-used
    name would silently drop the first definition).
    """
    class StrictLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            seen = set()
            for key_node, _ in node.value:
                key = self.construct_object(key_node, deep=deep)
                if key in seen:
                    raise ValueError(
                        f"{ctx}: duplicate key {key!r} (line "
                        f"{key_node.start_mark.line + 1})")
                seen.add(key)
            return super().construct_mapping(node, deep)

    return StrictLoader


def load_config(path) -> FitSpec:
    """Load one YAML fit config into a ready-to-run :class:`FitSpec`.

    Building the spec constructs the :class:`MRMModel` (slow the first
    time a pair/grid combination is seen, then served from the on-disk
    Coulomb-table cache).
    """
    import yaml

    path = os.path.abspath(path)
    base_dir = os.path.dirname(path)
    ctx0 = os.path.basename(path)
    with open(path) as f:
        cfg = yaml.load(f, _strict_loader(yaml, ctx0))
    _check_keys(cfg, _TOP_KEYS, ctx0)

    name = str(_require(cfg, "name", ctx0))

    # --- pairs ----------------------------------------------------------
    pairs, pair_tex = {}, {}
    for key, node in _require(cfg, "pairs", ctx0).items():
        _check_keys(node, _PAIR_KEYS, f"pairs.{key}")
        node = dict(node)
        if "tex" in node:
            pair_tex[key] = str(node.pop("tex"))
        pairs[key] = Pair(name=key, **node)

    def _pair(key, ctx):
        if key not in pairs:
            raise ValueError(f"{ctx}: unknown pair {key!r}; declared: "
                             f"{sorted(pairs)}")
        return pairs[key]

    # --- levels (values + in-place priors) ------------------------------
    levels = []
    level_params = []   # per level: (energy prior/scatter, width list)
    level_tex_by_obj = {}   # id(level) -> tex token, resolved to (gi, li) below
    for li, node in enumerate(_require(cfg, "levels", ctx0)):
        ctx = f"levels[{li}]"
        _check_keys(node, _LEVEL_KEYS, ctx)
        e_val, e_prior, e_scat = _parse_param(
            _require(node, "energy", ctx), f"{ctx}.energy")
        widths, wmeta = {}, []
        for wi, wnode in enumerate(_require(node, "widths", ctx)):
            wctx = f"{ctx}.widths[{wi}]"
            _check_keys(wnode, _WIDTH_KEYS, wctx)
            pair = _pair(_require(wnode, "pair", wctx), wctx)
            wkey = (pair, int(_require(wnode, "l", wctx)))
            if "s" in wnode:
                wkey = wkey + (float(wnode["s"]),)
            w_val, w_prior, w_scat = _parse_param(
                {k: wnode[k] for k in ("value", "prior", "scatter")
                 if k in wnode}, wctx)
            widths[wkey] = w_val
            wmeta.append((wkey, w_prior, w_scat))
        lv = Level(str(node["jpi"]), e_val, widths,
                   group=node.get("group"),
                   scale=float(node.get("scale", 1.0)),
                   label=node.get("label"))
        levels.append(lv)
        if "tex" in node:
            level_tex_by_obj[id(lv)] = str(node["tex"])
        level_params.append(((e_prior, e_scat), wmeta))

    # --- reactions -------------------------------------------------------
    if ("reaction" in cfg) == ("reactions" in cfg):
        raise ValueError(f"{ctx0}: give exactly one of 'reaction' or "
                         "'reactions'")
    rxn_nodes = cfg["reactions"] if "reactions" in cfg else [cfg["reaction"]]
    if not rxn_nodes:
        raise ValueError(f"{ctx0}: 'reactions' must not be empty")
    reactions, norm_meta, reaction_tex = [], [], {}
    for ri, node in enumerate(rxn_nodes):
        ctx = f"reactions[{ri}]" if "reactions" in cfg else "reaction"
        _check_keys(node, _RXN_KEYS, ctx)
        if "tex" in node:
            reaction_tex[node.get("label") or f"rxn{ri}"] = str(node["tex"])
        n_val, n_prior, n_scat = _parse_param(node.get("norm", 1.0),
                                              f"{ctx}.norm")
        windows = node.get("smear_windows")
        reactions.append(Reaction(
            entrance=_pair(_require(node, "entrance", ctx), ctx),
            exit=_pair(_require(node, "exit", ctx), ctx),
            binding_energy=float(_require(node, "binding_energy", ctx)),
            norm=n_val,
            sigma_res=float(node.get("sigma_res", 0.0)),
            smear_limits=windows,
            smear_extrapolate=bool(node.get("extrapolate", False)),
            label=node.get("label")))
        norm_meta.append((n_prior, n_scat))

    # --- model -----------------------------------------------------------
    mnode = _require(cfg, "model", ctx0)
    _check_keys(mnode, _MODEL_KEYS, "model")
    decimals = int(mnode.get("e_grid_decimals", 7))
    e_grid = _expand_grid(_require(mnode, "e_grid", "model"), decimals,
                          "model.e_grid")
    mkw = {k: mnode[k] for k in ("er_bounds", "energy_frame",
                                 "parametrization", "vertex_boundary",
                                 "b_step", "cache") if k in mnode}
    if "er_bounds" in mkw:
        mkw["er_bounds"] = tuple(float(x) for x in mkw["er_bounds"])
    model = MRMModel(levels, reactions, e_grid=e_grid, **mkw)

    # --- priors / walker scatter, in declaration order --------------------
    names = model.param_names
    priors, mask_overrides = {}, {}

    def _register(idx, prior, scatter):
        if prior is not None:
            priors[names[idx]] = prior
        if scatter is not None:
            mask_overrides[names[idx]] = scatter

    for lv, ((e_prior, e_scat), wmeta) in zip(levels, level_params):
        _register(model.param_index(lv, "E"), e_prior, e_scat)
        for wkey, w_prior, w_scat in wmeta:
            _register(model.param_index(lv, wkey), w_prior, w_scat)
    for ri, (n_prior, n_scat) in enumerate(norm_meta):
        _register(model.norm_index(ri), n_prior, n_scat)
    if not priors:
        raise ValueError(f"{ctx0}: no parameter declares a 'prior:' -- "
                         "nothing to fit")

    # --- data / fit options ------------------------------------------------
    e_data, y_data, dy_data = _load_data(_require(cfg, "data", ctx0),
                                         base_dir, "data")
    fnode = cfg.get("fit") or {}
    _check_keys(fnode, _FIT_KEYS, "fit")
    e_plot = _parse_e_plot(fnode.get("e_plot"), e_data, "fit.e_plot")
    fit_options = {k: fnode[k] for k in fnode if k != "e_plot"}

    anchor = cfg.get("normalization_anchor")
    if anchor is not None:
        _check_keys(anchor, _ANCHOR_KEYS, "normalization_anchor")

    # publication-label overrides, keyed the way labels.tex_labels wants
    level_tex = {model.level_position(lv): tok
                 for lv in levels
                 if (tok := level_tex_by_obj.get(id(lv))) is not None}
    tex_overrides = {k: v for k, v in
                     (("pair", pair_tex), ("level", level_tex),
                      ("reaction", reaction_tex)) if v}

    return FitSpec(name=name, model=model,
                   data=(e_data, y_data, dy_data), priors=priors,
                   e_plot=e_plot, mask_overrides=mask_overrides,
                   config_path=path, fit_options=fit_options, anchor=anchor,
                   tex_labels=tex_overrides or None)
