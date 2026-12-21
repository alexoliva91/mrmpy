"""Build a complete :class:`~mrmpy.spec.FitSpec` from one YAML config file.

The YAML file is the single user-facing description of a fit: particle
pairs, levels (values *and* priors in place), the measured reaction(s)
(pure physics), the datasets that measure them (norm, resolution, energy
calibration, angle, data), the model grid/parametrization and the sampler
settings.  ``examples/cases/`` ships one such file per worked reaction;
``template.yaml`` there is the commented skeleton to copy for a new one.

Schema summary (see ``examples/cases/template.yaml`` for the full
commented version), for a generic A(x,y)B transfer reaction::

    name: A(x,y)B
    pairs:
      xA: {mass1: 1.0, mass2: 12.0, z1: 1, z2: 6, radius: 4.3,
           separation_energy: 1.5}
      yB: {mass1: 4.0, mass2: 9.0, z1: 2, z2: 4, radius: 5.0}
    levels:
      - jpi: 1-
        energy: {value: -0.05, prior: {normal: [-0.05, 0.002]}}
        widths:
          - {pair: xA, l: 1, value: 0.40, prior: {uniform: [0.0, 1.5]}}
          - {pair: yB, l: 1, value: 0.30}
    reactions:                    # physics only -- see below
      - label: thm
        entrance: xA
        exit: yB
        binding_energy: 2.225
    datasets:                     # experiments; several may share one reaction
      - label: thm_run1
        reaction: thm
        sigma_res: 0.020
        norm: {value: 1.0e4, prior: {normal: [1.0e4, 200.0]}}
        data:
          file: data/mycase.csv   # columns E,Y,DY, relative to the YAML
    model:
      e_grid: [{start: -0.3, stop: 0.8, step: 1.0e-3}]
      er_bounds: [-1.0, 1.0]
      parametrization: brune
    fit:
      e_plot: {start: -0.1, stop: 0.6, n: 400}

A parameter (level energy, width, dataset norm/de) is **sampled** iff it
declares a ``prior:``; otherwise it is held fixed at ``value``.  Priors:
``{normal: [mu, sigma]}`` or ``{uniform: [lo, hi]}``.  An optional
``scatter:`` sets that parameter's walker-ball 1-sigma.

Interference is automatic and derives solely from ``jpi``: all levels
sharing the same J^pi interfere through one level matrix; levels with
distinct J^pi never interfere.

``reactions:`` is a non-empty list of **pure physics** definitions
(``label``, ``entrance``, ``exit``, ``observable`` -- ``hoes``/``sigma``/
``sfactor``/``dsigma``, default ``hoes`` -- and ``binding_energy``, hoes
only); every reaction needs a unique ``label:``, referenced by the
datasets that measure it.  ``datasets:`` is a non-empty list of
**experimental records**: ``label`` (unique), ``reaction`` (the label of
a declared reaction), ``data`` (a ``{file: ...}`` CSV path relative to
this YAML, or inline ``E``/``Y``/``DY`` lists; omit entirely for a
prediction-only dataset -- still built and plotted, but contributes no
residuals, and its ``norm``/``de`` must then be fixed), ``norm`` (the
model's overall scale, default ``1.0``), ``sigma_res`` (Gaussian
resolution, MeV 1-sigma, default ``0.0`` -- either a bare number, or a
list of ``{window: [e1, e2], sigma: s}`` entries giving a piecewise-
constant per-SOURCE-window resolution that exactly partitions its
combined support, no gaps/overlaps; mutually exclusive with
an explicit ``smear_windows`` on the same dataset), ``smear_windows``
(stored as the ``DataSet.smear_limits`` field) /
``extrapolate`` (convolution window(s), scalar ``sigma_res`` only, and
whether to linearly extrapolate outside the grid), ``angle`` (c.m.
degrees, required iff its
reaction is ``observable: dsigma``, forbidden otherwise), ``de`` (a fixed
or fittable energy-calibration offset, MeV, default ``0.0``: the model is
evaluated at ``E_data + de``), ``likelihood`` (``gaussian`` default or
``poisson`` -- raw ``sqrt(N)`` counting statistics; see
:class:`~mrmpy.spec.DataSet`'s docstring for the counting-gate validation
this requires), ``e_plot`` (that dataset's own posterior-plot energy
grid) and ``tex`` (a LaTeX token for this dataset's normalization label,
``N_<tex>``).  Several datasets may reference one
reaction (e.g. two experiments of the same physical entrance -> exit
combination): its physics curve is then computed once per theta and
shared between them.

Experimental-record keys (``norm``, ``sigma_res``, smearing, ``angle``,
``data``, ``e_plot``, ``tex``) on a ``reactions:`` entry are errors: they
belong to a ``datasets:`` entry.

``predictions:`` (optional) is a list of self-contained AZURE2-style
"segments without data": ``label`` (unique across ``datasets:`` and
``predictions:``), ``entrance``/``exit``/``observable``
(``angle_integrated``/``hoes``) and ``energy: {low, high, step}`` (step 0,
or omitted, -> a single energy and REQUIRES low == high), plus
``binding_energy`` (hoes only) and optional
per-segment ``sigma_res``/``smear_windows``/``extrapolate`` effects
(default: none, the bare R-matrix curve) and ``frame`` (``cm`` default).
No ``data``/``norm``/``de``/``angle`` (predictions carry no normalization
and differential is deferred).  Parsed onto ``FitSpec.predictions``, never
``datasets:`` -- ``mrmpy fit``/``mrmpy normalize`` parse and validate this
section but never evaluate it.

``normalization_anchor`` (consumed by ``mrmpy normalize``) is a physics
choice (reference level(s) + window), not a dataset selector: by default
``mrmpy normalize``/:func:`~mrmpy.normalize.anchor_normalization` anchors
whichever single declared dataset is bound to a ``"hoes"`` reaction; if
the config declares several hoes-bound datasets, pick one explicitly with
``mrmpy normalize --dataset <label|index>`` (Python:
``anchor_normalization(..., dataset=<label or index>)``) -- it errors,
naming the candidates, if you don't.
"""

from __future__ import annotations

import functools
import math
import os

import numpy as np
import yaml
from scipy import stats

from .channels import Level, Pair, Reaction
from .model import MRMModel
from .spec import (_COUNTING_GATE_COEFF, _DEFAULT_E_GRID_DECIMALS,
                   ANC_NAMES, CENTRAL_NAMES, FIT_DEFAULTS, INIT_NAMES,
                   LABEL_NAMES, MOVE_NAMES, PLOT_FRAME_NAMES, YSCALE_NAMES,
                   DataSet, FitSpec, PredictionSpec, _positive_finite, flat,
                   sanitize_label)

_TOP_KEYS = {"name", "pairs", "levels", "reactions", "datasets",
             "predictions", "model", "fit", "normalization_anchor"}
_PAIR_KEYS = {"mass1", "mass2", "z1", "z2", "radius", "spin1", "parity1",
              "spin2", "parity2", "separation_energy", "excitation_energy",
              "closed_channel", "identical", "tex"}
_LEVEL_KEYS = {"jpi", "energy", "widths", "label", "tex", "boundary_level",
               "interference", "interference_group"}
_REMOVED_LEVEL_KEYS = {"group", "scale"}
_PARAM_KEYS = {"value", "prior", "scatter"}
_WIDTH_KEYS = {"pair", "l", "s", "value", "prior", "scatter"}
# reactions: entries are pure physics; experimental-record keys found
# here get a targeted error pointing to datasets: (_LEGACY_RXN_KEYS,
# checked before the generic "unknown key" one)
_RXN_KEYS = {"label", "entrance", "exit", "binding_energy", "observable"}
_LEGACY_RXN_KEYS = {"norm", "sigma_res", "smear_windows", "smear_limits",
                    "extrapolate", "smear_extrapolate", "angle", "data",
                    "e_plot", "tex"}
_DATASET_KEYS = {"label", "reaction", "data", "norm", "sigma_res",
                 "smear_windows", "extrapolate", "angle", "de", "e_plot",
                 "tex", "likelihood", "exit_momentum", "poisson_gate"}
_LIKELIHOOD_NAMES = {"gaussian", "poisson"}
_MODEL_KEYS = {"e_grid", "er_bounds", "energy_frame", "parametrization",
               "M_boundary", "M_penetrability", "M_coulomb", "b_step",
               "cache", "level_matrix", "interference",
               "e_grid_decimals",
               # Diagnostic only: surrogates for the THM transfer
               # amplitude M_l used to bracket a systematic; "pwia"
               # (default) is the published expression and the only one
               # valid for physics.  See MRMModel._form_factor_variant.
               "form_factor", "form_factor_e_ref"}
# model: keys with a targeted error message instead of the generic
# "unknown key" one
_REMOVED_MODEL_KEYS = {"vertex_boundary"}
_DATA_KEYS = {"file", "yield_scale", "E", "Y", "DY"}
# the fit: section accepts e_plot plus exactly the driver options fit.py
# understands -- derived from the shared FIT_DEFAULTS so the schema and
# the pipeline can't drift apart
_FIT_KEYS = set(FIT_DEFAULTS) | {"e_plot"}
_CHOICE_OPTIONS = {"moves": MOVE_NAMES, "init": INIT_NAMES,
                   "central": CENTRAL_NAMES, "labels": LABEL_NAMES,
                   "yscale": YSCALE_NAMES, "plot_frame": PLOT_FRAME_NAMES,
                   "anc": ANC_NAMES}
_BOOL_OPTIONS = ("widths", "plot_levels", "skip_trf", "M_coulomb_check")
_ANCHOR_KEYS = {"ref_levels", "window"}
_SEGMENT_KEYS = {"start", "stop", "step"}
_PRIOR_NAMES = {"normal", "uniform"}
# predictions: entries are self-contained "segments without data" (AZURE2
# "Extrapolate Without Data") --
# entrance/exit/observable/energy-range physics plus optional per-segment
# experimental effects; 'data'/'norm'/'de'/'angle' get their own targeted
# targeted error (checked before _check_keys, not the generic
# "unknown key" one), so they are deliberately NOT members of this set
_PREDICTION_KEYS = {"label", "entrance", "exit", "observable", "energy",
                    "binding_energy", "sigma_res", "smear_windows",
                    "extrapolate", "frame"}
_ENERGY_RANGE_KEYS = {"low", "high", "step"}
_PREDICTION_OBSERVABLES = {"angle_integrated", "hoes"}
_PREDICTION_DEFERRED_OBSERVABLES = {"differential", "dsigma"}
_PREDICTION_UNSUPPORTED_OBSERVABLES = {"phase_shift", "angular_coefficient",
                                       "total_capture"}

def _migrate_hint():
    """Conversion hint, only where the conversion tool is installed
    (imported on the error path, after this module has loaded)."""
    try:
        from .migrate import CONFIG_HINT
    except ImportError:
        return ""
    return CONFIG_HINT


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
    if not isinstance(args, (list, tuple)) or len(args) != 2:
        raise ValueError(f"{ctx}.prior.{kind}: expected two numbers "
                         f"[a, b], got {args!r}")
    args = [float(a) for a in args]
    if kind == "normal":
        if not math.isfinite(args[0]):
            raise ValueError(f"{ctx}.prior.normal mu must be finite "
                             f"(got {args[0]!r})")
        return stats.norm(args[0], _positive_finite(
            args[1], f"{ctx}.prior.normal sigma"))
    if math.isnan(args[0]) or math.isnan(args[1]):
        raise ValueError(f"{ctx}.prior.uniform bounds must not be NaN "
                         f"(got {args!r})")
    return flat(args[0], args[1])


_SIGMA_RES_WINDOW_KEYS = {"window", "sigma"}


def _parse_bool(node, key, default, ctx, *, legacy_numeric=False):
    """``node[key]`` as a strict YAML boolean (``default`` if absent).
    ``legacy_numeric=True`` additionally accepts ``null`` (-> ``default``)
    and the numbers 0 and 1."""
    value = node.get(key, default)
    if isinstance(value, bool):
        return value
    if legacy_numeric:
        if value is None:
            return default
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
    raise ValueError(f"{ctx}.{key}: must be true or false (got {value!r})")


def _parse_windows(raw, ctx):
    """A ``smear_windows`` value: ``None``, one ``[lo, hi]`` pair or a list
    of such pairs of finite numbers -> ``None`` or a list of ``(lo, hi)``
    tuples (an empty list means the whole grid, as before)."""
    if raw is None:
        return None

    def is_num(x):
        return (isinstance(x, (int, float)) and not isinstance(x, bool)
                and math.isfinite(x))

    bad = ValueError(f"{ctx}: expected a [lo, hi] window or a list of "
                     f"[lo, hi] windows of finite numbers (got {raw!r})")
    if not isinstance(raw, list):
        raise bad
    pairs = [raw] if len(raw) == 2 and all(is_num(x) for x in raw) else raw
    if not all(isinstance(w, (list, tuple)) and len(w) == 2
               and all(is_num(x) for x in w) for w in pairs):
        raise bad
    return [tuple(w) for w in pairs]


def _parse_sigma_res(raw, ctx):
    """A dataset/prediction ``sigma_res:`` value: a bare number (scalar,
    unchanged) or a list of ``{window: [e1, e2], sigma: s}`` piecewise
    entries -- a per-SOURCE-window resolution, exact for
    piecewise-constant sigma(E').
    Only the YAML *shape* is checked here (a schema error, refused like
    any other malformed key); the numeric partition validation (windows
    must exactly cover their combined support, no gaps/overlaps) happens
    once in :class:`~mrmpy.spec.DataSet`/:class:`~mrmpy.spec.
    PredictionSpec`'s own ``__post_init__`` -- the single source of
    truth shared by every entry point, not just this YAML one.
    """
    if isinstance(raw, list):
        parsed = []
        for i, item in enumerate(raw):
            _check_keys(item, _SIGMA_RES_WINDOW_KEYS, f"{ctx}[{i}]")
            w = _require(item, "window", f"{ctx}[{i}]")
            if not isinstance(w, (list, tuple)) or len(w) != 2:
                raise ValueError(
                    f"{ctx}[{i}].window: expected a two-element "
                    f"[lo, hi], got {w!r}")
            s = _require(item, "sigma", f"{ctx}[{i}]")
            parsed.append({"window": (float(w[0]), float(w[1])),
                           "sigma": float(s)})
        return parsed
    return float(raw)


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
            if not step > 0:
                raise ValueError(
                    f"{ctx} segment: step must be > 0; got step={step!r}")
            n = int(round((stop - start) / step)) + 1
            if n < 2:
                raise ValueError(f"{ctx} segment: needs at least two points")
            parts.append(start + step * np.arange(n))
        else:
            parts.append(np.atleast_1d(np.asarray(seg, dtype=float)))
    return np.unique(np.round(np.concatenate(parts), decimals))


def _expand_energy_range(node, decimals, ctx):
    """A prediction segment's ``energy: {low, high, step}`` -> ``(e_grid,
    step)``, entrance c.m. energy (AZURE2 low/high/step wording).  ``step:
    0`` (the default when omitted) means a single energy and REQUIRES
    ``low == high`` -- AZURE2's low==high single-energy convention, but
    enforced rather than silently accepted: a ``step: 0``/omitted segment
    with ``low != high`` is a schema error (it would otherwise silently
    discard ``high``)."""
    _check_keys(node, _ENERGY_RANGE_KEYS, ctx)
    low = float(_require(node, "low", ctx))
    high = float(_require(node, "high", ctx))
    step = float(node.get("step", 0.0))
    if step < 0:
        raise ValueError(f"{ctx}: 'step' must be >= 0")
    if low > high:
        raise ValueError(f"{ctx}: 'low' must be <= 'high'")
    if step == 0.0:
        if low != high:
            raise ValueError(
                f"{ctx}: 'step: 0' (or omitted) means a single energy and "
                "requires low == high; give a nonzero 'step' for a range")
        return np.array([round(low, decimals)]), step
    n = int(round((high - low) / step)) + 1
    if n < 2 and high > low:   # low == high with a step is a single energy
        raise ValueError(f"{ctx}: step {step!r} is too large for "
                         f"[{low!r}, {high!r}] -- the range would collapse "
                         "to one point and drop 'high'")
    return np.round(low + step * np.arange(n), decimals), step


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

    # DY is the likelihood's denominator (log_prob sums
    # ((Y-m)/DY)**2) -- DY<=0 makes log_prob -inf for every theta, and a
    # non-finite E/Y/DY or a non-monotonic E silently corrupts residuals/
    # smearing with no error of its own.  Check both the 'file' and
    # inline branches.
    for nm, arr in (("E", e), ("Y", y), ("DY", dy)):
        if not np.all(np.isfinite(arr)):
            bad = int(np.argmax(~np.isfinite(arr)))
            raise ValueError(
                f"{ctx}: column {nm} contains a non-finite value "
                f"({arr[bad]!r} at index {bad})")
    if np.any(dy <= 0):
        bad = int(np.argmax(dy <= 0))
        raise ValueError(
            f"{ctx}: DY must be strictly positive (1-sigma errors are "
            f"the likelihood's denominator); got DY={dy[bad]!r} at "
            f"E={e[bad]!r} (index {bad})")
    if np.any(np.diff(e) < 0):
        bad = int(np.argmax(np.diff(e) < 0)) + 1
        raise ValueError(
            f"{ctx}: E column must be non-decreasing; E[{bad - 1}]="
            f"{e[bad - 1]!r} > E[{bad}]={e[bad]!r}")

    scale = float(node.get("yield_scale", 1.0))
    return e, scale * y, scale * dy


#: default number of plot points of a dataset's ``e_plot`` (also the
#: documented default of its ``n:`` key).
_E_PLOT_POINTS = 400


def _parse_e_plot(node, e_data, ctx):
    if node is None:
        e_plot = np.linspace(float(np.min(e_data)), float(np.max(e_data)),
                             _E_PLOT_POINTS)
    elif isinstance(node, dict):
        _check_keys(node, {"start", "stop", "n"}, ctx)
        n = int(node.get("n", _E_PLOT_POINTS))
        if n < 2:
            raise ValueError(f"{ctx}: n must be >= 2; got n={n!r}")
        e_plot = np.linspace(float(_require(node, "start", ctx)),
                             float(_require(node, "stop", ctx)), n)
    else:
        e_plot = np.asarray(node, dtype=float)
    # fit._stage3's data-selection mask (ds.E >= e_plot[0] & <=
    # e_plot[-1]) and its x-axis plotting both assume e_plot is ascending
    # -- true for np.linspace with start < stop, NOT enforced for an
    # explicit list (or a start > stop typo); check once here, at parse
    # time, rather than let it silently mis-plot/mis-select later.
    if np.any(np.diff(e_plot) < 0):
        bad = int(np.argmax(np.diff(e_plot) < 0)) + 1
        raise ValueError(
            f"{ctx}: e_plot must be non-decreasing; e_plot[{bad - 1}]="
            f"{e_plot[bad - 1]!r} > e_plot[{bad}]={e_plot[bad]!r}")
    return e_plot


def _dataset_e_plot(node, e_data, top_e_plot_node, e_grid, ctx):
    """A dataset's posterior-plot energy grid: its own ``e_plot:`` if
    given, else the top-level ``fit.e_plot:``, else (falling back to
    :func:`_parse_e_plot`'s own default) the data's own range -- or, for
    a prediction-only dataset with no data of its own, the full model
    ``e_grid`` range."""
    fallback = e_data if e_data is not None else e_grid
    if "e_plot" in node:
        return _parse_e_plot(node["e_plot"], fallback, ctx)
    if top_e_plot_node is not None:
        return _parse_e_plot(top_e_plot_node, fallback, ctx)
    return _parse_e_plot(None, fallback, ctx)


class _StrictLoader(yaml.SafeLoader):
    """A SafeLoader that rejects duplicate mapping keys.

    PyYAML's default silently keeps the *last* duplicate -- a copy-paste
    footgun in configs (a second ``pairs:`` entry under an already-used
    name would silently drop the first definition).
    """

    def __init__(self, stream, ctx=""):
        super().__init__(stream)
        self._ctx = ctx

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise ValueError(
                    f"{self._ctx}: duplicate key {key!r} (line "
                    f"{key_node.start_mark.line + 1})")
            seen.add(key)
        return super().construct_mapping(node, deep)


def _strict_loader(ctx):
    return functools.partial(_StrictLoader, ctx=ctx)


def _coerce_int(value, name, *, min_value=None, allow_none=False):
    """Coerce a ``fit:`` numeric option to ``int``, raising a ``ValueError``
    naming the option and the offending value rather than letting a bad
    YAML entry (``walkers: 3.5``, ``max_steps: "many"``) surface as an
    opaque error deep inside emcee."""
    if allow_none and value is None:
        return None
    try:
        as_int = int(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be an integer; got {value!r}") from None
    # int("200") == 200 already rejects a non-numeric string above; the
    # fractional-part check only makes sense for a float (or float-like)
    # input, since comparing an int against the original str would always
    # be unequal even for a perfectly valid "200".
    if isinstance(value, float) and as_int != value:
        raise ValueError(
            f"{name} must be an integer (no fractional part); got {value!r}")
    if min_value is not None and as_int < min_value:
        raise ValueError(f"{name} must be >= {min_value}; got {value!r}")
    return as_int


def resolve_fit_options(fit_options, overrides=None, ndim=None) -> dict:
    """The validated fit-driver options: :data:`FIT_DEFAULTS`, overridden
    by ``fit_options`` (a config's ``fit:`` section), overridden by the
    non-``None`` entries of ``overrides`` (run_fit()/CLI arguments).
    Raises ``ValueError`` naming the offending option.  The
    ``walkers >= 2 * ndim`` check runs only when ``ndim`` is given."""
    opts = {**FIT_DEFAULTS, **fit_options}
    for k, v in (overrides or {}).items():
        if v is not None:
            opts[k] = v
    for k, names in _CHOICE_OPTIONS.items():
        if opts[k] not in names:
            raise ValueError(f"{k} must be one of {names}")
    for k in _BOOL_OPTIONS:
        if not isinstance(opts[k], bool):
            raise ValueError(f"{k} must be true or false")
    if opts["skip_trf"] and opts["init"] == "trf":
        raise ValueError(
            "skip_trf=true is incompatible with init='trf': there is no "
            "TRF minimum to centre the walker ball on -- use init='initial' "
            "or init='de' instead")

    # numeric options: coerce to int and range-check.  `walkers=0` is
    # the "auto" sentinel (run_fit uses 4 * ndim), so it is exempt from
    # the explicit-count check below.  An odd walker count is fine for
    # emcee; the only requirement is walkers >= 2 * ndim.
    opts["walkers"] = _coerce_int(opts["walkers"], "walkers", min_value=0)
    if ndim is not None and 0 < opts["walkers"] < 2 * ndim:
        raise ValueError(
            "walkers must be >= 2 * ndim (emcee's StretchMove "
            f"requires it); this case has ndim={ndim} free parameters "
            f"(so walkers >= {2 * ndim}), got walkers={opts['walkers']}")
    opts["max_steps"] = _coerce_int(opts["max_steps"], "max_steps",
                                    min_value=1)
    opts["thin_by"] = _coerce_int(opts["thin_by"], "thin_by", min_value=1)
    opts["tau_factor"] = _coerce_int(opts["tau_factor"], "tau_factor",
                                     min_value=1)
    for k in ("burn_tau", "thin_tau", "M_coulomb_warn"):
        opts[k] = _positive_finite(opts[k], k)
    opts["seed"] = _coerce_int(opts["seed"], "seed", allow_none=True)
    return opts


def load_config(path) -> FitSpec:
    """Load one YAML fit config into a ready-to-run :class:`FitSpec`.

    Building the spec constructs the :class:`MRMModel` (slow the first
    time a pair/grid combination is seen, then served from the on-disk
    Coulomb-table cache).
    """
    path = os.path.abspath(path)
    base_dir = os.path.dirname(path)
    ctx0 = os.path.basename(path)
    with open(path) as f:
        cfg = yaml.load(f, _strict_loader(ctx0))
    if "reaction" in cfg:
        raise ValueError(
            f"{ctx0}: top-level 'reaction:' is not a key -- give a "
            "'reactions:' list (each entry physics-only: label, "
            f"entrance, exit, observable, binding_energy){_migrate_hint()}")
    if "data" in cfg:
        raise ValueError(
            f"{ctx0}: top-level 'data:' is not a key -- give each "
            "experiment its own 'data:' block inside a 'datasets:' "
            f"list entry{_migrate_hint()}")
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
        removed = sorted(set(node) & _REMOVED_LEVEL_KEYS)
        if removed:
            raise ValueError(
                f"{ctx}: level key(s) {removed} are not accepted: "
                "interference is automatic (all levels with the same J^pi "
                "interfere; use interference/interference_group to "
                f"change it){_migrate_hint()}")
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
                   label=node.get("label"),
                   boundary_level=_parse_bool(node, "boundary_level", False,
                                              ctx),
                   interference=(None if node.get("interference") is None
                                 else _parse_bool(node, "interference",
                                                  None, ctx)),
                   interference_group=(
                       None if node.get("interference_group") is None
                       else str(node["interference_group"])))
        levels.append(lv)
        if "tex" in node:
            level_tex_by_obj[id(lv)] = str(node["tex"])
        level_params.append(((e_prior, e_scat), wmeta))

    # --- reactions (pure physics) -----------------------------------------
    rxn_nodes = _require(cfg, "reactions", ctx0)
    if not isinstance(rxn_nodes, list) or not rxn_nodes:
        raise ValueError(f"{ctx0}: 'reactions:' must be a non-empty list")

    reactions, reaction_labels = [], []
    for ri, node in enumerate(rxn_nodes):
        ctx = f"reactions[{ri}]"
        legacy = sorted(set(node) & _LEGACY_RXN_KEYS)
        if legacy:
            raise ValueError(
                f"{ctx}: {legacy} belong to a 'datasets:' entry (norm, "
                "resolution, smearing, angle, data and e_plot are "
                "experimental-record fields, not physics)"
                f"{_migrate_hint()}")
        _check_keys(node, _RXN_KEYS, ctx)
        label = str(_require(node, "label", ctx))
        if label in reaction_labels:
            raise ValueError(f"{ctx}: duplicate reaction label {label!r}")
        binding_energy = (float(node["binding_energy"])
                          if "binding_energy" in node else None)
        reactions.append(Reaction(
            entrance=_pair(_require(node, "entrance", ctx), ctx),
            exit=_pair(_require(node, "exit", ctx), ctx),
            binding_energy=binding_energy,
            label=label,
            observable=node.get("observable", "hoes")))
        reaction_labels.append(label)
    # sanitized reactions: label -> original label, so a predictions:
    # segment's label (which builds its own standalone Reaction, later
    # appended to the same model.reactions list) can be checked for a
    # collision with a top-level reaction label -- Reaction.label must be
    # unique across the whole list (model._resolve_reaction relies on it),
    # not just within datasets:/predictions:' own namespace
    reaction_label_keys = {sanitize_label(l): l for l in reaction_labels}

    def _reaction_index(label, ctx):
        try:
            return reaction_labels.index(label)
        except ValueError:
            raise ValueError(
                f"{ctx}: unknown reaction {label!r}; declared: "
                f"{reaction_labels}") from None

    # --- fit options (validated before the slow model build) ---------------
    fnode = cfg.get("fit") or {}
    _check_keys(fnode, _FIT_KEYS, "fit")
    fit_options = {k: fnode[k] for k in fnode if k != "e_plot"}
    resolve_fit_options(fit_options)
    top_e_plot_node = fnode.get("e_plot")

    # --- model -----------------------------------------------------------
    mnode = _require(cfg, "model", ctx0)
    if isinstance(mnode, dict) and set(mnode) & _REMOVED_MODEL_KEYS:
        raise ValueError(
            "model: unknown key 'vertex_boundary'; the boundary value "
            "of the THM transfer amplitude is set with 'M_boundary'"
            f"{_migrate_hint()}")
    _check_keys(mnode, _MODEL_KEYS, "model")
    decimals = int(mnode.get("e_grid_decimals", _DEFAULT_E_GRID_DECIMALS))
    e_grid = _expand_grid(_require(mnode, "e_grid", "model"), decimals,
                          "model.e_grid")
    mkw = {k: mnode[k] for k in ("er_bounds", "energy_frame",
                                 "parametrization", "M_boundary",
                                 "M_penetrability", "M_coulomb",
                                 "b_step", "cache", "form_factor",
                                 "form_factor_e_ref", "level_matrix",
                                 "interference") if k in mnode}
    if "interference" in mkw:
        mkw["interference"] = _parse_bool(mkw, "interference", True,
                                          "model")
    if "er_bounds" in mkw:
        mkw["er_bounds"] = tuple(float(x) for x in mkw["er_bounds"])
    # the exact MRMModel construction kwargs EXCEPT e_grid, stashed on the
    # spec so a later engine (mrmpy calculate) can rebuild the model on a
    # different (covering/extrapolated) grid with identical physics.
    # 'e_grid_decimals' also rides along on model_build (so
    # FitSpec.e_grid_decimals/calculate.py's covering-grid rebuild see the
    # case's real rounding precision, not the fallback constant) even
    # though it is NOT a MRMModel constructor kwarg -- every place that
    # splats model_build into MRMModel(...) must exclude it explicitly.
    model_build = dict(levels=levels, reactions=reactions,
                       e_grid_decimals=decimals, **mkw)
    model = MRMModel(e_grid=e_grid,
                     **{k: v for k, v in model_build.items()
                        if k != "e_grid_decimals"})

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

    # --- datasets (experimental record) ------------------------------------
    ds_nodes = _require(cfg, "datasets", ctx0)
    if not isinstance(ds_nodes, list) or not ds_nodes:
        raise ValueError(f"{ctx0}: 'datasets:' must be a non-empty list")

    datasets, dataset_tex = [], {}
    seen_labels = {}
    for di, node in enumerate(ds_nodes):
        ctx = f"datasets[{di}]"
        _check_keys(node, _DATASET_KEYS, ctx)
        label = str(_require(node, "label", ctx))
        # dataset labels end up in output filenames (fit.py's per-dataset
        # quantiles/figure suffixes): two datasets resolving to the same
        # sanitized label would silently clobber each other's files, so
        # reject that here, checked post-sanitization (the same
        # alnum-else-underscore rule fit.py applies) so e.g. "a b" and
        # "a/b" are also caught as a collision
        key = sanitize_label(label)
        if key in seen_labels:
            raise ValueError(
                f"{ctx0}: datasets {seen_labels[key]!r} and {label!r} "
                f"resolve to the same dataset label {key!r} once "
                "sanitized for output filenames -- give them distinct "
                "'label:'s")
        seen_labels[key] = label

        ri = _reaction_index(str(_require(node, "reaction", ctx)),
                             f"{ctx}.reaction")
        if "tex" in node:
            dataset_tex[label] = str(node["tex"])

        n_val, n_prior, n_scat = _parse_param(node.get("norm", 1.0),
                                              f"{ctx}.norm")
        de_val, de_prior, de_scat = _parse_param(node.get("de", 0.0),
                                                 f"{ctx}.de")
        windows = _parse_windows(node.get("smear_windows"),
                                 f"{ctx}.smear_windows")
        angle = float(node["angle"]) if "angle" in node else None
        likelihood = str(node.get("likelihood", "gaussian"))
        if likelihood not in _LIKELIHOOD_NAMES:
            raise ValueError(f"{ctx}.likelihood: must be one of "
                             f"{sorted(_LIKELIHOOD_NAMES)} (got "
                             f"{likelihood!r})")

        poisson_gate = node.get("poisson_gate", _COUNTING_GATE_COEFF)
        poisson_gate = _positive_finite(poisson_gate, f"{ctx}.poisson_gate")

        exit_momentum = _parse_bool(node, "exit_momentum", False, ctx)

        has_data = "data" in node
        if not has_data:
            if n_prior is not None or de_prior is not None:
                raise ValueError(
                    f"{ctx}: prediction-only dataset (no 'data:') must "
                    "not declare a norm/de 'prior:' -- both must be "
                    "fixed (give a plain value, or {value: ...} with no "
                    "prior)")
            e, y, dy, data_file = None, None, None, None
            e_plot_i = _dataset_e_plot(node, None, top_e_plot_node,
                                       model.e_grid, f"{ctx}.e_plot")
        else:
            e, y, dy = _load_data(node["data"], base_dir, f"{ctx}.data")
            data_file = node["data"].get("file")
            e_plot_i = _dataset_e_plot(node, e, top_e_plot_node,
                                       model.e_grid, f"{ctx}.e_plot")

        datasets.append(DataSet(
            reaction=ri, E=e, Y=y, DY=dy, e_plot=e_plot_i, label=label,
            norm=n_val,
            sigma_res=_parse_sigma_res(node.get("sigma_res", 0.0),
                                       f"{ctx}.sigma_res"),
            smear_limits=windows,
            smear_extrapolate=_parse_bool(node, "extrapolate", False, ctx,
                                          legacy_numeric=True),
            angle=angle, de=de_val, likelihood=likelihood,
            poisson_gate=poisson_gate, exit_momentum=exit_momentum,
            data_file=data_file))

        norm_name, de_name = f"{label}.norm", f"{label}.de"
        if n_prior is not None:
            priors[norm_name] = n_prior
        if n_scat is not None:
            mask_overrides[norm_name] = n_scat
        if de_prior is not None:
            priors[de_name] = de_prior
        if de_scat is not None:
            mask_overrides[de_name] = de_scat

    # --- predictions (segments without data, optional) --------------------
    pred_nodes = cfg.get("predictions", [])
    if not isinstance(pred_nodes, list):
        raise ValueError(f"{ctx0}: 'predictions:' must be a list")

    predictions = []
    for pi, node in enumerate(pred_nodes):
        ctx = f"predictions[{pi}]"
        if not isinstance(node, dict):
            raise ValueError(f"{ctx}: expected a mapping, got "
                             f"{type(node).__name__}")

        # keys that belong elsewhere or aren't supported yet -- each gets
        # its own targeted message, checked before the generic _check_keys
        if "data" in node:
            raise ValueError(
                f"{ctx}: 'data:' belongs in 'datasets:' -- predictions "
                "are without-data segments; give this segment as a "
                "'datasets:' entry instead")
        bad_norm = sorted(set(node) & {"norm", "de"})
        if bad_norm:
            raise ValueError(
                f"{ctx}: {bad_norm} not accepted -- predictions take no "
                "normalization; needs data (give this segment as a "
                "'datasets:' entry instead)")
        if "angle" in node:
            raise ValueError(
                f"{ctx}: 'angle' not accepted -- differential is deferred "
                "in 'predictions:' (dsigma physics stays in 'datasets:' "
                "for now)")
        if "reaction" in node:
            raise ValueError(
                f"{ctx}: the 'reaction:' shorthand is not yet supported "
                "in 'predictions:' -- give 'entrance'/'exit'/'observable' "
                "explicitly")

        label = str(_require(node, "label", ctx))
        # same sanitized-label collision rule as datasets: (labels end up
        # in output/HDF5 path components) -- 'datasets:' and
        # 'predictions:' share one label namespace, so reuse seen_labels
        key = sanitize_label(label)
        if key in seen_labels:
            raise ValueError(
                f"{ctx0}: {seen_labels[key]!r} and {label!r} resolve to "
                f"the same label {key!r} once sanitized for output "
                "filenames -- 'datasets:' and 'predictions:' share one "
                "label namespace; give them distinct 'label:'s")
        if key in reaction_label_keys:
            raise ValueError(
                f"{ctx0}: reaction {reaction_label_keys[key]!r} and "
                f"prediction {label!r} resolve to the same label {key!r} "
                "once sanitized -- a prediction segment's standalone "
                "Reaction is appended to the same model.reactions list as "
                "top-level reactions: and every Reaction.label must be "
                "unique; give this segment a distinct 'label:'")
        seen_labels[key] = label

        observable = str(_require(node, "observable", f"{ctx}.observable"))
        if observable in _PREDICTION_DEFERRED_OBSERVABLES:
            raise ValueError(
                f"{ctx}.observable: differential is deferred in "
                "'predictions:' (dsigma physics stays in 'datasets:' "
                "for now)")
        if observable in _PREDICTION_UNSUPPORTED_OBSERVABLES:
            raise ValueError(
                f"{ctx}.observable: {observable!r} is out of scope "
                "(not supported)")
        if observable not in _PREDICTION_OBSERVABLES:
            raise ValueError(
                f"{ctx}.observable: must be one of "
                f"{sorted(_PREDICTION_OBSERVABLES)} (got {observable!r})")

        _check_keys(node, _PREDICTION_KEYS, ctx)

        ent = _pair(str(_require(node, "entrance", ctx)), f"{ctx}.entrance")
        ex = _pair(str(_require(node, "exit", ctx)), f"{ctx}.exit")
        binding_energy = (float(node["binding_energy"])
                          if "binding_energy" in node else None)
        # observable rules (hoes needs binding_energy; angle_integrated
        # needs entrance != exit and entrance-pair spins) are enforced by
        # Reaction.__post_init__ itself -- reused verbatim, not duplicated.
        # angle_integrated is built as plain 'sigma' internally (the
        # physics MRMModel actually computes -- see PredictionSpec's
        # docstring), so Reaction's ValueErrors would otherwise leak that
        # internal name to a user who wrote 'angle_integrated'; rewrite it
        # back before re-raising (hoes messages are untouched).
        try:
            rxn = Reaction(
                entrance=ent, exit=ex, binding_energy=binding_energy,
                label=label,
                observable="hoes" if observable == "hoes" else "sigma")
        except ValueError as exc:
            if observable == "hoes":
                raise
            raise ValueError(str(exc).replace(
                "observable='sigma'", f"observable={observable!r}")) from None

        frame = node.get("frame", "cm")
        if frame not in ("cm", "excitation"):
            raise ValueError(f"{ctx}.frame: must be 'cm' or 'excitation' "
                             f"(got {frame!r})")
        e_grid_raw, step = _expand_energy_range(
            _require(node, "energy", ctx), decimals, f"{ctx}.energy")
        # excitation -> entrance c.m., mirroring how the rest of config.py
        # (levels/er_bounds) treats energy_frame: the model (already built
        # above) is the single source of truth for that shift
        e_cm = (e_grid_raw - model.excitation_shift if frame == "excitation"
                else e_grid_raw)

        predictions.append(PredictionSpec(
            label=label, reaction=rxn, observable=observable,
            e_cm=e_cm, step=step,
            sigma_res=_parse_sigma_res(node.get("sigma_res", 0.0),
                                       f"{ctx}.sigma_res"),
            smear_limits=_parse_windows(node.get("smear_windows"),
                                        f"{ctx}.smear_windows"),
            smear_extrapolate=_parse_bool(node, "extrapolate", False, ctx,
                                          legacy_numeric=True)))

    if not priors:
        raise ValueError(f"{ctx0}: no parameter declares a 'prior:' -- "
                         "nothing to fit")

    anchor = cfg.get("normalization_anchor")
    if anchor is not None:
        _check_keys(anchor, _ANCHOR_KEYS, "normalization_anchor")

    # publication-label overrides, keyed the way labels.tex_labels wants
    level_tex = {model.level_position(lv): tok
                 for lv in levels
                 if (tok := level_tex_by_obj.get(id(lv))) is not None}
    # the "dataset" dict key below is FitSpec.tex_label_maps'/
    # labels.tex_labels' own contract (spec.py reads o.get("dataset")) --
    # it carries dataset-label->tex
    tex_overrides = {k: v for k, v in
                     (("pair", pair_tex), ("level", level_tex),
                      ("dataset", dataset_tex)) if v}

    return FitSpec(name=name, model=model, priors=priors,
                   datasets=datasets, mask_overrides=mask_overrides,
                   config_path=path, fit_options=fit_options, anchor=anchor,
                   tex_labels=tex_overrides or None,
                   predictions=predictions, model_build=model_build)
