"""The fit specification: model + data + priors, ready for a sampler.

A :class:`FitSpec` bundles everything one reaction fit needs -- the built
:class:`~mrmpy.model.MRMModel`, the experimental data, the priors on the
free parameters, and the derived plumbing (``FREE``/``LO``/``HI``/
``INITIAL``/``MASK``, the log-prior and the log-probability) that the fit
driver (:mod:`mrmpy.fit`) and emcee consume.  It is usually built from a
YAML config by :func:`mrmpy.config.load_config`, but can be assembled
directly from Python for non-standard cases.
"""

from __future__ import annotations

import math
import os
import warnings
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from scipy.special import gammaln

from .channels import Reaction
from .smear import (smear_apply, smear_gaussian, smear_geometry,
                    smear_sfactor_log)

#: default ``|C_l / M_l|`` warning threshold for
#: :func:`mrmpy.normalize.coulomb_term_check` and ``fit: M_coulomb_warn``.
_COULOMB_CHECK_WARN = 0.30

#: fit-driver option names/defaults -- the single source of truth for the
#: YAML ``fit:`` schema and its one validator
#: (:func:`mrmpy.config.resolve_fit_options`) and the CLI flag choices
#: (cli.py); defined here, not in config.py, because config.py imports
#: this module and ``mrmpy.spec.FIT_DEFAULTS`` must stay importable
FIT_DEFAULTS = dict(walkers=0, max_steps=5000, thin_by=10, tau_factor=10,
                    moves="stretch", init="initial", seed=42,
                    central="median", widths=False, labels="plain",
                    yscale="linear", plot_frame="cm", plot_levels=False,
                    skip_trf=False, anc="tilde",
                    burn_tau=3.0, thin_tau=0.5,
                    M_coulomb_check=True, M_coulomb_warn=_COULOMB_CHECK_WARN)
MOVE_NAMES = ("stretch", "de", "mix")
INIT_NAMES = ("initial", "trf", "de")
CENTRAL_NAMES = ("median", "mode")
LABEL_NAMES = ("plain", "tex")
YSCALE_NAMES = ("linear", "log")
PLOT_FRAME_NAMES = ("cm", "excitation")
ANC_NAMES = ("tilde", "plain")


def flat(lo, hi):
    """Uniform prior on ``(lo, hi)``."""
    if hi <= lo:
        raise ValueError(f"flat(lo={lo}, hi={hi}): require lo < hi")
    return stats.uniform(lo, hi - lo)


def _norm_loc_scale(p):
    """``(loc, scale)`` of a frozen ``scipy.stats.norm(...)``, or ``None``
    if they can't be extracted cleanly -- ``loc``/``scale`` may arrive as
    positional ``.args`` or keyword ``.kwds`` depending on how the caller
    constructed it (``config.py`` uses positional; a hand-built ``FitSpec``
    might use either)."""
    args, kwds = p.args, p.kwds
    if len(args) >= 2:
        loc, scale = args[0], args[1]
    elif len(args) == 1:
        loc, scale = args[0], kwds.get("scale")
    else:
        loc, scale = kwds.get("loc"), kwds.get("scale")
    if loc is None or scale is None:
        return None
    return float(loc), float(scale)


def sanitize_label(s: str) -> str:
    """Filesystem/filename-safe token: every non-alphanumeric character
    (including path separators) becomes ``_``.  Used for the auto-derived
    ``tag`` (from ``name``) and for dataset labels that end up in output
    filenames, so arbitrary user text can't clobber files or escape the
    output directory."""
    return "".join(c if c.isalnum() else "_" for c in s)


def energy_name(model, level) -> str:
    """Name of ``level``'s resonance-energy parameter."""
    return model.param_names[model.param_index(level, "E")]


def width_name(model, level, pair) -> str:
    """Name of ``level``'s reduced-width parameter in ``pair``'s channel.

    Assumes the level couples to ``pair`` through exactly one ``(pair,
    l[, s])`` width key.
    """
    key = next(k for k in level.widths if k[0] is pair)
    return model.param_names[model.param_index(level, key)]


#: default of the per-dataset ``poisson_gate`` option: the relative
#: coefficient of the ``likelihood="poisson"`` counting gate
#: (``|(Y/DY)^2 - N| <= poisson_gate * max(N, 1)``, checked in
#: DataSet.__post_init__).  0.03 is required to accept a real published
#: THM counting dataset (the largest relative deviation
#: |(Y/DY)^2 - N|/N there is ~0.0285, at a small-N point; a tighter
#: coefficient would reject points of real data).  The
#: trade-off: 0.03 is toothless
#: past N ~ 17 (any real ratio's deviation from its nearest integer is
#: <= 0.5, so 0.03*N >= 0.5 at N ~ 16.7 -- the gate can no longer reject
#: anything there), so a separate check warns (never blocks) at that
#: point; Poisson and Gaussian agree closely at large N anyway.
_COUNTING_GATE_COEFF = 0.03


def _positive_finite(value, name):
    """``value`` as a float; ValueError naming ``name`` unless it is a
    number (not a bool), finite and > 0."""
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not value > 0):
        raise ValueError(f"{name} must be a finite number > 0 "
                         f"(got {value!r})")
    return float(value)


#: absolute tolerance (MeV) for two smearing-window edges to count as the
#: same energy (piecewise ``sigma_res`` partition check, and a window edge
#: sitting on the ``e_grid`` edge in the coverage diagnostic).
_WINDOW_ATOL = 1e-9
#: default tail probability clipped from an unbounded prior by
#: :func:`_support` (quantiles ``q`` and ``1 - q``).
_SUPPORT_TAIL = 1e-9
#: default walker-ball 1-sigma scatter: for energy (``.E``) parameters and
#: for every other parameter (MeV and the parameter's own units).
_SCATTER_ENERGY = 0.001
_SCATTER_OTHER = 0.01
#: floor on the curve magnitude in the coverage check's relative threshold,
#: so an identically-zero curve gives a zero (not NaN) threshold.
_MAG_FLOOR = 1e-300


def _parse_piecewise_sigma_res(sigma_res, ctx):
    """Normalize a ``sigma_res`` field's piecewise-window form -- a
    list of ``{"window": (lo, hi), "sigma": s}`` entries, each a
    per-SOURCE-window
    resolution: ``Y(E) = sum_k int_{I_k} N(E-E'; s_k) sigma(E') dE'`` --
    into a ``lo``-sorted list of ``(lo, hi, sigma)`` triples that exactly
    PARTITIONS its combined support (no gaps, no overlaps, checked to
    ``1e-9`` MeV absolute).  Returns ``None`` unchanged for the ordinary
    scalar ``sigma_res`` (a single ``float``).

    This is config-shape validation (malformed windows are a schema
    error, not a physics-domain warning), so it REFUSES rather than
    warns: an ``s_k <= 0`` window, a gap, or an overlap all raise
    ``ValueError`` here, at construction -- consistent with every other
    "malformed window" check in this module (:meth:`DataSet.__post_init__`
    already does the same for ``limits: (lo, hi): require lo < hi`` in
    :func:`mrmpy.smear.smear_gaussian`)."""
    if np.isscalar(sigma_res):
        return None
    entries = list(sigma_res)
    if not entries:
        raise ValueError(f"{ctx}: piecewise sigma_res list must be "
                         "non-empty")
    parsed = []
    for i, item in enumerate(entries):
        try:
            lo, hi = item["window"]
            s = float(item["sigma"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"{ctx}[{i}]: piecewise sigma_res entries must be "
                "{'window': (lo, hi), 'sigma': s} (got "
                f"{item!r})") from exc
        lo, hi = float(lo), float(hi)
        if not hi > lo:
            raise ValueError(
                f"{ctx}[{i}].window ({lo}, {hi}): require lo < hi")
        if not s > 0:
            raise ValueError(
                f"{ctx}[{i}].sigma: must be positive, got {s}")
        parsed.append((lo, hi, s))
    parsed.sort(key=lambda w: w[0])
    for j in range(len(parsed) - 1):
        hi_j = parsed[j][1]
        lo_next = parsed[j + 1][0]
        if not np.isclose(hi_j, lo_next, rtol=0, atol=_WINDOW_ATOL):
            kind = "overlap" if hi_j > lo_next else "gap"
            raise ValueError(
                f"{ctx}: piecewise sigma_res windows must exactly "
                "partition the smearing support (no gaps/overlaps) -- "
                f"{kind} between window {j} ending at {hi_j:g} and "
                f"window {j + 1} starting at {lo_next:g}")
    return parsed


def _normalize_smear(smear_limits, sigma_res, ctx):
    """Shared by ``DataSet`` and ``PredictionSpec``: ``smear_limits`` as
    ``None`` or a list of ``(lo, hi)`` tuples (a single window may be given
    bare), plus the parsed piecewise ``sigma_res`` windows (``None`` for a
    scalar).  ``ctx`` is the message prefix (e.g. ``"dataset 'a'"``)."""
    limits = None
    if smear_limits is not None:
        lims = list(smear_limits)
        if len(lims) == 2 and np.isscalar(lims[0]):
            lims = [tuple(lims)]  # a single (lo, hi) window
        limits = [tuple(w) for w in lims]
    windows = _parse_piecewise_sigma_res(sigma_res, f"{ctx}.sigma_res")
    if windows is not None and limits is not None:
        raise ValueError(
            f"{ctx}: piecewise 'sigma_res' already "
            "declares its own windows -- an explicit 'smear_limits' "
            "is redundant/ambiguous alongside it; drop one")
    return limits, windows


def _sigma_res_max(windows, sigma_res):
    """The scalar ``sigma_res``, or the largest per-window sigma."""
    if windows is not None:
        return max(s for _, _, s in windows)
    return float(sigma_res)


@dataclass(eq=False)
class DataSet:
    """One experiment's record: which reaction it measures, its data (if
    any), and its experimental effects -- normalisation, resolution,
    energy calibration and (for a ``dsigma`` reaction) c.m. angle.  Several
    datasets may reference the same :class:`~mrmpy.channels.Reaction`
    (physics computed once per theta and shared across them, see
    :meth:`FitSpec.residuals`).

    ``reaction`` is the index into ``model.reactions`` this dataset is
    bound to (whatever :meth:`~mrmpy.model.MRMModel._resolve_reaction`
    accepts elsewhere; here always a plain ``int``).  ``observable`` lives
    on that ``Reaction`` object; look it up via
    ``model.reactions[dataset.reaction]``.

    ``Y``/``DY`` (and, in step, ``E``) are ``None`` for a *prediction-only*
    dataset: one declared (and still plotted) with no measured data, so
    it contributes nothing to :meth:`FitSpec.residuals`/``log_prob`` --
    its ``norm``/``de`` must then be fixed (no prior; validated in
    :meth:`FitSpec.__init__`).  ``e_plot`` is the energy grid used for
    that dataset's posterior band/curve plot.

    ``norm`` (initial value; a per-dataset multiplicative scale of the
    *model*, never the data -- AZURE2 does the reverse) and ``sigma_res``
    (Gaussian resolution, MeV 1-sigma; ``0`` = no smearing) mirror the
    experimental fields of a measured curve.
    ``sigma_res`` is either a single scalar for the whole dataset, or
    a piecewise-constant per-SOURCE-window resolution: a list of
    ``{"window": (lo, hi),
    "sigma": s}`` entries, ``Y(E) = sum_k int_{I_k} N(E-E'; s_k)
    sigma(E') dE'`` -- the SAME ``smear_limits`` window loop below, but
    with each window's own ``sigma`` instead of one dataset-wide value.
    Exact for a genuinely piecewise-constant resolution, yield-conserving
    and continuous in ``E`` at the window edges (unlike the
    workaround of splitting the *query* axis into several ``DataSet``s,
    which partitions ``E`` rather than the smearing kernel and can leave
    a visible seam on a resonance straddling the split).  The windows
    must exactly PARTITION their combined support (no gaps, no overlaps,
    checked in :func:`_parse_piecewise_sigma_res`) -- a malformed
    partition is refused at construction, like any other schema error.
    A piecewise ``sigma_res`` supplies its own windows and is therefore
    mutually exclusive with an explicit ``smear_limits`` (ambiguous
    otherwise: refused in :meth:`__post_init__`).  There is still no
    support for a resolution that varies CONTINUOUSLY with energy --
    only piecewise-constant, one ``sigma`` per declared window.
    ``smear_limits``/``smear_extrapolate`` are the Gaussian-convolution
    integration window(s) (default: the full grid) and whether to
    linearly extrapolate the model outside it, summed over windows when a
    list of several is given (scalar ``sigma_res`` only -- see above).
    ``angle`` (c.m. degrees, strictly in
    ``(0, 180)``) is required iff the reaction is ``dsigma``, forbidden
    otherwise (validated in :meth:`FitSpec.__init__`, where the reaction
    is known).  ``de`` is a fixed or fittable energy-calibration offset,
    MeV: the model is evaluated at ``E_data + de`` (a positive ``de``
    means the apparatus under-reported energies); fittable iff a prior is
    declared for ``f"{label}.de"`` in the ``FitSpec``'s ``priors``, fixed
    (applied but absent from theta) otherwise.

    ``likelihood`` is ``"gaussian"`` (default, independent normal errors on
    ``Y``/``DY``) or ``"poisson"`` (raw counting statistics: ``DY`` must be
    ``sqrt(N)``-like, see below).  ``"poisson"`` is refused for a
    prediction-only dataset (no ``Y``) and for any ``Y<=0``/``DY<=0``, and
    is only accepted through a "counting gate" checked here at
    construction: ``N_i = round((Y_i/DY_i)^2)`` must satisfy
    ``|(Y_i/DY_i)^2 - N_i| <= poisson_gate*max(N_i,1)`` at *every*
    point (the guard against fitting a Poisson likelihood to errors that
    are not actually ``sqrt(N)`` raw counts); it warns (not refuses) if
    any ``N_i`` exceeds ``0.5/poisson_gate``, the point past which
    the gate can no longer discriminate.  ``N``/``w`` (``w_i =
    Y_i/DY_i^2``, the per-point Poisson scale/weight) are then stored for
    :meth:`FitSpec.log_prob`/``pointwise_loglik`` to use -- computed here,
    not user-supplied.
    """

    reaction: int
    E: np.ndarray | None
    Y: np.ndarray | None
    DY: np.ndarray | None
    e_plot: np.ndarray
    label: str | None = None
    norm: float = 1.0
    sigma_res: float | list[dict] = 0.0
    smear_limits: tuple | list | None = None
    smear_extrapolate: bool = False
    angle: float | None = None
    de: float = 0.0
    likelihood: str = "gaussian"
    #: relative coefficient of the Poisson counting gate (> 0; only used
    #: for likelihood="poisson"); default is _COUNTING_GATE_COEFF.
    poisson_gate: float = _COUNTING_GATE_COEFF
    #: omit the exit-channel factor ``k_f / mu_f`` in the HOES model
    #: (default ``False``, matching ApJ 708 Eq. 6 / Mukhamedzhanov 2011
    #: Eq. 115 / Tribble 2014 Eq. 2.79 / MSB 2017 Eq. 34).  Set ``True``
    #: to multiply by ``k_f / mu_f`` on the grid before smearing (opt-in
    #: matching ApJ 777, 143 (2013), Eq. 14 / Tumino et al. 2021
    #: Eq. 50); hoes reactions only (checked in FitSpec).
    exit_momentum: bool = False
    #: the 'file:' path as declared in the YAML (relative to the config's
    #: directory), kept only so run_fit can archive the data file into
    #: outdir alongside the config; None for inline E/Y/DY data or a
    #: prediction-only dataset.
    data_file: str | None = None
    #: computed by __post_init__ for likelihood="poisson" only (None
    #: otherwise); not a constructor argument.
    N: np.ndarray | None = field(default=None, init=False, repr=False)
    w: np.ndarray | None = field(default=None, init=False, repr=False)
    #: piecewise sigma_res, parsed/validated: None (the ordinary
    #: scalar sigma_res case) or a lo-sorted, partition-validated list of
    #: (lo, hi, sigma) triples -- see _parse_piecewise_sigma_res and
    #: smear_windows().  Not a constructor argument -- derived from
    #: sigma_res in __post_init__.
    sigma_res_windows: list | None = field(default=None, init=False,
                                           repr=False)

    def __post_init__(self):
        self.smear_limits, self.sigma_res_windows = _normalize_smear(
            self.smear_limits, self.sigma_res, f"dataset {self.name!r}")

        if self.likelihood not in ("gaussian", "poisson"):
            raise ValueError(
                f"dataset {self.name!r}: likelihood must be 'gaussian' "
                f"or 'poisson' (got {self.likelihood!r})")
        self.poisson_gate = _positive_finite(
            self.poisson_gate, f"dataset {self.name!r}: poisson_gate")
        if self.likelihood == "poisson":
            if self.Y is None:
                raise ValueError(
                    f"dataset {self.name!r}: likelihood='poisson' "
                    "requires data -- this dataset is prediction-only "
                    "(no 'data:')")
            Y = np.asarray(self.Y, dtype=float)
            DY = np.asarray(self.DY, dtype=float)
            if np.any(Y <= 0) or np.any(DY <= 0):
                raise ValueError(
                    f"dataset {self.name!r}: likelihood='poisson' "
                    "requires every Y>0 and DY>0")
            ratio = (Y / DY) ** 2
            N = np.round(ratio)
            tol = self.poisson_gate * np.maximum(N, 1.0)
            bad = np.abs(ratio - N) > tol
            if np.any(bad):
                k = int(np.argmax(bad))
                raise ValueError(
                    f"dataset {self.name!r}: likelihood='poisson' but "
                    f"(Y/DY)^2 is not close to an integer at index {k} "
                    f"(Y={Y[k]!r}, DY={DY[k]!r}, (Y/DY)^2={ratio[k]!r}, "
                    f"nearest N={int(N[k])}) -- errors are not sqrt(N); "
                    "Poisson likelihood not applicable")
            # the gate is toothless once N is large enough that 0.5 (the
            # largest possible |ratio - N| for ANY real ratio, by
            # nearest-integer rounding) is itself <= tol -- warn (not
            # refuse) rather than silently accept a point the gate could
            # never have rejected.
            toothless = N > 0.5 / self.poisson_gate
            if np.any(toothless):
                k = int(np.argmax(toothless))
                warnings.warn(
                    f"dataset {self.name!r}: likelihood='poisson' -- "
                    f"N={int(N[k])} at index {k} exceeds "
                    f"0.5/{self.poisson_gate} "
                    f"({0.5 / self.poisson_gate:.0f}), the point past "
                    "which the counting gate can no longer discriminate "
                    "sqrt(N) errors from any other DY -- the check passed "
                    "but cannot meaningfully reject at this N",
                    # 1 = __post_init__, 2 = the generated __init__, 3 = the
                    # caller of DataSet(...)
                    stacklevel=3)
            self.N = N
            self.w = Y / DY ** 2

    @property
    def name(self) -> str:
        """Display label: ``label``, or ``rxn<reaction>`` when it is None
        or empty.
        Parameter names (``<name>.norm``/``.de``) derive from it."""
        return self.label or f"rxn{self.reaction}"

    def smear_windows(self):
        """Canonical ``[(limits, sigma), ...]`` this dataset's Gaussian
        convolution sums over -- ``limits`` is ``None`` (the whole
        ``model.e_grid``) or an ``(lo, hi)`` window, ``sigma`` its own
        resolution.  Piecewise ``sigma_res`` supplies its own
        already-validated windows/sigmas directly; scalar ``sigma_res``
        reuses ``smear_limits`` (default: the whole grid) with the one
        dataset-wide ``sigma_res`` on every window -- IDENTICAL in
        content and iteration order to a plain ``ds.smear_limits or
        [None]`` loop.  ``[]`` means "no smearing"
        (``sigma_res<=0``, scalar-only case) -- the caller then falls
        back to plain linear interpolation."""
        if self.sigma_res_windows is not None:
            return [((lo, hi), s) for lo, hi, s in self.sigma_res_windows]
        if self.sigma_res > 0:
            return [(w, self.sigma_res) for w in (self.smear_limits or [None])]
        return []

    @property
    def sigma_res_max(self) -> float:
        """A single representative resolution -- the scalar ``sigma_res``
        itself, or (piecewise) the largest per-window ``sigma`` -- for
        callers that only need a conservative padding/gate width (e.g.
        the e_grid-coverage widening pad), not the full per-window
        detail."""
        return _sigma_res_max(self.sigma_res_windows, self.sigma_res)


@dataclass(eq=False)
class PredictionSpec:
    """One AZURE2-style "segment without data" (a ``predictions:`` YAML
    entry): a self-contained
    entrance/exit/observable/energy-range physics segment with no measured
    data and no normalisation, plus optional per-segment experimental
    effects (mirroring :class:`DataSet`'s ``sigma_res`` -- scalar or
    piecewise -- /``smear_limits``/``smear_extrapolate``, independent of
    every other segment).

    ``reaction`` is the standalone :class:`~mrmpy.channels.Reaction` built
    for this segment -- not (yet) a member of any :class:`~mrmpy.model.
    MRMModel`'s ``reactions`` list; the ``mrmpy calculate`` engine appends
    it when it builds/reuses a calc-time model.  ``observable`` is the
    user-facing mrmpy value, ``"angle_integrated"`` (emits both sigma and
    sfactor from one calculation) or ``"hoes"`` -- NOT necessarily the same
    string as ``reaction.observable`` (built as plain ``"sigma"`` for
    ``"angle_integrated"``, since that is the physics ``MRMModel`` actually
    computes; the S-factor is derived from it afterwards).  ``e_cm`` is the
    expanded entrance c.m. energy grid (already converted from ``frame:
    excitation`` if declared); ``step`` is the segment's own declared
    energy step (0 for a single point).  ``reaction_index``/``ds_index``
    are filled in later by the ``mrmpy calculate`` engine (positions into
    the calc-time model's ``reactions``/``datasets`` once built) -- ``None``
    until then.
    """

    label: str
    reaction: Reaction
    observable: str
    e_cm: np.ndarray
    step: float
    sigma_res: float | list[dict] = 0.0
    smear_limits: tuple | list | None = None
    smear_extrapolate: bool = False
    reaction_index: int | None = None
    ds_index: int | None = None
    #: piecewise sigma_res, parsed/validated -- see
    #: DataSet.sigma_res_windows; not a constructor argument.
    sigma_res_windows: list | None = field(default=None, init=False,
                                           repr=False)

    def __post_init__(self):
        self.smear_limits, self.sigma_res_windows = _normalize_smear(
            self.smear_limits, self.sigma_res, f"prediction {self.label!r}")

    @property
    def sigma_res_max(self) -> float:
        """See :attr:`DataSet.sigma_res_max` -- a single representative
        resolution for callers (``mrmpy calculate``'s extent padding)
        that only need a conservative width, not the per-window detail;
        ``as_dataset()`` carries the full piecewise detail through
        instead, for the actual convolution."""
        return _sigma_res_max(self.sigma_res_windows, self.sigma_res)

    def as_dataset(self) -> DataSet:
        """A prediction-only :class:`DataSet` bound to this segment's
        reaction: no data, fixed ``norm=1.0``/``de=0.0``, carrying this
        segment's own smear fields -- the AZURE2 "Extrapolate Without
        Data" record, with this segment's optional resolution
        convolution.

        Requires ``self.reaction_index`` to already be set: unlike
        ``self.reaction`` (a standalone :class:`~mrmpy.channels.Reaction`,
        not yet a member of any model's ``reactions`` list),
        :class:`DataSet.reaction` must be the int index of that Reaction
        *within the calc-time model* it will be evaluated against --
        exactly the contract every other ``DataSet`` in a
        :class:`FitSpec` follows.  The ``mrmpy calculate`` engine
        (:mod:`mrmpy.calculate`) appends this segment's ``reaction`` to
        the calc-time model's ``reactions`` list, sets
        ``reaction_index`` to its position there, and only then calls
        this method.
        """
        if self.reaction_index is None:
            raise ValueError(
                f"PredictionSpec {self.label!r}.as_dataset(): "
                "reaction_index is not set -- append this segment's "
                "'reaction' to the calc-time model's reactions list and "
                "set reaction_index to its position there first (see "
                "mrmpy.calculate._build_calc_spec)")
        return DataSet(reaction=self.reaction_index, E=None, Y=None,
                       DY=None, e_plot=self.e_cm, label=self.label,
                       norm=1.0, sigma_res=self.sigma_res,
                       smear_limits=self.smear_limits,
                       smear_extrapolate=self.smear_extrapolate, de=0.0)


def _support(p, q=_SUPPORT_TAIL):
    """Finite support of a prior (quantile-clipped when unbounded); used for
    the optimizer bounds and the walker-ball clipping.

    This is also what :meth:`FitSpec.log_prior` enforces
    (``-inf`` outside ``[LO, HI]``), so a declared ``normal`` prior is
    actually sampled as a *truncated* normal at these quantiles (+/-5.998
    sigma for the default ``q=1e-9``, i.e. ``stats.norm.isf(q)``) --
    negligible, but real and otherwise undeclared.  Anything that
    reconstructs a prior's sigma from the clipped support width depends on
    this convention.
    """
    a, b = p.support()
    if not np.isfinite(a):
        a = p.ppf(q)
    if not np.isfinite(b):
        b = p.ppf(1.0 - q)
    return float(a), float(b)


#: how far beyond model.e_grid (in units of the dataset's own sigma_res)
#: the "widened" comparison integration window reaches in
#: FitSpec._check_e_grid_coverage -- large enough that the widened curve
#: is effectively the untruncated convolution.  The criterion is based on
#: the effect on the curve, not on a sigma count, because a sigma count
#: cannot tell whether the discarded tail carries any cross section.
_EGRID_WIDEN_SIGMA = 6.0

#: a truncation-vs-widened difference below this fraction of a data
#: point's own DY is not worth a warning -- 10% of a 1-sigma error bar is
#: a conservative "this could plausibly move the fit" bar, well below
#: "this dominates the residual" but well above floating-point/quadrature
#: noise.
_EGRID_DY_FRACTION = 0.10

#: relative-change fallback used only when a dataset has no DY (or DY is
#: identically zero) so the 10%-of-DY criterion has nothing to divide by;
#: 1e-3 is the level at which two smeared curves are treated as the same
#: (the accuracy of a typical quadrature-based smearing).
_EGRID_REL_FALLBACK = 1e-3

#: the natural-log overflow bound of a double (~709.8), used by
#: FitSpec._check_e_grid_coverage's S-factor representability check.
#: The check compares `log(sigma_grid) + sfactor_log_factor` on the grid
#: nodes (the log of S itself, the quantity that overflows) against this
#: bound.  The bare S-factor prefactor alone is not a reliable test: sigma
#: may already have underflowed to exactly 0, or the product may overflow
#: although the prefactor looks fine.
_LOG_DBL_MAX = np.log(np.finfo(float).max)

#: threshold for the S-factor grid-adequacy diagnostic
#: (``FitSpec._check_e_grid_coverage``): ``Delta_grid * |d ln(S)/dE|``
#: on the S grid curve is compared against this.  At 0.3 the interpolated
#: S-factor is already off by a few percent.
#: WARN-ONLY (never a refusal), per the standing constraint that new
#: physics-domain checks warn/mask, not refuse.
_SFACTOR_VALIDITY_THRESHOLD = 0.3

#: fallback for FitSpec.e_grid_decimals when model_build carries no
#: 'e_grid_decimals' entry -- config.py does place this key on
#: model_build (it is not a MRMModel constructor kwarg, so every call
#: site that splats model_build into MRMModel(...) must filter it out
#: first), but a hand-built FitSpec need not.  Mirrors config.py's own
#: default for model.e_grid_decimals (`mnode.get("e_grid_decimals", 7)`);
#: keep the two in sync if that default ever changes (see calculate.py's
#: covering-grid rebuild).
_DEFAULT_E_GRID_DECIMALS = 7


def _smear_windows(e_grid, grid_curve, e_query, *, windows, extrapolate,
                   geom_cache=None, cache_key=None):
    """Sum ``smear_gaussian`` over ``windows`` (a ``[(limits, sigma), ...]``
    list), or plain linear interpolation when ``windows`` is empty
    (``sigma_res <= 0``, the "no smearing" case) -- the shared kernel-
    application step for ``hoes``/``sigma``/``dsigma`` (direct ``sfactor``
    uses :func:`_smear_sfactor_windows` instead, per AZURE2 Manual Eq. 5).

    ``geom_cache``/``cache_key`` (both ``None`` by default -- the plain
    ``smear_gaussian`` path, unchanged) let a caller with a FIXED
    ``e_query`` across many calls (``FitSpec._apply_dataset``, only for a
    dataset whose ``de`` is not fittable) reuse the y-independent
    ``smear_geometry`` block instead of recomputing it every call; keyed
    on ``cache_key + (window index, sigma, limits, extrapolate, the
    actual e_query bytes)`` so two windows, or two different callers
    reusing the same ``cache_key`` prefix with different windows/e_query
    (e.g. ``FitSpec._check_e_grid_coverage``'s widened-window probe,
    which never passes a cache at all), can't collide."""
    if windows:
        out = 0.0
        for w_idx, (limits, sigma) in enumerate(windows):
            if geom_cache is None:
                out = out + smear_gaussian(e_grid, grid_curve, e_query, sigma,
                                           limits=limits,
                                           extrapolate=extrapolate)
                continue
            key = (*cache_key, w_idx, sigma, limits, extrapolate,
                  np.asarray(e_query, dtype=float).tobytes())
            geom = geom_cache.get(key)
            if geom is None:
                geom = smear_geometry(e_grid, e_query, sigma, limits=limits,
                                      extrapolate=extrapolate)
                geom_cache[key] = geom
            out = out + smear_apply(geom, grid_curve)
        return out
    return np.interp(e_query, e_grid, grid_curve)


def _smear_sfactor_windows(model, ri, s_grid, e_query, *, windows,
                           extrapolate, geom_cache=None, cache_key=None):
    """Direct-reaction S-factor evaluation (AZURE2 Manual Eq. 5):

    - When ``windows`` is non-empty (``sigma_res > 0``): smear ``sigma(E)``
      first and then multiply by ``E * exp(2*pi*eta(E))`` at ``e_query``,
      evaluated via :func:`~mrmpy.smear.smear_sfactor_log` with per-point
      log-shift stabilisation so deep sub-barrier energies never underflow
      or overflow.
    - When ``windows`` is empty (``sigma_res == 0``): return the unsmeared
      S-factor interpolated at ``e_query``."""
    if windows:
        log_grid = model._rxn_data[ri].get("sfactor_log_grid")
        if log_grid is None:
            log_grid = model.sfactor_log_factor(ri, model.e_grid)
        return smear_sfactor_log(
            model.e_grid, s_grid, e_query, windows,
            log_grid,
            model.sfactor_log_factor(ri, e_query),
            extrapolate=extrapolate,
            geom_cache=geom_cache, cache_key=cache_key)
    return np.interp(e_query, model.e_grid, s_grid)


def _window_bounds(limits, g0, g1):
    """A smearing window's ``(lo, hi)`` bound: ``limits`` itself, or the
    whole grid ``(g0, g1)`` when ``limits`` is ``None``."""
    return limits if limits is not None else (g0, g1)


def _within_reach(near, mid, windows, g0, g1):
    """Boolean mask of the grid objects (nodes or segments, ``mid`` their
    positions) that some window of ``windows`` actually smears into:
    ``near(pad)`` -- the objects within ``pad = _EGRID_WIDEN_SIGMA *
    sigma`` (that window's own sigma) of a query point -- with ``mid``
    inside the window's bound."""
    mask = np.zeros(mid.shape, dtype=bool)
    for limits, sigma in windows:
        lo, hi = _window_bounds(limits, g0, g1)
        mask |= near(_EGRID_WIDEN_SIGMA * sigma) & (mid >= lo) & (mid <= hi)
    return mask


def _poisson_masks(m, N):
    """``(bad, zero_zero)`` Poisson edge-case masks for model rate ``m``
    and counts ``N``: ``bad`` (``m < 0``, or ``m == 0`` with ``N > 0``)
    has an undefined likelihood; ``zero_zero`` (``m == 0`` and ``N == 0``)
    contributes exactly the constant term."""
    return (m < 0) | ((m == 0) & (N > 0)), (m == 0) & (N == 0)


def _poisson_term(m, N, w):
    """Per-point ``N ln(w m) - w m`` (the theta-dependent part of the
    Poisson log-likelihood); the undefined ``m <= 0`` points are left to
    the caller's masks."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return N * np.log(w * m) - w * m


class FitSpec:
    """Everything the fit driver needs for one reaction case.

    ``MRMModel`` computes physics only (per-theta interior + per-reaction
    curves); ``FitSpec`` orchestrates the per-dataset experimental layer
    (angle contraction, smearing (for sfactor, smearing sigma in
    locally log-shifted space first and then multiplying by
    E*exp(2*pi*eta), per AZURE2 Manual Eq. 5), energy calibration,
    normalisation) on top of it -- see ``docs/ARCHITECTURE.md``'s
    "Evaluation flow" section for the flow this class implements.
    ``theta`` is laid out as ``[model physics parameters] +
    [per dataset, in declaration order: norm, then de IFF de declares a
    prior (fittable)]``; :meth:`param_index` passes physics lookups
    through to the model (same indices -- the physics prefix is
    unchanged), :meth:`norm_index`/``de_index`` index the nuisance tail.

    Parameters
    ----------
    name : str
        Display name, e.g. ``"A(x,y)B"``.
    model : MRMModel
        The forward model, already built in the desired parametrization.
    priors : dict
        ``{param_name: frozen prior}`` for the free parameters; keys are
        entries of :attr:`param_names` (physics names from
        ``model.param_names``, plus ``f"{dataset.label}.norm"``/``.de``
        for the nuisance tail).  Any object exposing ``.logpdf(x)`` and
        ``.support()`` works (e.g. a ``scipy.stats`` frozen distribution
        or :func:`flat`).  ``FREE`` is the iteration order of this dict.
        A dataset's ``de`` occupies a theta slot iff its ``.de`` name is a
        key here (fittable); otherwise it is a fixed offset, applied but
        absent from theta.
    datasets : list of DataSet
        One or more :class:`DataSet` per reaction (data-bearing or
        prediction-only; several may share one reaction).
        :meth:`residuals`/``log_prob`` sum over every dataset whose ``Y``
        is not ``None``; a prediction-only dataset's ``norm``/``de`` must
        not declare a prior (validated here).
    mask_overrides : dict, optional
        Per-parameter walker-ball 1-sigma scatter, overriding the defaults
        (0.001 for energy ``.E`` parameters, 0.01 otherwise).
    config_path : str, optional
        The YAML file this spec was loaded from; lets multiprocessing
        workers rebuild the spec under a spawn start method.
    tag : str, optional
        Short identifier used in output filenames (defaults to the config
        file's basename, else a sanitised ``name``).
    fit_options : dict, optional
        Driver settings from the config's ``fit:`` section (walkers,
        max_steps, ...); :func:`mrmpy.fit.run_fit` uses them as defaults.
    anchor : dict, optional
        The config's ``normalization_anchor:`` section (``ref_levels``,
        ``window``), consumed by :func:`mrmpy.normalize.anchor_normalization`.
    tex_labels : dict, optional
        Publication labels per parameter name, as built by
        :func:`mrmpy.labels.tex_labels` (the config layer passes the
        YAML ``tex:`` overrides through).  ``None`` -> auto-generated
        on demand when ``labels="tex"`` plotting is requested.
    predictions : list of PredictionSpec, optional
        The config's ``predictions:`` segments (without-data, see
        :class:`PredictionSpec`), stored as ``self.predictions`` -- never
        merged into ``self.datasets``, so ``fit``/``normalize`` parse and
        validate them but never evaluate them.  ``mrmpy calculate`` is what
        does.
    model_build : dict, optional
        The exact ``MRMModel`` construction kwargs used for ``model``,
        except ``e_grid`` -- stored as ``self.model_build`` so a later
        engine can rebuild an identical-physics model on a different grid.
        May also carry ``e_grid_decimals`` (config.py's rounding
        precision, see :attr:`e_grid_decimals`), which is NOT a
        ``MRMModel`` constructor kwarg -- filter it out before splatting
        this dict into ``MRMModel(...)``.
    """

    def __init__(self, name, model, priors=None,
                 mask_overrides=None, config_path=None,
                 tag=None, fit_options=None, anchor=None, tex_labels=None,
                 datasets=None, predictions=None, model_build=None):
        self.name = name
        self.model = model
        if not model.M_penetrability:
            raise ValueError(
                "FitSpec: M_penetrability=False is a diagnostic-only "
                "MRMModel option and is not allowed for fitting runs; "
                "use M_penetrability=True (the default)")
        #: parsed `predictions:` segments (PredictionSpec list, [] if
        #: none) -- NOT part of self.datasets; fit/normalize parse and
        #: validate this section but never evaluate it (mrmpy calculate
        #: does)
        self.predictions = list(predictions) if predictions is not None else []
        #: the MRMModel construction kwargs used to build self.model,
        #: except e_grid; lets a later engine rebuild the model on a
        #: different (covering/extrapolated) grid with identical physics.
        #: only this dict is copied -- its list-valued entries (levels,
        #: reactions) are NOT: treat them as read-only and build a new
        #: list (e.g. ``model_build['reactions'] + [...]``) rather than
        #: mutating one in place, or self.model would see it too.  May
        #: also carry 'e_grid_decimals' (see below), which is NOT a
        #: MRMModel constructor kwarg -- any caller that splats this dict
        #: into MRMModel(...) must filter that key out first (config.py
        #: and calculate.py both do).
        self.model_build = dict(model_build) if model_build is not None else {}
        #: the config's model.e_grid_decimals -- threaded through
        #: model_build (config.py places it there) so a later engine
        #: (mrmpy calculate's covering-grid rebuild) rounds new grid
        #: points to the same precision the original e_grid was built
        #: with; falls back to
        #: _DEFAULT_E_GRID_DECIMALS for a hand-built spec whose
        #: model_build omits the key.
        self.e_grid_decimals = int(self.model_build.get(
            "e_grid_decimals", _DEFAULT_E_GRID_DECIMALS))
        if priors is None:
            raise ValueError("FitSpec: 'priors' is required")
        self.priors = dict(priors)
        self.config_path = (os.path.abspath(config_path)
                            if config_path is not None else None)
        if tag is None:
            if config_path is not None:
                tag = os.path.splitext(os.path.basename(config_path))[0]
            else:
                tag = sanitize_label(name)
        self.tag = tag
        self.fit_options = dict(fit_options or {})
        self.anchor = dict(anchor) if anchor else None
        self._tex_overrides = dict(tex_labels or {})

        if datasets is None:
            raise ValueError("FitSpec: 'datasets' is required")
        self.datasets = list(datasets)

        # the data-bearing datasets and their distinct reactions, fixed
        # for the life of the spec (used by every likelihood evaluation)
        self._data_idx = [i for i, ds in enumerate(self.datasets)
                          if ds.Y is not None]
        self._data_reactions = sorted({self.datasets[i].reaction
                                       for i in self._data_idx})

        # --- theta layout: [model physics] + per dataset [norm, de?] -----
        self._n_phys = model.n_params
        phys_names = list(model.param_names)
        nuisance_names, nuisance_vals = [], []
        self._norm_idx, self._de_idx = {}, {}
        self._smear_geom_cache = {}
        for i, ds in enumerate(self.datasets):
            rxn = model.reactions[ds.reaction]
            if rxn.observable == "dsigma":
                if ds.angle is None or not (0 < ds.angle < 180):
                    raise ValueError(
                        f"dataset {ds.name!r}: reaction "
                        f"{ds.reaction!r} is observable='dsigma' -- "
                        "angle is required, strictly between 0 and 180 "
                        "degrees (c.m.)")
            elif ds.angle is not None:
                raise ValueError(
                    f"dataset {ds.name!r}: angle is only meaningful for "
                    "an observable='dsigma' reaction")
            if ds.exit_momentum and rxn.observable != "hoes":
                raise ValueError(
                    f"dataset {ds.name!r}: exit_momentum=true is only "
                    "meaningful for an observable='hoes' reaction")

            label = ds.name
            norm_name = f"{label}.norm"
            de_name = f"{label}.de"
            if ds.Y is None and (norm_name in self.priors
                                 or de_name in self.priors):
                raise ValueError(
                    f"dataset {label!r} is prediction-only (no data) -- "
                    "its norm/de must be fixed (no prior); remove the "
                    f"prior on {norm_name!r}/{de_name!r}")

            self._norm_idx[i] = self._n_phys + len(nuisance_names)
            nuisance_names.append(norm_name)
            nuisance_vals.append(ds.norm)
            if de_name in self.priors:
                self._de_idx[i] = self._n_phys + len(nuisance_names)
                nuisance_names.append(de_name)
                nuisance_vals.append(ds.de)

        # two datasets sharing a reaction (or otherwise auto-deriving the
        # same fallback f"rxn{ds.reaction}" label) produce the SAME
        # nuisance name -- FREE_IDX resolves by name, so a prior meant for
        # the second dataset would silently attach to the first's slot
        # instead (and the second's norm/de would silently stay frozen at
        # its initial value); reject this loudly instead, the same way
        # config.py rejects two datasets resolving to the same sanitized
        # output-file label.
        dupes = [n for n, c in Counter(nuisance_names).items() if c > 1]
        if dupes:
            raise ValueError(
                f"duplicate dataset parameter name(s) {dupes} -- give "
                "distinct 'label:'s to datasets sharing a reaction")

        self.param_names = phys_names + nuisance_names
        self.n_params = len(self.param_names)
        self.theta_full = np.concatenate(
            [model.theta0(), np.array(nuisance_vals, dtype=float)])

        names = self.param_names
        self.FREE = list(priors)
        unknown = [n for n in self.FREE if n not in names]
        if unknown:
            raise ValueError(
                f"priors declare unknown parameter name(s) {unknown} -- "
                f"valid names for this spec: {names}")
        self.FREE_IDX = np.array([names.index(n) for n in self.FREE],
                                 dtype=int)
        self.LO = np.array([_support(priors[n])[0] for n in self.FREE])
        self.HI = np.array([_support(priors[n])[1] for n in self.FREE])
        # flat priors are fully handled by the LO/HI support check; only the
        # shaped ones contribute a non-constant logpdf
        self._shaped = [(i, priors[n]) for i, n in enumerate(self.FREE)
                        if getattr(priors[n], "dist", None) is None
                        or priors[n].dist.name != "uniform"]

        # Nearly every shaped prior in
        # practice is a frozen scipy.stats.norm (config.py's 'normal:'),
        # each costing a full scipy round-trip through .logpdf(); split
        # _shaped into a vectorizable normal subset (evaluated with one
        # closed-form numpy expression) and a generic remainder (anything
        # else); _shaped itself is kept, other code reads it directly.
        norm_idx, norm_loc, norm_scale, generic = [], [], [], []
        for i, p in self._shaped:
            loc_scale = None
            if getattr(p, "dist", None) is not None and p.dist.name == "norm":
                loc_scale = _norm_loc_scale(p)
            if loc_scale is not None:
                norm_idx.append(i)
                norm_loc.append(loc_scale[0])
                norm_scale.append(loc_scale[1])
            else:
                generic.append((i, p))
        self._norm_shaped_idx = np.array(norm_idx, dtype=int)
        self._norm_shaped_loc = np.array(norm_loc, dtype=float)
        self._norm_shaped_scale = np.array(norm_scale, dtype=float)
        # the constants of the normal logpdf, kept as two separate terms
        # (not pre-summed) so log_prior's floating-point sum is unchanged
        self._norm_shaped_logscale = np.log(self._norm_shaped_scale)
        self._half_log_2pi = 0.5 * np.log(2 * np.pi)
        self._generic_shaped = generic

        # walker-ball 1-sigma scatter (p0 = INITIAL + MASK * randn)
        overrides = mask_overrides or {}
        self.MASK = np.array(
            [overrides.get(n, _SCATTER_ENERGY if n.endswith(".E")
                                   else _SCATTER_OTHER)
             for n in self.FREE])
        self.INITIAL = self.theta_full[self.FREE_IDX].copy()

        # two-tier: an out-of-grid query point (geometric extent) or a
        # S-factor overflow on the grid RAISES for a data-bearing
        # dataset (unambiguously wrong, propagates out of __init__); a
        # smear_gaussian truncation that discards non-negligible cross
        # section (effect-based, at theta0 and, for a fittable de, at the
        # extremes of its prior support too) only WARNS, since some
        # truncation is genuinely negligible.  See
        # _check_e_grid_coverage's docstring for the full breakdown.
        self._check_e_grid_coverage()

    # ------------------------------------------------------------------
    # nuisance-tail indexers (mirrors model.param_index for the physics
    # prefix, which FitSpec's theta shares byte-for-byte with the model's)
    # ------------------------------------------------------------------
    def param_index(self, level, channel=None) -> int:
        """Flat theta index of a physics (level energy/width) parameter --
        passthrough to :meth:`MRMModel.param_index` (the physics prefix
        occupies identical indices in ``FitSpec``'s theta)."""
        return self.model.param_index(level, channel)

    def _resolve_dataset(self, dataset):
        """Resolve ``dataset`` -- a :class:`DataSet` instance, a label
        (``str``), or a position (``int``-convertible) -- to its index
        into ``self.datasets``.

        Positions are validated against ``[0, len(datasets))``: **negative
        indices are not supported** (no Python-style "from the end"
        wraparound) and raise :class:`IndexError`, same as an index too
        large -- this is a user-facing selector (``mrmpy normalize
        --dataset``), so a typo must fail loudly rather than silently
        resolve to an unrelated dataset.
        """
        if isinstance(dataset, DataSet):
            return self.datasets.index(dataset)
        if isinstance(dataset, str):
            for i, ds in enumerate(self.datasets):
                if ds.label == dataset:
                    return i
            raise KeyError(f"no dataset with label {dataset!r}")
        i = int(dataset)
        n = len(self.datasets)
        if not (0 <= i < n):
            raise IndexError(
                f"dataset index {i}: spec has {n} dataset(s) (0..{n - 1})")
        return i

    def norm_index(self, dataset=0) -> int:
        """Flat theta index of ``dataset``'s normalisation."""
        return self._norm_idx[self._resolve_dataset(dataset)]

    def de_index(self, dataset=0) -> int:
        """Flat theta index of ``dataset``'s energy-calibration offset.

        Raises if that dataset's ``de`` is not fittable (no prior
        declared for ``f"{label}.de"`` -- it is then a fixed offset,
        applied but absent from theta)."""
        i = self._resolve_dataset(dataset)
        if i not in self._de_idx:
            ds = self.datasets[i]
            label = ds.name
            raise ValueError(
                f"de_index: dataset {label!r} has no fittable 'de' -- "
                f"declare a prior for {label!r}.de to make it fittable, "
                "or apply the fixed DataSet.de value directly")
        return self._de_idx[i]

    def theta0(self) -> np.ndarray:
        """The full initial theta vector (physics + nuisance tail)."""
        return self.theta_full.copy()

    # ------------------------------------------------------------------
    def tex_label_maps(self):
        """Publication (mathtext) labels per parameter name.

        Returns the ``{"sampled", "width", "anc2", "anc2t"}`` dict of
        :func:`mrmpy.labels.tex_labels`, with the config's ``tex:``
        overrides applied.  Built on demand so the base import stays
        light.
        """
        from .labels import tex_labels
        o = self._tex_overrides
        return tex_labels(self.model, self.datasets, pair_tex=o.get("pair"),
                          level_tex=o.get("level"),
                          dataset_tex=o.get("dataset"))

    # ------------------------------------------------------------------
    # evaluation flow (the core of the datasets-decoupled design): one
    # eval_context + one raw curve per DISTINCT reaction referenced, per
    # theta -- shared across every dataset bound to that reaction -- then
    # per-dataset angle contraction / smearing / norm.
    # ------------------------------------------------------------------
    def _raw_for_reaction(self, ri, theta_phys, ctx):
        """The once-per-(theta, reaction) physics piece: ``model.raw``
        for hoes/sigma/sfactor, or :meth:`MRMModel.dsigma_curves`
        (``{"tfull", "BL"}``) for dsigma -- the latter because the
        elastic per-dataset IT term needs ``T_full`` itself, not just the
        angle-independent ``B_L`` alone (see that method's docstring)."""
        rxn = self.model.reactions[ri]
        if rxn.observable == "dsigma":
            return self.model.dsigma_curves(theta_phys, ri, ctx)
        return self.model.raw(theta_phys, ri, ctx)

    def _eval_context_and_raw(self, theta, reactions):
        """Build the shared per-theta context once, and the per-reaction
        raw physics piece once per entry of ``reactions`` (a caller
        touching several datasets on one reaction must pass its index
        only once -- see ``residuals``)."""
        theta_phys = theta[:self._n_phys]
        ctx = self.model._eval_context_channel(theta_phys)
        raw_cache = {ri: self._raw_for_reaction(ri, theta_phys, ctx)
                    for ri in reactions}
        return theta_phys, ctx, raw_cache

    def _dataset_grid_curve(self, ds, ri, rxn, theta_phys, ctx, raw_cache):
        """The angle-contracted (``dsigma`` only) curve on ``model.e_grid``,
        pre-smearing -- the piece ``_apply_dataset`` and the e_grid-coverage
        diagnostic (``_check_e_grid_coverage``) both smear independently."""
        raw = raw_cache[ri]
        if rxn.observable == "dsigma":
            return self.model.dsigma_at_angle(theta_phys, ri, ds.angle,
                                              ctx=ctx, precomputed=raw)
        if ds.exit_momentum:
            # ApJ 777, 143 (2013) Eq. 14 / Tumino 2021 Eq. 50 opt-in: multiply by
            # k_f / mu_f on the grid before smearing (new array: raw_cache
            # stays untouched)
            kf = self.model.exit_momentum(ri)
            return raw * (kf / rxn.exit.mu)
        return raw

    def _apply_dataset(self, i, e_out, theta, theta_phys, ctx, raw_cache):
        """The per-dataset experimental layer on top of the shared
        physics: angle contraction (dsigma only) -> Gaussian smearing at
        ``e_out + de`` (for direct ``sfactor`` with ``sigma_res > 0``, smears
        ``sigma(E)`` first and multiplies by ``E exp(2 pi eta(E))`` at
        ``e_out + de`` per AZURE2 Manual Eq. 5, via log-shift stabilisation)
        -> normalisation.

        Reuses ``self._smear_geom_cache`` for the smearing geometry
        (``smear.smear_geometry`` / ``smear.smear_log_geometry``) whenever
        this dataset's ``de`` is fixed (not fittable, ``i not in self._de_idx``)
        -- ``e_query`` is then the same on every call across the whole chain,
        so only the y-dependent step need repeat.  A fittable ``de``
        moves ``e_query`` every call, so the cache is skipped entirely
        for that dataset (never populated, never consulted) rather than
        growing unboundedly.

        No ``np.isfinite`` guard on the result, deliberately: this is the
        emcee hot loop, and ``_check_e_grid_coverage`` already refuses an
        unrepresentable S-factor up front at theta0."""
        ds = self.datasets[i]
        ri = ds.reaction
        rxn = self.model.reactions[ri]
        e_out = np.asarray(e_out, dtype=float)
        de = theta[self._de_idx[i]] if i in self._de_idx else ds.de
        e_query = e_out + de

        grid_curve = self._dataset_grid_curve(ds, ri, rxn, theta_phys, ctx,
                                              raw_cache)
        if i in self._de_idx:
            geom_cache, cache_key = None, None
        else:
            geom_cache, cache_key = self._smear_geom_cache, (i,)
        if rxn.observable == "sfactor":
            out = _smear_sfactor_windows(
                self.model, ri, grid_curve, e_query,
                windows=ds.smear_windows(),
                extrapolate=ds.smear_extrapolate,
                geom_cache=geom_cache, cache_key=cache_key)
        else:
            out = _smear_windows(self.model.e_grid, grid_curve, e_query,
                                 windows=ds.smear_windows(),
                                 extrapolate=ds.smear_extrapolate,
                                 geom_cache=geom_cache, cache_key=cache_key)
        return theta[self._norm_idx[i]] * out

    def sfactor_curve(self, theta, e_query, dataset, *, cache=True,
                      raw_cache=None):
        """S-factor of ``dataset``'s reaction at the absolute grid energies
        ``e_query``: when ``sigma_res > 0``, smears ``sigma(E)`` first and
        multiplies by ``E exp(2 pi eta(E))`` at ``e_query`` (AZURE2 Manual
        Eq. 5, via log-shift stabilisation); when ``sigma_res == 0``,
        interpolates the unsmeared S-factor (:meth:`MRMModel.sfactor_grid`).
        Unnormalised.

        ``e_query`` is NOT shifted by the dataset's ``de``: callers add
        whatever offset they want.  ``raw_cache`` (``{reaction index:
        raw}``, as built by ``_eval_context_and_raw``) is reused when given,
        otherwise the context and raw curve are built here.  ``cache``
        enables the smearing-geometry cache, valid only while ``e_query``
        is the same on every call (a fixed ``de``).  Raises
        :class:`ValueError` on a non-finite value."""
        i = self._resolve_dataset(dataset)
        ds = self.datasets[i]
        ri = ds.reaction
        rxn = self.model.reactions[ri]
        if raw_cache is None:
            raw_cache = self._eval_context_and_raw(theta, [ri])[2]
        e_query = np.asarray(e_query, dtype=float)
        s_grid = (raw_cache[ri] if rxn.observable == "sfactor"
                  else self.model.sfactor_grid(ri, raw_cache[ri]))
        out = _smear_sfactor_windows(
            self.model, ri, s_grid, e_query,
            windows=ds.smear_windows(),
            extrapolate=ds.smear_extrapolate,
            geom_cache=self._smear_geom_cache if cache else None,
            cache_key=(i,) if cache else None)
        bad = ~np.isfinite(out)
        if np.any(bad):
            k = int(np.argmax(bad))
            raise ValueError(
                f"the S-factor is non-finite at E={float(e_query[k]):.6g} "
                f"MeV (dataset {ds.name!r})")
        return out

    def _de_tests(self, ds, label):
        """``[(tag, de), ...]`` to probe for one dataset: the nominal
        (fixed-or-current) ``de`` plus, iff ``f"{label}.de"`` declares a
        prior, that prior's support extremes -- an MCMC step can walk a
        fittable ``de`` to either edge dynamically even when the nominal
        case is safe, so every check below that calls this probes all of
        them, not just the initial value."""
        de_name = f"{label}.de"
        if de_name in self.priors:
            de_lo, de_hi = _support(self.priors[de_name])
            return [("nominal", ds.de), ("de_lo", de_lo), ("de_hi", de_hi)]
        return [("nominal", ds.de)]

    def _check_e_grid_coverage(self):
        """Checks run at ``FitSpec`` construction, at theta0: the geometric
        extent (check 1, :meth:`_check_extent`), S-factor representability
        (check 2, :meth:`_check_sfactor_representable`), the S grid curve's
        non-finite nodes and grid adequacy (check 4,
        :meth:`_warn_sfactor_grid`) and smearing truncation (check 3,
        :meth:`_check_smear_truncation`), in that order per dataset.

        Check 4 is WARN-ONLY (never a refusal, unlike checks 1/2's hard
        errors).  (For direct-reaction ``sfactor`` with ``sigma_res > 0``,
        ``sigma(E)`` is smeared first in locally log-shifted space and then
        multiplied by ``E * exp(2*pi*eta(E))`` per AZURE2 Manual Eq. 5,
        eliminating sub-barrier float64 underflow/overflow without losing
        precision.)

        **2/3. S-factor representability + effect-based (smearing
        truncation)**: both live inside the same theta0 model
        evaluation, so both run under the shared ``try/except`` in this method and are
        both skipped, with a warning, if theta0 itself fails to evaluate
        (e.g. after ``mrmpy update-config`` writes back a posterior
        estimate that legitimately sits outside ``er_bounds``/``b_grid``
        for reasons that have nothing to do with e_grid coverage).  This
        is a real trade, made deliberately: checks 1 above run
        unconditionally because they are pure arithmetic, but a check that
        runs always yet answers the S-factor question wrongly (the
        bare-factor tripwire this replaced, calibrated by two point
        reproductions, proved unsound in BOTH directions -- see
        ``_LOG_DBL_MAX``'s docstring) is worse than one that runs whenever
        theta0 is evaluable and is silent only when nothing about theta0
        can be evaluated at all.

        Checks 1-3 all additionally probe a fittable ``de`` (a prior
        declared for ``f"{label}.de"``) at the extremes of that prior's
        support (:meth:`_de_tests`), not just at its initial value -- an
        MCMC step can walk a data point toward an under-covered edge
        dynamically even when the nominal de=0 case is safe; this is the
        silent-bias vector.
        Check 1 is pure arithmetic; checks 2/3 together cost one extra
        model evaluation per dataset that needs either (times up to 3 for
        a fittable de) at FitSpec construction -- not in the emcee hot
        loop.
        """
        model = self.model
        theta = self.theta_full
        theta_phys = theta[:self._n_phys]
        labels = [ds.name for ds in self.datasets]

        # --- check 1 (geometric extent): every dataset, data-bearing or
        # prediction-only -- pure arithmetic, no model evaluation, so it
        # runs unconditionally, before checks 2/3's shared theta0
        # evaluation (which CAN legitimately fail for unrelated reasons)
        # even has a chance to swallow anything.
        for ds, label in zip(self.datasets, labels):
            self._check_extent(ds, label, self._de_tests(ds, label))

        # --- checks 2 (S-factor representability) + 3 (effect-based,
        # smearing truncation): every dataset that needs either -- a
        # data-bearing dataset (check 3), or any dataset (data-bearing or
        # prediction-only) bound to an "sfactor" reaction (check 2) --
        # under one shared theta0 model evaluation.
        idx = [i for i, ds in enumerate(self.datasets)
              if ds.E is not None
              or model.reactions[ds.reaction].observable == "sfactor"]
        if not idx:
            return
        reactions = sorted({self.datasets[i].reaction for i in idx})
        try:
            # A level with every width fixed at exactly 0 (a legal,
            # deliberately-decoupled level -- e.g. `mrmpy import-azure2`'s
            # placeholder scaffolding, or `normalize.py` zeroing
            # non-reference levels) has a level matrix that is genuinely
            # singular (1/0 -> inf) at E == its own er: with gamma == 0 in
            # every channel, that inf is then multiplied by 0 on both
            # sides (entrance and exit sides), an indeterminate 0*inf
            # form that numpy resolves to NaN with a bare "divide"/
            # "invalid value" RuntimeWarning, even though the group's
            # actual physical contribution there is exactly zero (its
            # coupling is zero everywhere, including at its own
            # resonance). errstate here only silences the warning for
            # THIS diagnostic evaluation; see
            # :meth:`_check_sfactor_representable` for how the resulting NaN is
            # told apart from a genuine overflow.
            with np.errstate(divide="ignore", invalid="ignore"):
                ctx = model.eval_context(theta_phys)
                raw_cache = {ri: self._raw_for_reaction(ri, theta_phys, ctx)
                            for ri in reactions}
        except (ValueError, ArithmeticError, RuntimeError,
                np.linalg.LinAlgError) as exc:
            # Diagnostic only, must never block construction: theta0 (e.g. after `mrmpy
            # update-config` writes back an MCMC posterior estimate) can
            # legitimately sit outside er_bounds/b_grid (a ValueError) for
            # reasons that have nothing to do with e_grid coverage -- skip
            # with a (separate, clearly-labelled) warning instead of
            # propagating.  Any other exception propagates.
            # stacklevel=3: 1 = this method, 2 = FitSpec.__init__, 3 = the
            # caller of FitSpec(...).
            warnings.warn(
                "e_grid-coverage diagnostic skipped: could not evaluate "
                f"the model at its initial theta0 ({type(exc).__name__}: "
                f"{exc}) -- unrelated to e_grid coverage and does not "
                "affect the fit itself.", stacklevel=3)
            return

        for i in idx:
            ds = self.datasets[i]
            ri = ds.reaction
            rxn = model.reactions[ri]
            label = labels[i]
            de_tests = self._de_tests(ds, label)

            try:
                with np.errstate(divide="ignore", invalid="ignore"):
                    grid_curve = self._dataset_grid_curve(ds, ri, rxn,
                                                          theta_phys, ctx,
                                                          raw_cache)
            except (ValueError, ArithmeticError, RuntimeError,
                    np.linalg.LinAlgError) as exc:
                # diagnostic only (see above); stacklevel=3 as above
                warnings.warn(
                    f"e_grid-coverage diagnostic skipped for dataset "
                    f"{label!r}: could not evaluate the model "
                    f"({type(exc).__name__}: {exc}) -- unrelated to "
                    "e_grid coverage and does not affect the fit itself.",
                    stacklevel=3)
                continue
            own_windows = ds.smear_windows()

            if rxn.observable == "sfactor":
                # this dataset's query energies over every reachable de
                e_pts = [np.asarray(ds.e_plot, dtype=float)]
                if ds.E is not None:
                    e_pts.append(np.asarray(ds.E, dtype=float))
                e_all = np.concatenate(e_pts)
                q_all = np.concatenate([e_all + de for _, de in de_tests])
                self._check_sfactor_representable(ri, label, q_all,
                                                  own_windows, theta_phys,
                                                  ctx)
                self._warn_sfactor_grid(label, grid_curve, q_all,
                                        own_windows)

            # --- check 3 (effect-based, smearing truncation), data-bearing
            # datasets only.
            if ds.E is None:
                continue
            self._check_smear_truncation(ds, label, de_tests, grid_curve,
                                         own_windows)

    def _check_extent(self, ds, label, de_tests):
        """**1. Geometric extent**: a query point outside
        ``[model.e_grid[0], model.e_grid[-1]]`` is silently CLAMPED to the
        edge value by ``np.interp`` -- no NaN, no warning of its own -- so
        its residual (or plotted curve value) is computed against the
        wrong model value.  Runs for **every** dataset, data-bearing or
        prediction-only alike -- ``ds.E`` is skipped when it is ``None``
        (nothing to check), but ``ds.e_plot`` is checked regardless (a
        genuinely data-free dataset's plotted curve is not exempt: this
        check's scope is "each dataset's e_plot", not "each data-bearing
        dataset's e_plot"). Checked against the full reachable ``de``
        range (:meth:`_de_tests`).  Convention: out-of-grid is an ERROR
        for a data-bearing dataset (unambiguously wrong, unlike the
        graded bias in 3 below) -- a ``ValueError`` here propagates out of
        ``FitSpec.__init__`` -- and a WARNING for a prediction-only
        dataset's ``E`` (no residual) or any dataset's ``e_plot`` (plot
        only, never a residual).  Needs no model evaluation (pure
        ``model.e_grid``/prior-support arithmetic), so it runs
        unconditionally, before check 3's own theta0 evaluation -- which
        CAN legitimately fail for unrelated reasons -- gets a chance to
        swallow anything."""
        g0, g1 = self.model.e_grid[0], self.model.e_grid[-1]
        de_lo_all = min(d for _, d in de_tests)
        de_hi_all = max(d for _, d in de_tests)
        checks = [(np.asarray(ds.e_plot, dtype=float), "e_plot", False)]
        if ds.E is not None:
            checks.insert(0, (np.asarray(ds.E, dtype=float), "query",
                              ds.Y is not None))
        for e_arr, what, hard in checks:
            q_lo = float(np.min(e_arr)) + de_lo_all
            q_hi = float(np.max(e_arr)) + de_hi_all
            if q_lo >= g0 and q_hi <= g1:
                continue
            msg = (
                f"dataset {label!r}: {what} energies span "
                f"[{q_lo:.4g}, {q_hi:.4g}] MeV but model.e_grid covers "
                f"only [{g0:.4g}, {g1:.4g}] MeV -- points outside the "
                "grid are silently CLAMPED to the edge value by "
                "np.interp (no NaN, no error), so their residuals/plot "
                "values would be wrong; widen model.e_grid.")
            if hard:
                raise ValueError(msg)
            # stacklevel=4: 1 = this helper, 2 = _check_e_grid_coverage,
            # 3 = FitSpec.__init__, 4 = the caller of FitSpec(...).
            warnings.warn(msg, stacklevel=4)

    def _check_sfactor_representable(self, ri, label, q_all, own_windows,
                                     theta_phys, ctx):
        """**2. S-factor representability**: for every
        dataset bound to an ``observable="sfactor"`` reaction, this
        computes ``log(sigma_grid) + sfactor_log_factor`` (the log of S
        itself) at the theta0 grid nodes within the dataset's smearing
        reach -- nodes within ``_EGRID_WIDEN_SIGMA * sigma`` of a query
        energy (``ds.e_plot`` union ``ds.E`` if data-bearing, over every
        reachable ``de``, :meth:`_de_tests`) inside that window's bound,
        or the bracketing nodes of each query energy when the dataset
        does not smear -- and raises ``ValueError`` naming the dataset,
        the offending node and the remedy once that SUM (not the bare
        factor alone) exceeds ``_LOG_DBL_MAX``, the plain double-precision
        overflow bound, with no tuned margin: S overflows on the grid
        itself there.  A sigma that has already underflowed to 0 on the
        grid gives S = 0 there (``log = -inf``) and is not checked.
        **Still only a theta0-only proxy, not a proof for every reachable
        theta**: an MCMC step elsewhere in parameter space can still raise
        sigma enough to push this SAME sum past the bound even though
        theta0 does not. ``calculate._prediction_curves`` carries the
        equivalent per-sample guard for the one place this can still be
        reached at a different theta (the posterior-chain ensemble).

        Raises; a non-representable S-factor is unambiguously wrong, like
        check 1's geometric extent, not a graded bias like check 3."""
        model = self.model
        nodes = model.e_grid
        # grid nodes within this dataset's smearing reach: the
        # nodes bracketing each query point (what the interpolant
        # uses at sigma_res=0), plus, per window, those within
        # _EGRID_WIDEN_SIGMA * sigma of a query point inside the
        # window's bound.
        reach = np.zeros(nodes.shape, dtype=bool)
        j = np.clip(np.searchsorted(nodes, q_all), 1, nodes.size - 1)
        reach[j - 1] = reach[j] = True
        reach |= _within_reach(
            lambda pad: np.any(np.abs(nodes[None, :] - q_all[:, None])
                               <= pad, axis=0),
            nodes, own_windows, nodes[0], nodes[-1])
        with np.errstate(divide="ignore", invalid="ignore"):
            sigma_grid = model._sigma_integrated(theta_phys, ri, ctx)
            log_s = (np.log(sigma_grid)
                     + model.sfactor_log_factor(ri, nodes))
        log_s = np.where(reach, log_s, -np.inf)
        k = int(np.argmax(log_s))
        worst, worst_e = float(log_s[k]), float(nodes[k])
        if worst > _LOG_DBL_MAX:
            raise ValueError(
                f"dataset {label!r}: the S-factor "
                "log(sigma_at_theta0) + ln(E) + 2*pi*eta_in is not "
                f"representable in double precision at grid node "
                f"E_cm={worst_e:.6g} MeV (log-space sum={worst:.4g} "
                f"> log(DBL_MAX)={_LOG_DBL_MAX:.4g}) -- raise the "
                "lower end of the dataset's energy range / "
                "model.e_grid; the S-factor is not representable "
                "this close to threshold.  (theta0-only proxy: "
                "the actual sigma at the offending energy is what "
                "overflows, not a bare kinematic factor.)")

    def _warn_sfactor_grid(self, label, grid_curve, q_all, own_windows):
        """Two WARN-ONLY diagnostics on an ``sfactor`` dataset's theta0 S
        grid curve: any non-finite node, and **4. grid adequacy**
        (``Delta_grid * |d ln(S)/dE|`` where the smearing kernel reaches)
        -- see the inline comments."""
        model = self.model
        g0, g1 = model.e_grid[0], model.e_grid[-1]
        # any non-finite node of the S grid curve, regardless of
        # check 2's reach: with limits=None every node enters the
        # convolution, so every smeared query point becomes
        # non-finite (check 3 maps a bare nan to "no difference").
        bad = ~np.isfinite(grid_curve)
        if np.any(bad):
            # stacklevel=4: 1 = this helper, 2 = _check_e_grid_coverage,
            # 3 = FitSpec.__init__, 4 = the caller of FitSpec(...).
            warnings.warn(
                f"dataset {label!r}: the S-factor grid curve is "
                "non-finite at grid node E_cm="
                f"{float(model.e_grid[np.argmax(bad)]):.6g} MeV at "
                "theta0 -- the smeared curve will be non-finite "
                "wherever the smearing integrates over that node.",
                stacklevel=4)

        # --- check 4 (grid-adequacy):
        # Delta_grid * |d ln(S)/dE| > _SFACTOR_VALIDITY_THRESHOLD
        # anywhere a declared window actually smears (own_windows
        # non-empty -- "the kernel carries weight"), using
        # grid_curve itself (the theta0 S the pipeline would
        # convolve), not a synthetic model -- WARN-ONLY: the
        # piecewise-linear grid interpolant is what's
        # under-resolving S(E) (e.g. a narrow resonance), not a
        # refusable schema error.  A grid segment with one or both
        # endpoints exactly 0.0 (sigma hard-underflowed on the
        # grid) cannot be graded by this metric (log(0) - log(0) =
        # nan; -inf would swamp every other segment) -- skipped
        # here.
        #
        # "the kernel carries weight" is NOT the same as "inside a
        # window's bare (lo, hi) bound" -- a window with
        # limits=None spans the WHOLE grid mathematically, but a
        # small sigma means the Gaussian's actual density is
        # negligible far from any query point.  in_support is
        # therefore built from THIS dataset's own query points
        # (q_all, already computed for check 2 above, over every
        # reachable de) padded by _EGRID_WIDEN_SIGMA * that
        # window's sigma -- the same "effective convolution reach"
        # padding :meth:`_check_smear_truncation` uses -- intersected with the
        # window's own bound.  Segment-vs-query-window OVERLAP
        # (not segment-MIDPOINT proximity): a coarse grid has wide
        # segments, so a query point can sit well inside a
        # segment whose midpoint is still farther than the pad
        # from it -- exactly the case this check exists to catch.
        if own_windows:
            seg_lo, seg_hi = model.e_grid[:-1], model.e_grid[1:]
            seg_mid = 0.5 * (seg_lo + seg_hi)
            delta = seg_hi - seg_lo
            with np.errstate(divide="ignore", invalid="ignore"):
                dlns = np.abs(
                    np.log(np.abs(grid_curve[1:]))
                    - np.log(np.abs(grid_curve[:-1]))) / delta
            metric = np.where(np.isfinite(dlns),
                              delta * dlns, 0.0)
            in_support = _within_reach(
                lambda pad: np.any((seg_hi[None, :] >= (q_all - pad)[:, None])
                                   & (seg_lo[None, :] <= (q_all + pad)[:, None]),
                                   axis=0),
                seg_mid, own_windows, g0, g1)
            metric = np.where(in_support, metric, 0.0)
            if metric.size and np.max(metric) > _SFACTOR_VALIDITY_THRESHOLD:
                k = int(np.argmax(metric))
                # stacklevel=4, as above.
                warnings.warn(
                    f"dataset {label!r}: model.e_grid spacing "
                    f"near E_cm={seg_mid[k]:.4g} MeV "
                    f"(Delta={delta[k]:.4g} MeV) times the local "
                    f"|d ln(S)/dE| there gives {metric[k]:.3g} "
                    f"> {_SFACTOR_VALIDITY_THRESHOLD:g} -- the "
                    "piecewise-linear interpolant underlying the "
                    "Gaussian convolution is too coarse to "
                    "represent S(E) there; refine model.e_grid "
                    "there if this dataset's smearing kernel "
                    "reaches into that region.", stacklevel=4)

    def _check_smear_truncation(self, ds, label, de_tests, grid_curve,
                                own_windows):
        """**3. Effect-based** (smearing truncation): for each data-bearing
        dataset (``ds.E is not None``), this evaluates the curve twice at
        the same query points -- once exactly as ``_apply_dataset``
        computes it (integration truncated at the window edge) and once
        with that window widened by ``_EGRID_WIDEN_SIGMA * sigma`` (that
        window's own sigma -- piecewise datasets pad each window by
        its own resolution) on each side and linearly extrapolated
        (effectively the untruncated convolution) -- and warns only if
        the two differ by more than
        ``_EGRID_DY_FRACTION`` of the data point's own ``DY`` (or, if
        ``DY`` is absent/zero, ``_EGRID_REL_FALLBACK`` relative to the
        curve's own value there). A fixed sigma-count margin cannot tell
        whether the discarded tail carries any strength: a grid edge that
        sits where the curve is ~0 truncates negligibly regardless of how
        many sigma short the padding nominally is. A non-finite ``truncated``/``widened``
        value trips this check unconditionally (rather than falling
        through ``diff = abs(widened - truncated) = nan``, which compares
        ``False`` against any threshold and would otherwise silently
        defeat this fallback at exactly the moment it is needed -- e.g.
        both evaluations overflowing to ``inf`` for an unrelated reason
        check 2 above did not happen to catch). Otherwise never raises --
        some truncation is genuinely negligible, and erroring would break
        configs that already tolerate it. Prediction-only datasets
        (``ds.E is None``) contribute no residual and are skipped by this
        sub-check (but not by check 2 above, nor by check 1)."""
        model = self.model
        g0, g1 = model.e_grid[0], model.e_grid[-1]

        # widen a window's bound (by _EGRID_WIDEN_SIGMA * THAT
        # window's OWN sigma -- piecewise datasets pad each
        # window by its own resolution, not a single dataset-wide
        # one) only where it actually sits on the model.e_grid edge
        # -- an *interior* window boundary (e.g. the two windows a
        # config uses to exclude one excluded/singular grid point,
        # or an interior piecewise sigma_res boundary)
        # must NOT be padded: doing so would push it past the
        # neighbouring window's own boundary and double-count the
        # deliberately excluded interior region, a spurious
        # "difference" that has nothing to do with e_grid coverage.
        wide_windows = []
        for limits, sigma in own_windows:
            pad = _EGRID_WIDEN_SIGMA * sigma
            lo, hi = _window_bounds(limits, g0, g1)
            wlo = lo - pad if np.isclose(lo, g0, atol=_WINDOW_ATOL) else lo
            whi = hi + pad if np.isclose(hi, g1, atol=_WINDOW_ATOL) else hi
            wide_windows.append(((wlo, whi), sigma))

        e_full = np.asarray(ds.E, dtype=float)
        if ds.DY is not None:
            dy = np.abs(np.asarray(ds.DY, dtype=float))
        else:
            dy = np.zeros_like(e_full)
        have_dy = dy > 0

        is_sfactor = self.model.reactions[ds.reaction].observable == "sfactor"
        for tag, de in de_tests:
            e_query = e_full + de
            if is_sfactor:
                truncated = ds.norm * _smear_sfactor_windows(
                    self.model, ds.reaction, grid_curve, e_query,
                    windows=own_windows, extrapolate=ds.smear_extrapolate)
                widened = ds.norm * _smear_sfactor_windows(
                    self.model, ds.reaction, grid_curve, e_query,
                    windows=wide_windows, extrapolate=True)
            else:
                truncated = ds.norm * _smear_windows(
                    self.model.e_grid, grid_curve, e_query,
                    windows=own_windows, extrapolate=ds.smear_extrapolate)
                widened = ds.norm * _smear_windows(
                    self.model.e_grid, grid_curve, e_query,
                    windows=wide_windows, extrapolate=True)
            # A real overflow (e.g. the Gamow factor exploding, or a
            # genuine near-degenerate pole with NONZERO coupling --
            # the -i*P term keeps the denominator off exact zero, so
            # a true divergence there means the model really is
            # predicting something unrepresentable) always shows up
            # as +-inf, never bare NaN: an indeterminate 0*inf/0*nan
            # form only arises when a level with EVERY width fixed at
            # 0 (legal -- decoupled by construction, e.g. AZURE2-import
            # placeholder scaffolding) sits exactly at one of the
            # query energies, where its own singular (1/0) level
            # matrix entry gets multiplied by that same zero coupling
            # on both sides -- the group's actual contribution
            # there is exactly zero, not unrepresentable, so treat a
            # bare NaN (with no accompanying +-inf) as "no difference"
            # rather than a trip, unlike a genuine +-inf overflow
            # below.
            #
            # NOTE: this rests on an undocumented invariant -- a
            # diverging amat entry is always paired with a nonzero
            # coupling unless the level is exactly all-zero-
            # coupled (in which case the group's contribution is truly
            # zero, per the comment above). MRMModel._group_amat masks the
            # singular 1/0 entry to 0.0, so this branch is defensive only.
            is_inf = np.isinf(truncated) | np.isinf(widened)
            is_nan_only = ((np.isnan(truncated) | np.isnan(widened))
                          & ~is_inf)
            # inf - inf (etc.) is legitimately nan here, and is
            # reported via `is_inf` below rather than `diff` --
            # silence the RuntimeWarning that subtraction would
            # otherwise raise, not the underlying condition.
            with np.errstate(invalid="ignore"):
                diff = np.abs(widened - truncated)
            diff = np.where(is_nan_only, 0.0, diff)

            thresh = np.empty_like(dy)
            thresh[have_dy] = _EGRID_DY_FRACTION * dy[have_dy]
            if not np.all(have_dy):
                mag = np.abs(truncated)
                thresh[~have_dy] = (_EGRID_REL_FALLBACK
                                    * np.maximum(mag[~have_dy], _MAG_FLOOR))

            trip = is_inf | (diff > thresh)
            if not np.any(trip):
                continue
            de_note = ("" if tag == "nominal" else
                      f" -- reached only via {label!r}.de's prior "
                      f"support ({tag}={de:.4g} MeV), not the nominal "
                      "grid/de=0 case")
            if np.any(is_inf):
                # a non-finite truncated/widened value is worse than
                # any graded bias below -- report it first, and don't
                # let `diff = abs(inf - inf) = nan` (which compares
                # False against any threshold) mask it.
                k = int(np.argmax(is_inf))
                e_k = float(e_query[k])
                warnings.warn(
                    f"dataset {label!r}: the smearing-truncation "
                    f"e_grid-coverage check itself produced a "
                    f"non-finite curve value at E={e_k:.4g} MeV "
                    f"(truncated={truncated[k]!r}, "
                    f"widened={widened[k]!r}){de_note} -- this masks "
                    "the truncation-vs-widened comparison entirely "
                    "(abs(inf - inf) = nan compares False against any "
                    "threshold); this is a distinct failure from a "
                    "graded truncation bias and needs separate "
                    "investigation (e.g. an S-factor overflow that "
                    "check 2 above did not catch).",
                    stacklevel=4)
                break
            k = int(np.argmax(diff - thresh))
            e_k = float(e_query[k])
            edge = (model.e_grid[0]
                   if e_k - model.e_grid[0] < model.e_grid[-1] - e_k
                   else model.e_grid[-1])
            margin_avail = abs(e_k - edge)
            basis = (f"{_EGRID_DY_FRACTION:.0%} of that point's DY"
                    if have_dy[k] else
                    f"a {_EGRID_REL_FALLBACK:g} relative change "
                    "(no/zero DY declared, so the DY-based "
                    "criterion falls back to a relative one)")
            warnings.warn(
                f"dataset {label!r}: truncating the Gaussian "
                f"convolution at model.e_grid (only {margin_avail:.3g}"
                f" MeV from the grid edge at the worst point, "
                f"E={e_k:.4g} MeV) changes the smeared curve there by "
                f"{diff[k]:.3g}, which exceeds {basis}{de_note} -- "
                "the grid edge is discarding non-negligible cross "
                "section; widen model.e_grid.",
                stacklevel=4)
            break  # one warning per dataset is enough

    def curve(self, theta, e_out, dataset=0):
        """Normalised, resolution-smeared model cross section at
        ``e_out`` for ``dataset`` (full theta; ``dataset`` accepts a
        position, a label, or a :class:`DataSet`).  Builds the physics
        context/raw curve for just this one dataset's reaction; a
        multi-dataset caller evaluating several datasets at one theta
        (``residuals``/``log_prob``) shares them instead -- see that
        method for the compute-once path this is not."""
        i = self._resolve_dataset(dataset)
        ds = self.datasets[i]
        theta_phys, ctx, raw_cache = self._eval_context_and_raw(
            theta, [ds.reaction])
        return self._apply_dataset(i, e_out, theta, theta_phys, ctx,
                                   raw_cache)

    def full(self, theta_free):
        """Scatter a free-parameter vector into a full theta vector."""
        theta = self.theta_full.copy()
        theta[self.FREE_IDX] = theta_free
        return theta

    def log_prior(self, theta_free):
        """The ``-inf`` cutoff at ``[LO, HI]`` (``_support``'s
        quantile-clipped bounds) means every declared prior is sampled as
        *truncated* at that support, not exactly the declared
        distribution -- negligible for the default clip (+/-5.998 sigma
        for a ``normal``) but real; see ``_support``'s docstring."""
        if np.any(theta_free < self.LO) or np.any(theta_free > self.HI):
            return -np.inf
        z = ((theta_free[self._norm_shaped_idx] - self._norm_shaped_loc)
             / self._norm_shaped_scale)
        total = (-0.5 * z * z - self._norm_shaped_logscale
                - self._half_log_2pi).sum()
        total += sum(p.logpdf(theta_free[i]) for i, p in self._generic_shaped)
        return total

    def _dataset_curves(self, theta_free):
        """``(theta, {i: curve})`` -- the applied (norm/de/smeared) model
        curve at every data-bearing dataset's own ``E`` points, keyed by
        dataset index, in ``self.datasets`` order.  Shares one
        :meth:`~mrmpy.model.MRMModel.eval_context` and one raw curve per
        DISTINCT referenced reaction across every dataset at this theta
        (the compute-once guarantee) -- never
        rebuilt per dataset.  Shared by :meth:`residuals`,
        :meth:`log_prob` and :meth:`pointwise_loglik` so every likelihood
        (gaussian or poisson) reuses exactly one model evaluation per
        theta."""
        theta = self.full(theta_free)
        idx = self._data_idx
        if not idx:
            return theta, {}
        theta_phys, ctx, raw_cache = self._eval_context_and_raw(
            theta, self._data_reactions)
        curves = {i: self._apply_dataset(i, self.datasets[i].E, theta,
                                         theta_phys, ctx, raw_cache)
                 for i in idx}
        return theta, curves

    def residuals(self, theta_free):
        """Concatenated ``(Y - model)/DY`` over every ``likelihood=
        "gaussian"`` data-bearing dataset (prediction-only datasets, and
        any ``likelihood="poisson"`` dataset, see :meth:`log_prob`
        -- contribute no residuals), in ``self.datasets`` order."""
        _, curves = self._dataset_curves(theta_free)
        return self._gauss_resid(curves)

    def _gauss_resid(self, curves):
        """Concatenated ``(Y - model)/DY`` over the ``"gaussian"`` datasets
        in ``curves`` (empty array if there are none)."""
        parts = [(self.datasets[i].Y - m) / self.datasets[i].DY
                 for i, m in curves.items()
                 if self.datasets[i].likelihood == "gaussian"]
        if not parts:
            return np.zeros(0)
        return np.concatenate(parts)

    def _poisson_loglik(self, curves):
        """``sum_i [N_i ln(w_i m_i) - w_i m_i]`` over every
        ``likelihood="poisson"`` dataset in ``curves`` (``m_i`` = that
        dataset's applied model curve) -- drops the ``-ln N_i!`` constant
        (theta-independent, like ``log_prob``'s dropped Gaussian
        normalisation; see :meth:`pointwise_loglik` for the version that
        keeps it, for WAIC/evidence use).  Edge cases:
        ``m_i < 0`` or (``m_i == 0`` and ``N_i > 0``) is undefined for a
        Poisson rate -- returns ``-inf`` for the WHOLE sum; ``m_i == 0``
        and ``N_i == 0`` contributes exactly ``0``."""
        total = 0.0
        for i, m in curves.items():
            ds = self.datasets[i]
            if ds.likelihood != "poisson":
                continue
            N, w = ds.N, ds.w
            bad, zero_zero = _poisson_masks(m, N)
            if np.any(bad):
                return -np.inf
            term = np.where(zero_zero, 0.0, _poisson_term(m, N, w))
            total += float(np.sum(term))
        return total

    def log_prob(self, theta_free):
        """A ``"gaussian"`` dataset assumes independent normal
        errors with exactly-known ``DY`` per point (dropping the
        ``-sum(ln DY) - (n/2)*ln(2*pi)`` normalisation constant, harmless
        for MCMC sampling since it does not depend on ``theta``); a
        ``"poisson"`` dataset (:class:`DataSet`'s ``likelihood`` option)
        uses ``sum_i [N_i ln(w_i m_i) - w_i m_i]`` instead, also dropping
        its theta-independent ``-ln N_i!`` term -- see :meth:`_poisson_loglik`
        for the edge cases.  Neither constant is included, so this is NOT a
        normalised log-likelihood -- :meth:`pointwise_loglik`
        recomputes both properly for Bayes-factor/WAIC arithmetic.  There is
        still no way to represent correlated
        systematics across datasets -- a shared normalisation uncertainty
        between two experiments of the same reaction, for instance, can
        only be represented today through independent per-dataset
        ``norm`` priors, which by construction cannot correlate them. See
        also ``log_prior``'s note (a truncated, not exact, prior) and
        ``docs/ARCHITECTURE.md``'s "Evaluation flow" section."""
        lp = self.log_prior(theta_free)
        if not np.isfinite(lp):
            return -np.inf
        _, curves = self._dataset_curves(theta_free)
        resid = self._gauss_resid(curves)
        gauss_term = -0.5 * np.sum(resid ** 2) if resid.size else 0.0
        poisson_term = self._poisson_loglik(curves)
        if not np.isfinite(poisson_term):
            return -np.inf
        return lp + gauss_term + poisson_term

    def pointwise_loglik(self, theta_free):
        """Per-point log-likelihood, concatenated over every data-bearing
        dataset in ``self.datasets`` order -- unlike :meth:`log_prob`,
        this INCLUDES every theta-independent normalisation constant
        dropped there (the full normal logpdf for a ``"gaussian"``
        dataset; ``+ (- ln N_i!)``, via ``scipy.special.gammaln``, for a
        ``"poisson"`` one), for WAIC/evidence use."""
        _, curves = self._dataset_curves(theta_free)
        parts = []
        for i, m in curves.items():
            ds = self.datasets[i]
            if ds.likelihood == "gaussian":
                parts.append(-0.5 * ((ds.Y - m) / ds.DY) ** 2
                             - np.log(ds.DY) - 0.5 * np.log(2 * np.pi))
            else:
                N, w = ds.N, ds.w
                bad, zero_zero = _poisson_masks(m, N)
                term = _poisson_term(m, N, w) - gammaln(N + 1.0)
                term = np.where(zero_zero, -gammaln(N + 1.0), term)
                term = np.where(bad, -np.inf, term)
                parts.append(term)
        if not parts:
            return np.zeros(0)
        return np.concatenate(parts)
