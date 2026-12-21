"""``mrmpy calculate`` -- AZURE2-style "segments without data" as a
posterior ensemble.

A ``predictions:`` YAML segment (:class:`~mrmpy.spec.PredictionSpec`,
parsed by :func:`mrmpy.config.load_config`) is a self-contained
entrance/exit/observable/energy-range physics curve with no measured
data and no normalisation -- AZURE2's "Extrapolate Without Data", bare by
default, optionally convolved with its own ``sigma_res`` (independent of
every other segment, mirroring how a :class:`~mrmpy.spec.DataSet` already
carries its own resolution).  This module evaluates one or more such
segments over the *full posterior chain* of a previous :func:`mrmpy.fit.
run_fit` run, producing an ensemble of curves (not a single best-fit
curve) and writes them to an HDF5 file (:func:`write_ensemble_h5`).

**No new physics.**  A segment's ``reaction`` (a standalone
:class:`~mrmpy.channels.Reaction`, not yet a member of any model) is
appended to a calc-time model's ``reactions`` list, and the segment is
represented as a prediction-only :class:`~mrmpy.spec.DataSet`
(:meth:`~mrmpy.spec.PredictionSpec.as_dataset`) dropped into a calc-time
:class:`~mrmpy.spec.FitSpec` alongside (but not evaluated together with)
the fit's own datasets -- so :meth:`FitSpec.curve` (bare or smeared,
``norm=1``) is reused verbatim for the per-sample physics, exactly the
angle-free evaluation flow ``mrmpy fit`` already uses for its own
posterior bands.

**Grid reuse vs rebuild (the whole point of doing this in the modelling
layer, not from scratch):** a selected segment whose (smear-padded)
energy extent lies inside the fit's own ``model.e_grid`` reuses that
same grid for the calc-time model -- a *new* :class:`~mrmpy.model.
MRMModel` instance (not object-identical to ``spec.model``, since it
needs the segment's reaction appended), but built on an identical grid,
which is a straight on-disk Coulomb-table **cache hit** (seconds, not
the ~1-2 minute cold ``mpmath`` build) for every pair the fit's levels
already use -- see :func:`_build_calc_spec`'s docstring for why (the
cache key is per-pair, keyed by kinematics + grid, and does not depend on
``reactions`` at all).  A segment reaching beyond ``e_grid`` (or
``--exact``) rebuilds on a covering grid that keeps the whole fit grid
and adds only what the segment needs -- itself cached for next time.

**Order of operations for an ``angle_integrated`` S-factor segment.**
For ``sigma_res == 0``, S is built from the unsmeared cross section on the
model grid (:meth:`~mrmpy.model.MRMModel.sfactor_grid`, ``S = exp(log sigma
+ sfactor_log_factor)`` in log space) and interpolated.  For
``sigma_res > 0``, ``sigma(E)`` is smeared first and then multiplied by
``E * exp(2*pi*eta_in(E))`` at the evaluation energy (AZURE2 Manual Eq. 5),
computed via per-point log-shift-stabilised Gaussian convolution
(:func:`~mrmpy.smear.smear_sfactor_log`) so deep sub-barrier energies never
underflow or overflow.  A sigma that has already underflowed to 0 on the
grid gives S = 0 there.  A non-finite S (e.g. S overflowing on the grid, or
0*inf at a zero-width level) is refused rather than silently emitted:
:func:`_prediction_curves` raises a descriptive ``ValueError`` naming the
segment and offending energy before any such value reaches an
``np.percentile`` quantile row or the HDF5 output.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass, replace
from datetime import datetime, timezone

import numpy as np

from . import fit as _fit
from .config import load_config
from .model import MRMModel
from .spec import _EGRID_WIDEN_SIGMA, FitSpec

#: process-lifetime calc-spec cache, keyed the same way as
#: ``fit._SPEC_CACHE`` (registered by the parent process before the
#: Pool starts; workers -- fork or spawn -- reuse it).  Unlike
#: ``fit._get_spec``, there is no config-path fallback: a calc spec
#: also depends on which segments were selected and ``--exact``, which
#: a worker cannot reconstruct from a bare path -- see :func:`_get_calc`.
_CALC_CACHE = {}


@dataclass
class _CalcHandle:
    """One run's calc-time spec + the selected segments (with
    ``reaction_index``/``ds_index`` already filled in), registered in
    :data:`_CALC_CACHE` for :func:`_prediction_curves` workers."""

    calc_spec: FitSpec
    segments: list


def _get_calc(key):
    handle = _CALC_CACHE.get(key)
    if handle is None:
        raise RuntimeError(
            "a pool worker cannot rebuild an in-memory calc spec (there "
            "is no config-path fallback here, unlike fit._get_spec) -- "
            "run `mrmpy calculate` under the default 'fork' "
            "multiprocessing start method")
    return handle


def _dedupe_grid(points, decimals: int) -> np.ndarray:
    """Round ``points`` to ``decimals`` (the case's own
    ``model.e_grid_decimals``, see ``FitSpec.e_grid_decimals``) and drop
    near-duplicates, sorted ascending.

    ``np.unique`` on the rounded values alone already collapses most
    collisions, but two floats that *should* round to the same value can
    still differ in their last bit or two after rounding (ordinary binary
    floating-point representation noise, not a rounding-precision issue),
    so a plain ``np.unique`` is not itself airtight; the explicit
    tolerance pass below is the second line of defense,
    catching anything within half a rounding unit of its neighbour
    regardless of the reason two nearby points survived rounding as
    distinct floats.  Without it, an arbitrary covering-grid point (e.g.
    ``lo = seg.e_cm.min() - 6 * sigma_res``) landing a few ULPs from an
    existing fit-grid node produces a near-degenerate linear-interpolant
    grid interval instead of one clean shared node.
    """
    e = np.unique(np.round(np.asarray(points, dtype=float), decimals))
    keep = np.concatenate([[True], np.diff(e) > 0.5 * 10.0 ** -decimals])
    return e[keep]


# ---------------------------------------------------------------------------
# the calc-time spec/model (reuse-vs-rebuild)
# ---------------------------------------------------------------------------
def _build_calc_spec(spec: FitSpec, selected: list, exact: bool):
    """Build the calc-time :class:`FitSpec` for ``selected``
    :class:`~mrmpy.spec.PredictionSpec` segments.

    Returns ``(calc_spec, segments)``: ``segments`` are per-call
    ``dataclasses.replace`` copies of ``selected``, each with
    ``reaction_index``/``ds_index`` filled in to its position in
    ``calc_spec``'s ``model.reactions``/``datasets`` (both appended after
    everything ``spec`` already declares).  ``selected`` (and, more
    broadly, ``spec.predictions``, which ``selected`` is drawn from) is
    never mutated -- a second ``run_calculate`` call on the same
    in-memory ``FitSpec`` must see fresh, unset segments, not stale
    indices from a previous call.  ``FREE`` is unchanged from
    ``spec.FREE``: every appended dataset's ``norm``/``de`` is fixed
    (``as_dataset()``), so it contributes nothing to the free-parameter
    vector -- a chain row for ``spec`` feeds ``calc_spec.full(x)``
    directly, no remapping needed.

    Reuse vs rebuild: every selected segment's smear-padded c.m. extent
    (``+/- _EGRID_WIDEN_SIGMA * sigma_res``, 0 when bare) is compared,
    as one batch, against ``spec.model.e_grid``.

    - **In range and not** ``exact``: the calc-time model is built on
      the *same* ``e_grid`` array as ``spec.model`` -- a fresh
      :class:`~mrmpy.model.MRMModel` (needed to carry the extra
      reaction(s)), but a cache hit for every pair the fit's levels
      already use.  Why: ``ChannelTables``' on-disk cache key
      (``channels.py:_tables_cache_key``) hashes pair kinematics + the
      ``e_grid``/``b_grid`` arrays only -- **not** the model's
      ``reactions`` list -- and each pair's set of partial waves
      (``ls_by_pair``) is likewise derived solely from the *levels'*
      channels, never from ``reactions``.  So appending a reaction
      whose entrance/exit pair(s) the levels already couple to changes
      no pair's cache key at all: every such pair's table load is a
      disk cache hit, unchanged by the extra reaction.  (A segment
      naming a pair the fit's levels never touch -- rare, since a
      prediction normally re-targets an existing entrance/exit -- would
      need that one pair's table built fresh, with the default
      ``l=0``-only partial wave; still just that pair, not a rebuild of
      everything.)
    - **Out of range, or** ``exact``: rebuild on a covering grid that
      keeps every point of ``spec.model.e_grid`` (so the fit's own
      datasets, carried along unevaluated here, still see identical
      physics) and adds, per out-of-range segment, a fine grid over its
      padded extent (spacing = the segment's own declared ``step`` if
      nonzero, else the fit grid's own spacing) plus the segment's exact
      query points themselves (so ``--exact`` evaluates AT those points,
      not merely interpolated between them).  This is itself cached on
      disk for next time -- "first extrapolating calculate is slow,
      then fast", exactly like a first ``mrmpy fit``.
    """
    g = spec.model.e_grid
    pads = [_EGRID_WIDEN_SIGMA * seg.sigma_res_max for seg in selected]
    los = [float(seg.e_cm.min()) - pad for seg, pad in zip(selected, pads)]
    his = [float(seg.e_cm.max()) + pad for seg, pad in zip(selected, pads)]
    in_range = all(lo >= g[0] and hi <= g[-1] for lo, hi in zip(los, his))

    # the fit model's own reactions, in their existing order -- read from
    # the model itself (always authoritative), not model_build's copy, so
    # this works even if a caller built the FitSpec by hand with a
    # model_build missing/stale 'reactions' entry
    base_reactions = list(spec.model.reactions)
    ext_reactions = base_reactions + [seg.reaction for seg in selected]
    # 'e_grid_decimals' rides on model_build for FitSpec.e_grid_decimals
    # (used just below) but is not a MRMModel constructor kwarg -- exclude
    # it here alongside 'reactions' (which is passed explicitly instead).
    build_kwargs = {k: v for k, v in spec.model_build.items()
                   if k not in ("reactions", "e_grid_decimals")}

    if in_range and not exact:
        e_grid = g
    else:
        # the fit grid's TYPICAL spacing, not its minimum -- a case often
        # locally refines one narrow window (e.g. a sub-keV resonance) to a
        # step orders of magnitude finer than the rest of the grid; using that as
        # the fallback step over an entire out-of-range extrapolation would multiply
        # a mpmath table build from seconds to many minutes for no
        # fidelity gain, so fall back to the median spacing instead.
        base_step = float(np.median(np.diff(g)))
        parts = [g]
        for seg, lo, hi in zip(selected, los, his):
            step = seg.step if seg.step > 0 else base_step
            n = max(2, int(round((hi - lo) / step)) + 1)
            parts.append(lo + step * np.arange(n))
            parts.append(seg.e_cm)  # the segment's own exact query points
        # round to the case's own e_grid_decimals, not a hardcoded
        # literal, so a covering point can't survive np.unique ~1e-9 away
        # from an existing fit-grid node (a near-degenerate linear
        # interpolant + an unnecessarily large mpmath table build).
        e_grid = _dedupe_grid(np.concatenate(parts), spec.e_grid_decimals)

    calc_model = MRMModel(e_grid=e_grid, reactions=ext_reactions,
                          **build_kwargs)

    base_len = len(base_reactions)
    datasets = list(spec.datasets)
    segments = []
    for i, seg in enumerate(selected):
        seg_i = replace(seg, reaction_index=base_len + i,
                       ds_index=len(datasets))
        datasets.append(seg_i.as_dataset())
        segments.append(seg_i)

    calc_spec = FitSpec(name=spec.name, model=calc_model, priors=spec.priors,
                        datasets=datasets, config_path=spec.config_path,
                        tag=spec.tag, model_build=dict(spec.model_build,
                                                       reactions=ext_reactions))
    return calc_spec, segments


# ---------------------------------------------------------------------------
# chain loading (mirrors fit._load_run's validation/retention)
# ---------------------------------------------------------------------------
def _load_chain(spec: FitSpec, chain_path, *, thin=None, max_samples=None,
                seed=None) -> dict:
    """Open ``chain_path`` (an emcee ``HDFBackend``), validate it against
    ``spec.FREE`` (same message as ``fit._load_run``), apply the standard
    tau-based burn/thin (``fit._retain``), then optionally subsample the
    retained flat samples with ``thin``/``max_samples`` (mutually
    exclusive -- the caller/CLI enforces this; ``seed`` makes a
    ``max_samples`` subsample reproducible).  Returns the same dict shape
    as ``fit._retain``.
    """
    if not os.path.exists(chain_path):
        raise FileNotFoundError(f"no chain at {chain_path}")
    run = _fit._retain_from_chain(spec, chain_path)

    flat = run["flat"]
    retained = int(flat.shape[0])
    if thin is not None and max_samples is not None:
        raise ValueError("give at most one of --thin/--max-samples")
    if thin is not None and thin < 1:
        raise ValueError(f"--thin must be >= 1 (got {thin})")
    if max_samples is not None and max_samples < 1:
        raise ValueError(f"--max-samples must be >= 1 (got {max_samples})")
    if thin:
        flat = flat[::thin]
    elif max_samples is not None and flat.shape[0] > max_samples:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(flat.shape[0], size=max_samples,
                                 replace=False))
        flat = flat[idx]
    #: ``retained`` is the tau-burn/thin retained count before any
    #: --thin/--max-samples subsampling; ``flat.shape[0]`` is the final
    #: number of samples evaluated.
    run = dict(run, flat=flat, retained=retained)
    return run


# ---------------------------------------------------------------------------
# per-sample ensemble worker (reuses FitSpec.curve)
# ---------------------------------------------------------------------------
def _obs_keys(seg) -> tuple:
    """The observable key(s) one segment emits: both ``sigma`` and
    ``sfactor`` for ``angle_integrated`` (one calculation, two outputs),
    or just ``hoes``."""
    return ("hoes",) if seg.observable == "hoes" else ("sigma", "sfactor")


def _segment_layout(selected) -> list:
    """``[(label, obs_key, lo, hi), ...]`` slicing the flat per-sample
    vector :func:`_prediction_curves` returns back into per-segment,
    per-observable ``(nE,)`` chunks -- same order as that function
    concatenates them in."""
    layout, pos = [], 0
    for seg in selected:
        n = len(seg.e_cm)
        for okey in _obs_keys(seg):
            layout.append((seg.label, okey, pos, pos + n))
            pos += n
    return layout


def _prediction_curves(key, x) -> np.ndarray:
    """Pool worker: one retained (free-parameter) sample -> the
    concatenated per-segment ensemble curve(s).  For each
    selected segment, ``FitSpec.curve`` gives the bare-or-smeared,
    unnormalised (``norm=1``) curve on the segment's own energy grid --
    exactly ``_apply_dataset``'s angle-contraction/smear/S-factor layer,
    the same one ``mrmpy fit`` uses for its posterior bands.  For
    ``angle_integrated`` the S-factor uses :meth:`~mrmpy.spec.FitSpec.sfactor_curve`
    (smearing ``sigma(E)`` first and multiplying by ``E exp(2 pi eta(E))``
    at the evaluation energy via log-shift stabilisation when
    ``sigma_res > 0``, AZURE2 Manual Eq. 5, or interpolating unsmeared S
    when ``sigma_res == 0``) -- the same order the fit's own ``sfactor``
    datasets use.  All segments share one
    ``eval_context``/raw curve per reaction per sample, as in
    ``FitSpec._dataset_curves``.

    The per-sample S result is checked directly: any non-finite entry
    (e.g. S overflowing on the grid, or 0*inf at a zero-width level)
    raises rather than writing `inf`/`NaN` into the posterior ensemble,
    which one bad sample would otherwise poison via ``np.percentile``."""
    handle = _get_calc(key)
    cs = handle.calc_spec
    theta = cs.full(x)
    # one eval_context + one raw curve per distinct segment reaction,
    # shared across segments exactly as FitSpec._dataset_curves does
    theta_phys, ctx, raw_cache = cs._eval_context_and_raw(
        theta, sorted({seg.reaction_index for seg in handle.segments}))
    out = []
    for seg in handle.segments:
        i = seg.ds_index
        y = cs._apply_dataset(i, seg.e_cm, theta, theta_phys, ctx, raw_cache)
        out.append(y)
        if seg.observable == "angle_integrated":
            # S via FitSpec.sfactor_curve (smear sigma first then
            # multiply by E exp(2 pi eta) in log space when sigma_res > 0)
            try:
                sfactor = cs.sfactor_curve(
                    theta, seg.e_cm + cs.datasets[i].de, i,
                    raw_cache=raw_cache)
            except ValueError as exc:
                raise ValueError(
                    f"segment {seg.label!r}: {exc} -- a posterior "
                    "ensemble/HDF5 must never carry an inf/NaN; if this is "
                    "close to threshold, raise the lower end of this "
                    "segment's energy range.") from exc
            out.append(sfactor)
    return np.concatenate(out)


_QPCT = (2.5, 16.0, 50.0, 84.0, 97.5)
_QNAMES = tuple(f"q{p:g}" for p in _QPCT)


def _summarize(arr: np.ndarray, central: str):
    """Per-energy-point central estimate + the 2.5/16/50/84/97.5
    percentiles of an ``(n_samples, nE)`` ensemble."""
    q = np.percentile(arr, _QPCT, axis=0)
    cen = _fit._marginal_modes(arr) if central == "mode" else q[2]
    return cen, q


# ---------------------------------------------------------------------------
# HDF5 writer
# ---------------------------------------------------------------------------
def write_ensemble_h5(path, *, spec: FitSpec, calc_model: MRMModel,
                      segments: list, ensembles: dict, central: str,
                      chain_path, n_samples: int, retained: int,
                      frame: str, force: bool = False) -> str:
    """Write the per-segment posterior ensemble(s) to ``path``: root attrs, then one
    ``/predictions/<label>/`` group per segment holding ``energy``/
    ``energy_cm``/``energy_excitation``, the
    raw ``(n_samples, nE)`` ensemble array(s) (``sigma``+``sfactor`` for
    ``angle_integrated``, ``hoes`` otherwise) with their
    ``<obs>_central``/``<obs>_q...`` summaries, and group attrs.  Refuses
    to silently overwrite an existing file unless ``force``.
    """
    import h5py

    from . import __version__ as _version

    if os.path.exists(path) and not force:
        raise FileExistsError(f"{path} exists (use --force to overwrite)")

    with h5py.File(path, "w") as f:
        f.attrs["mrmpy_version"] = _version
        f.attrs["config_name"] = spec.name
        f.attrs["config_path"] = spec.config_path or ""
        f.attrs["chain_path"] = os.path.abspath(chain_path)
        f.attrs["n_samples"] = int(n_samples)
        f.attrs["retained"] = int(retained)
        f.attrs["central"] = central
        f.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
        f.attrs["frame_primary"] = frame

        root = f.create_group("predictions")
        for seg in segments:
            g = root.create_group(seg.label)
            e_cm = np.asarray(seg.e_cm, dtype=float)
            e_x = e_cm + calc_model.excitation_shift
            g.create_dataset("energy_cm", data=e_cm)
            g.create_dataset("energy_excitation", data=e_x)
            g.create_dataset("energy", data=e_x if frame == "excitation"
                             else e_cm)

            for okey, arr in ensembles[seg.label].items():
                g.create_dataset(okey, data=arr)
                cen, q = _summarize(arr, central)
                g.create_dataset(f"{okey}_central", data=cen)
                for name, row in zip(_QNAMES, q):
                    g.create_dataset(f"{okey}_{name}", data=row)

            g.attrs["reaction_label"] = seg.reaction.label
            g.attrs["observable"] = seg.observable
            g.attrs["entrance"] = seg.reaction.entrance.name or ""
            g.attrs["exit"] = seg.reaction.exit.name or ""
            if seg.observable == "hoes":
                g.attrs["binding_energy"] = seg.reaction.binding_energy
            # sigma_res: the representative (max, for a piecewise segment)
            # resolution as a plain scalar attr; sigma_res_windows carries the full
            # per-window detail machine-readably, an empty (0, 3) float
            # array when sigma_res is the ordinary scalar, else the
            # (n_windows, 3) array of (lo, hi, sigma) triples -- mirrors
            # smear_limits's own convention below.
            g.attrs["sigma_res"] = seg.sigma_res_max
            g.attrs["sigma_res_windows"] = (
                np.empty((0, 3), dtype=float) if seg.sigma_res_windows is None
                else np.asarray(seg.sigma_res_windows,
                               dtype=float).reshape(-1, 3))
            # machine-readable, not a repr string: an empty (0, 2) float
            # array when there are no declared windows (the full-grid
            # default), else the (n_windows, 2) array of (lo, hi) bounds
            g.attrs["smear_limits"] = (
                np.empty((0, 2), dtype=float) if seg.smear_limits is None
                else np.asarray(seg.smear_limits, dtype=float).reshape(-1, 2))
            g.attrs["units"] = ("hoes: arb. units" if seg.observable == "hoes"
                                else "sigma: barn; sfactor: MeV b")
    return path


# ---------------------------------------------------------------------------
# orchestrator
# ---------------------------------------------------------------------------
def run_calculate(config, *, chain, segments=None, all_segments=False,
                  out=None, force=False, procs=None, thin=None,
                  max_samples=None, seed=None, central="median", frame="cm",
                  exact=False) -> dict:
    """Evaluate one or more ``predictions:`` segments over the full
    posterior chain of a previous ``mrmpy fit`` run and write the
    resulting ensemble(s) to HDF5.

    ``config`` is a YAML path or an already-built :class:`FitSpec`;
    ``chain`` is the path to the emcee ``HDFBackend`` chain file.
    ``segments``/``all_segments`` select which declared ``predictions:``
    labels to evaluate (exactly one of the two must pick at least one
    segment); ``out`` defaults to ``<config-basename>_predictions.h5`` in
    the current directory; ``force`` allows overwriting it.  ``thin``/
    ``max_samples``/``seed`` subsample the retained posterior (default:
    the full tau-retained set).  ``central`` (``"median"``/``"mode"``)
    and ``frame`` (``"cm"``/``"excitation"``) are as in ``mrmpy fit``.
    ``exact`` forces a covering-grid rebuild even for an in-range segment
    (see :func:`_build_calc_spec`).

    Returns a summary dict (``{name, out, segments, n_samples, retained,
    central, frame}``).
    """
    spec = config if isinstance(config, FitSpec) else load_config(config)
    out_path = out or f"{spec.tag}_predictions.h5"
    if os.path.exists(out_path) and not force:
        raise FileExistsError(f"{out_path} exists (use --force to overwrite)")
    key = _fit.register_spec(spec)

    available = {p.label: p for p in spec.predictions}
    if not available:
        raise ValueError(
            f"{spec.name}: no 'predictions:' segments declared in this "
            "config -- nothing for `mrmpy calculate` to compute")
    if all_segments:
        selected_labels = list(available)
    elif segments:
        unknown = [s for s in segments if s not in available]
        if unknown:
            raise ValueError(
                f"unknown prediction segment(s) {unknown}; available "
                f"predictions: {sorted(available)}")
        selected_labels = list(dict.fromkeys(segments))  # de-dup, keep order
    else:
        raise ValueError(
            "give --segment LABEL (one or more) or --all; available "
            f"predictions: {sorted(available)}")

    selected = [available[label] for label in selected_labels]
    calc_spec, calc_segments = _build_calc_spec(spec, selected, exact)

    run = _load_chain(calc_spec, chain, thin=thin, max_samples=max_samples,
                      seed=seed)
    flat = run["flat"]
    n_samples = int(flat.shape[0])
    retained = run["retained"]

    _CALC_CACHE[key] = _CalcHandle(calc_spec, calc_segments)
    with _fit._pool(procs) as pool:
        curves_all = np.array(pool.map(
            functools.partial(_prediction_curves, key), flat))

    layout = _segment_layout(calc_segments)
    ensembles: dict = {}
    for label, okey, lo, hi in layout:
        ensembles.setdefault(label, {})[okey] = curves_all[:, lo:hi]

    write_ensemble_h5(out_path, spec=spec, calc_model=calc_spec.model,
                      segments=calc_segments, ensembles=ensembles,
                      central=central, chain_path=chain,
                      n_samples=n_samples, retained=retained, frame=frame,
                      force=force)

    print(f"  {spec.name}: wrote {len(selected)} prediction segment(s) "
          f"({n_samples} posterior samples, {retained} tau-retained) to "
          f"{out_path}", flush=True)
    return dict(name=spec.name, out=out_path, segments=selected_labels,
               n_samples=n_samples, retained=retained, central=central,
               frame=frame)
