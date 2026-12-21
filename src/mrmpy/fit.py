"""The fit pipeline: zero -> posterior for one YAML config / FitSpec.

:func:`run_fit` runs the three stages (optimize, sample, plot) and writes
every output into one directory:

1. **optimize** -- a bounded least-squares (TRF) fit from the declared
   initial values gives the chi-square minimum as the frequentist
   reference.  ``init="trf"`` centres the walker ball on that minimum;
   ``init="de"`` prepends a differential-evolution global search over
   the prior box (recommended for a new reaction without hand-tuned
   starting values).  TRF's Jacobian is a single-process finite-difference
   (one likelihood call per parameter per iteration, so it scales poorly
   past ~O(100) free parameters); ``skip_trf=True`` skips this stage
   entirely (``chi2_trf`` stays ``None``) and goes straight to sampling --
   incompatible with ``init="trf"`` since there is then no TRF minimum to
   centre on.
2. **sample** -- emcee with a multiprocessing pool and an HDF5 backend
   (``chain_<tag>_prod.h5``), advanced with ``thin_by`` until the
   convergence criterion is met: tau * tau_factor (default 10) < stored
   iterations and tau stable to 1% between checks.
3. **plots + tables** -- corner plot, a text table of every sampled
   parameter's posterior (central estimate + 95% credible interval),
   and the posterior cross-section band with its pointwise quantiles.

Outputs land in ``outdir`` (default: a fresh ``<tag>_<n>`` directory
under the current directory, so successive runs never overwrite each
other): ``figures/<tag>_corner.png``, ``figures/<tag>_ensemble.png``,
``chain_<tag>_prod.h5``, ``params_<tag>.dat``, ``quantiles_<tag>.dat``,
``results.json`` with all timings and convergence diagnostics, and a copy
of the input config and its dataset data file(s) (skipped for
``plot_only``), so the run directory is self-describing and re-runnable
even after the source config is later edited.

Sampler settings resolve in three layers: built-in defaults, then the
config's ``fit:`` section, then explicit ``run_fit`` keyword arguments
(the CLI flags).  emcee, corner, matplotlib and h5py are imported lazily
to keep ``import mrmpy`` fast.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import json
import multiprocessing
import os
import shutil
import time
import warnings
from types import SimpleNamespace

import numpy as np
from scipy import optimize

from .channels import default_cache_dir
from .config import load_config, resolve_fit_options
from .normalize import (_announce_coulomb_term, _print_coulomb_report,
                        coulomb_term_check)
from .spec import FitSpec, sanitize_label

#: scipy >= 1.16 can spread least_squares' finite-difference Jacobian over
#: a process pool (``workers=``); older scipy -- and any Python < 3.11,
#: which cannot install scipy 1.16 at all -- runs that Jacobian serially.
#: This package supports Python >= 3.9, so the parallel path is detected,
#: never required.
_LSQ_HAS_WORKERS = "workers" in inspect.signature(
    optimize.least_squares).parameters

#: differential-evolution global search (scipy's ``popsize`` is a
#: multiplier on the number of parameters), full and ``quick`` runs.
_DE_POPSIZE = 16
_DE_MAXITER = 100
_DE_TOL = 1e-6
#: ``quick`` smoke-test overrides: stored-step cap, thinning, the
#: convergence-check cadence and the DE iteration cap.
_QUICK = dict(max_steps=100, thin_by=1, check_every=20, de_maxiter=10)
#: the convergence check runs every this many stored steps (full runs).
_CHECK_EVERY = 100
#: emcee convergence: the autocorrelation-time estimate must be stable to
#: this relative change (1%) between checks.
_CONVERGENCE_DTAU = 0.01
#: walker starting positions are clipped this far (MeV or the parameter's
#: own units) inside the prior support, keeping every walker at finite
#: prior density.
_P0_EDGE = 1e-9
#: default number of walkers is this multiple of the dimension.
_MIN_WALKERS_PER_DIM = 4
#: scipy's default ``max_nfev`` of the TRF polish is this times ``n_x``
#: (it caps trial steps only); each iteration also costs ``n_x`` Jacobian
#: calls, so the worst-case likelihood-call count is this times
#: ``n_x * (n_x + 1)``.
_TRF_NFEV_FACTOR = 100
#: the TRF ETA is printed in seconds below this many seconds, in minutes
#: below ``_ETA_HOURS_ABOVE`` seconds (90 min), and in hours above that.
_ETA_MINUTES_ABOVE = 90
_ETA_HOURS_ABOVE = 5400
#: central 68% credible interval (16/50/84 percentiles), shared with the
#: corner plots of :mod:`mrmpy.postprocess`.
_CREDIBLE_QUANTILES = (0.16, 0.5, 0.84)
#: x-axis tick count of the posterior-band figure.
_CORNER_NBINS = 18
#: number of KDE evaluation points in :func:`_marginal_modes`.
_N_GRID = 512


#: process-lifetime spec cache, keyed by config path (or an in-memory
#: token): lets pool workers -- fork or spawn -- reuse/rebuild the spec
#: cheaply.  Entries (a full model + its tables each) are never evicted;
#: that is an accepted tradeoff for a CLI batch, but a long-lived driver
#: looping over many distinct configs should clear it between cases.
_SPEC_CACHE = {}


def _import_emcee():
    """``emcee`` alone (chain reading needs no corner/matplotlib)."""
    import emcee
    return emcee


def _import_mcmc():
    import corner
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return _import_emcee(), corner, plt


def _move_set(emcee, name):
    if name == "stretch":
        return None  # emcee default StretchMove(a=2)
    if name == "de":
        return [(emcee.moves.DEMove(), 0.8),
                (emcee.moves.DESnookerMove(), 0.2)]
    return [(emcee.moves.StretchMove(), 0.5),   # "mix"
            (emcee.moves.DEMove(), 0.4),
            (emcee.moves.DESnookerMove(), 0.1)]


# ---------------------------------------------------------------------------
# spec loading (timed, with warm/cold table-cache detection) and the
# worker-side handles: workers receive the config path and lazily rebuild
# the spec, so the pool survives any multiprocessing start method (under
# fork they simply reuse the parent's cached spec)
# ---------------------------------------------------------------------------
def _cache_snapshot():
    d = default_cache_dir()
    if not os.path.isdir(d):
        return {}
    return {f: os.path.getmtime(os.path.join(d, f)) for f in os.listdir(d)}


def _get_spec(key) -> FitSpec:
    spec = _SPEC_CACHE.get(key)
    if spec is None:
        if not (isinstance(key, str) and os.path.exists(key)):
            raise RuntimeError(
                "a pool worker cannot rebuild an in-memory FitSpec (it has "
                "no config_path); fit from a YAML config, or use the "
                "'fork' multiprocessing start method")
        spec = load_config(key)
        _SPEC_CACHE[key] = spec
    return spec


def _curve_for(key, dataset, e_out, x):
    spec = _get_spec(key)
    return spec.curve(spec.full(x), e_out, dataset=dataset)


def _formal_multilevel(m):
    """True for a formal-mode model with a multi-level group, i.e. when
    the physical (Brune) conversion changes the parameters."""
    return m.parametrization == "formal" and \
        any(len(g.levels) > 1 for g in m.groups)


def _physical_theta(spec, x):
    """Physics-prefix theta of the free-parameter sample ``x``, converted
    to the physical (Brune) parametrization when the model is formal with
    a multi-level group -- shared by every per-sample pool worker."""
    m = spec.model
    theta = spec.full(x)[:m.n_params]
    if _formal_multilevel(m):
        theta = m.to_physical(theta)
    return theta


def _nprocs(procs):
    """``procs`` if given, else the CPUs this process may use (respects
    SLURM/cgroup affinity, unlike ``multiprocessing.cpu_count``)."""
    if procs:
        return procs
    if hasattr(os, "sched_getaffinity"):      # Linux only
        return len(os.sched_getaffinity(0))
    return os.cpu_count()


def _one_blas_thread():
    """Pool initializer: one BLAS/OpenMP thread per worker. The per-call
    matrix products are small, so parallelism comes from the processes;
    multithreaded BLAS in every worker oversubscribes the cores."""
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)


def _pool(procs):
    """Worker pool of ``_nprocs(procs)`` processes, each limited to one
    BLAS thread."""
    return multiprocessing.Pool(_nprocs(procs), initializer=_one_blas_thread)


def register_spec(spec) -> str:
    """Register ``spec`` for pool workers and return its key (its config
    path, or an in-memory token)."""
    key = spec.config_path or f"__mem__:{id(spec)}"
    _SPEC_CACHE[key] = spec
    return key


def _level_energies_for(key, x):
    """Pool worker: one retained sample -> [physical resonance energy per
    level] (declared ``energy_frame``, same order as ``model.groups ->
    levels`` and :func:`mrmpy.postprocess._widths_for`'s ``ers``, but
    without that function's much costlier full width transform -- only
    the energies are needed for the level-position overlay)."""
    spec = _get_spec(key)
    m = spec.model
    theta = _physical_theta(spec, x)
    return np.array([theta[m.param_index((gi, li), "E")]
                     for gi, g in enumerate(m.groups)
                     for li in range(len(g.levels))])


def _residuals_for(key, x):
    return _get_spec(key).residuals(x)


def _chi2_for(key, x):
    return -2.0 * _get_spec(key).log_prob(x)


def _logprob_for(key, x):
    return _get_spec(key).log_prob(x)


def _next_output_dir(tag):
    """Create and return a fresh ``<cwd>/<tag>_<n>`` directory -- the
    smallest n >= 1 not already taken.  The directory is *created* here
    (an atomic claim: ``os.makedirs`` without ``exist_ok``), so two
    concurrent runs for the same tag can never race to the same name and
    silently interleave their outputs."""
    n = 1
    while True:
        candidate = os.path.join(os.getcwd(), f"{tag}_{n}")
        try:
            os.makedirs(candidate)
            return candidate
        except FileExistsError:
            n += 1


def _marginal_modes(samples, n_grid=_N_GRID):
    """Per-column marginal mode (Gaussian-KDE peak) of a 2-D
    ``(n_samples, n_dim)`` array, returned as a ``(n_dim,)`` vector.
    Falls back to the histogram peak (and the median for a degenerate,
    zero-range column) so it is robust for sloppy or railed parameters."""
    from scipy.stats import gaussian_kde

    samples = np.asarray(samples, float)
    samples = samples.reshape(samples.shape[0], -1)
    modes = np.empty(samples.shape[1])
    for j in range(samples.shape[1]):
        col = samples[:, j]
        lo, hi = float(np.min(col)), float(np.max(col))
        if not np.isfinite(lo) or hi <= lo:
            modes[j] = float(np.median(col))
            continue
        try:
            kde = gaussian_kde(col)
            grid = np.linspace(lo, hi, n_grid)
            modes[j] = float(grid[np.argmax(kde(grid))])
        except (np.linalg.LinAlgError, ValueError):
            counts, edges = np.histogram(col, bins="auto")
            k = int(np.argmax(counts))
            modes[j] = 0.5 * (edges[k] + edges[k + 1])
    return modes


def write_param_table(path, name, names, flat, ess, central="median"):
    """Write a text table of every sampled parameter's posterior summary:
    a central estimate -- the marginal median (``central="median"``) or
    the marginal mode (``central="mode"``, the KDE peak) -- with the
    asymmetric 95% credible interval (distances to the 2.5th/97.5th
    percentiles) and the absolute interval bounds."""
    q2, q97 = np.percentile(flat, [2.5, 97.5], axis=0)
    if central == "mode":
        cen, clabel = _marginal_modes(flat), "mode"
        cdesc = "mode (most probable value)"
    else:
        cen, clabel = np.percentile(flat, 50.0, axis=0), "median"
        cdesc = "median"
    with open(path, "w") as f:
        f.write(f"# {name} posterior: marginal {cdesc} "
                "with the 95% credible interval "
                "(2.5th/97.5th percentiles)\n")
        f.write(f"# {flat.shape[0]} posterior samples, ESS ~ {ess:.0f}\n")
        f.write(f"#\n# {'parameter':<10s} {clabel:>14s} {'+95%':>13s} "
                f"{'-95%':>13s} {'q2.5':>14s} {'q97.5':>14s}\n")
        for nm, lo, c, hi in zip(names, q2, cen, q97):
            f.write(f"  {nm:<10s} {c:14.6g} {hi - c:+13.6g} "
                    f"{-(c - lo):+13.6g} {lo:14.6g} {hi:14.6g}\n")
    return path


#: prior-wall diagnostic thresholds -- warn (never refuse)
#: when a shaped (non-uniform) prior's retained posterior reaches
#: ``|z| > _WALL_Z_THRESHOLD`` sigma from its declared mean, or any
#: retained sample sits within ``_WALL_FRACTION`` sigma of the
#: quantile-clipped truncation wall ``spec._support`` enforces.
_WALL_Z_THRESHOLD = 5.0
_WALL_FRACTION = 0.05

#: proximity scale for the UNIFORM-prior companion check: a flat prior
#: has no sigma, so the wall-proximity band is
#: ``_WALL_FRACTION_UNIFORM * (HI - LO)`` -- the declared support width
#: itself, substituting for sigma -- rather than the shaped-prior
#: ``_WALL_FRACTION * sigma`` above.  Same numeric fraction (0.05),
#: kept as a separate name so the two can be tuned independently.
_WALL_FRACTION_UNIFORM = 0.05


def prior_wall_report(spec, flat):
    """Post-fit diagnostic, over the RETAINED posterior
    chain, for every free parameter:

    - *shaped* (non-uniform, e.g. ``normal``) priors: ``max_k |(x_k -
      mu)/sigma|`` and the fraction of samples within ``0.05*sigma`` of
      the truncation wall; warns (never refuses) at ``|z| > 5`` or any
      nonzero wall fraction.
    - *uniform* priors: no z-score (a flat density has no "distance in
      sigma"), just the fraction of samples within
      ``0.05*(HI-LO)`` of either bound -- the declared support width
      standing in for sigma; warns on any nonzero fraction.  This
      catches a wide-uniform nuisance parameter (e.g. ``norm``) whose
      posterior is pressed against its declared bound; the shaped-prior
      check cannot see it because a uniform prior's declared support is
      itself the truncation.

    A tight informative prior is sampled as a *truncated* normal at
    ``spec.LO``/``spec.HI`` (the quantile-clipped support ``_support``
    enforces as a hard ``-inf`` cutoff in ``log_prior`` -- see that
    function's note in ``spec.py``); because ``log_prior`` returns
    ``-inf`` outside the wall rather than raising or warning, a run whose
    posterior is pressed against that wall looks like an ordinary
    converged chain with no other symptom -- a real fitted level has been
    observed to sit at +2.4 sigma of a +/-60 keV energy-prior wall after
    a flat-norm run, which is exactly the failure mode this guards
    against (may become moot if a future config change removes that
    tight prior).

    ``mu``/``sigma`` (shaped case) are read directly off each prior
    object (``.mean()``/``.std()``) -- NOT reconstructed from
    ``spec.LO``/``spec.HI`` via the truncation-quantile convention of
    ``spec._support``, which would drift if that convention changed.

    Returns a list of one-line warning strings, in ``spec.FREE`` order,
    empty if nothing crosses any threshold.
    """
    shaped = dict(spec._shaped)
    flat = np.asarray(flat)
    lines = []
    for i, name in enumerate(spec.FREE):
        col = flat[:, i]
        lo, hi = float(spec.LO[i]), float(spec.HI[i])
        prior = shaped.get(i)
        if prior is not None:
            sigma = float(prior.std())
            if not np.isfinite(sigma) or sigma <= 0:
                continue
            mu = float(prior.mean())
            max_z = float(np.max(np.abs((col - mu) / sigma)))
            wall = _WALL_FRACTION * sigma
            wall_frac = float(np.mean((col - lo <= wall) | (hi - col <= wall)))
            if max_z > _WALL_Z_THRESHOLD or wall_frac > 0.0:
                lines.append(
                    f"{name}: max|z| = {max_z:.2f} sigma from the "
                    f"prior mean N({mu:.6g}, {sigma:.6g}); "
                    f"{100 * wall_frac:.2f}% of retained samples within "
                    f"{_WALL_FRACTION:g} sigma of the truncation wall "
                    f"[{lo:.6g}, {hi:.6g}]")
        else:
            width = hi - lo
            if not np.isfinite(width) or width <= 0:
                continue
            wall = _WALL_FRACTION_UNIFORM * width
            wall_frac = float(np.mean((col - lo <= wall) | (hi - col <= wall)))
            if wall_frac > 0.0:
                lines.append(
                    f"{name}: {100 * wall_frac:.2f}% of retained samples "
                    f"within {_WALL_FRACTION_UNIFORM:g}*(HI-LO) = "
                    f"{wall:.6g} of the uniform prior's bound "
                    f"[{lo:.6g}, {hi:.6g}] (no sigma -- flat prior, so "
                    "the support width stands in for the proximity scale)")
    return lines


def _load_run(spec, outdir):
    """Open the chain saved in ``outdir`` and return the retained posterior.

    Validates the stored dimensionality against the spec, then applies the
    standard tau-based burn/thin (same retention as a live fit).
    """
    backend_path = os.path.join(outdir, f"chain_{spec.tag}_prod.h5")
    if not os.path.exists(backend_path):
        raise FileNotFoundError(
            f"no chain at {backend_path}; point outdir at a directory "
            "holding a previous run")
    return _retain_from_chain(spec, backend_path)


def _retain_from_chain(spec, backend_path):
    """Open the emcee ``HDFBackend`` at ``backend_path`` (which must
    exist), validate its dimensionality against ``spec.FREE``, and return
    :func:`_retain`'s dict -- shared by :func:`_load_run` and
    ``calculate._load_chain``."""
    emcee = _import_emcee()
    backend = emcee.backends.HDFBackend(backend_path, read_only=True)
    print(f"  loading chain {backend_path}: "
          f"{backend.iteration} stored steps, "
          f"{backend.shape[0]} walkers", flush=True)
    ndim = len(spec.FREE)
    stored_ndim = int(backend.shape[1])
    if stored_ndim != ndim:
        raise ValueError(
            f"{backend_path} stores {stored_ndim} parameters but "
            f"the case now has {ndim} free parameters "
            f"({', '.join(spec.FREE)}); the chain is from an older "
            "parametrization -- re-sample this case")
    tau = backend.get_autocorr_time(tol=0)
    return _retain(spec, backend.get_chain, backend.get_log_prob, tau,
                   int(backend.iteration), int(backend.shape[0]))


def _retain(spec, get_chain, get_log_prob, tau, steps, nwalk):
    """Tau-based burn/thin: return the retained posterior samples."""
    tau = np.asarray(tau, dtype=float)
    stuck = [spec.FREE[i] for i in np.flatnonzero(~np.isfinite(tau))]
    if len(stuck) == len(tau):
        raise ValueError("no parameter has a finite autocorrelation time: "
                         "the walkers did not move; run more steps")
    if stuck:
        warnings.warn(
            f"undefined autocorrelation time for {', '.join(stuck)} (some "
            "walkers never moved in it, often against a prior bound); "
            "burn-in and thinning use the other parameters", stacklevel=2)
        tau = np.where(np.isfinite(tau), tau, -np.inf)
    tau_max = float(np.max(tau))
    worst = np.argsort(tau)[::-1][:4]
    print("  slowest parameters: "
          + ", ".join(f"{spec.FREE[i]} (tau = {tau[i]:.0f})"
                      for i in worst), flush=True)
    opts = resolve_fit_options(spec.fit_options)
    burn = int(opts["burn_tau"] * tau_max)
    if burn >= steps:
        raise ValueError(
            f"burn-in ({opts['burn_tau']} * tau_max = {burn} stored steps) "
            f"is not smaller than the {steps} stored steps: nothing would be retained; "
            "run more steps (raise max_steps) before post-processing")
    thin = max(1, int(opts["thin_tau"] * tau_max))
    flat = get_chain(discard=burn, thin=thin, flat=True)
    logp = get_log_prob(discard=burn, thin=thin, flat=True)
    return dict(flat=flat, logp=logp, tau_max=tau_max,
                ess=float((steps - burn) * nwalk / tau_max), steps=steps,
                nwalk=nwalk)


def _corner_ranges(data, pad=0.04):
    """Padded per-column plot ranges for ``corner.corner``.

    corner's default range is the exact sample extent, so a posterior
    with mass right up to its extreme sample (e.g. against a likelihood
    boundary) gets visually chopped by the panel edge; padding keeps the
    whole histogram inside the axes."""
    ranges = []
    for col in np.asarray(data, float).T:
        lo, hi = float(col.min()), float(col.max())
        span = (hi - lo) or abs(lo) or 1.0
        ranges.append((lo - pad * span, hi + pad * span))
    return ranges


#: per-observable y-axis label for the posterior-ensemble plot
_Y_LABELS = {"hoes": "HOES cross section (arb. units)",
            "sigma": "σ (b)",
            "sfactor": "S factor (MeV b)"}


def _ylabel(rxn, angle=None):
    if rxn.observable == "dsigma":
        return f"dσ/dΩ (b/sr) @ {angle:g}° c.m."
    return _Y_LABELS[rxn.observable]


def _posterior_band(spec, key, pool, ds_i, flat, central):
    """Pointwise posterior quantiles of dataset ``ds_i``'s curve on its
    ``e_plot``: ``(q2.5, q50, q97.5, central_curve, central_label)``."""
    ds = spec.datasets[ds_i]
    e_plot = ds.e_plot
    curves = np.array(pool.map(
        functools.partial(_curve_for, key, ds_i, e_plot), flat))
    # a single non-finite sample poisons the whole np.percentile
    # quantile row below: raise, naming the dataset and the first
    # offending energy, rather than write a corrupted quantiles file.
    bad = ~np.isfinite(curves)
    if np.any(bad):
        s_idx, e_idx = np.unravel_index(int(np.argmax(bad)), bad.shape)
        raise ValueError(
            f"dataset {ds.name!r}: {int(bad.sum())} of "
            f"{bad.size} posterior-band curve values are non-finite "
            f"(NaN/inf) -- first at retained sample {s_idx}, "
            f"E={float(e_plot[e_idx]):.6g} MeV -- refusing to write a "
            "quantiles file that would silently poison an "
            "np.percentile row; this chain reaches a theta where the "
            "model (or its S-factor conversion) is not representable "
            "at that energy.")
    q2, q50, q97 = np.percentile(curves, [2.5, 50.0, 97.5], axis=0)
    # central best-fit curve: the pointwise (per-energy) marginal
    # median or marginal mode of the posterior cross-section distribution
    if central == "mode":
        return q2, q50, q97, _marginal_modes(curves), "marginal mode"
    return q2, q50, q97, q50, "median (50th percentile)"


def _plot_band(ds, rxn, x_plot, q2, q97, central_curve, clabel,
               level_overlay, xlabel, yscale, title, path, xshift):
    """Posterior-band figure of one dataset (95% band, central curve, the
    data inside the plotted window, optional level overlay) -> ``path``."""
    _, _, plt = _import_mcmc()
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator
    e_plot = ds.e_plot
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.fill_between(x_plot, q2, q97, color="firebrick", alpha=0.25,
                    label="95% CI (2.5th–97.5th percentile)")
    ax.plot(x_plot, central_curve, color="darkred", lw=1.8,
            label=f"best fit ({clabel})")
    if ds.Y is not None:
        # show only the data inside the plotted window
        sel = (ds.E >= e_plot[0]) & (ds.E <= e_plot[-1])
        data_label = "THM data" if rxn.observable == "hoes" else "data"
        ax.errorbar(ds.E[sel] + xshift, ds.Y[sel], yerr=ds.DY[sel],
                    fmt="o", color="black", ms=3.5, lw=1, capsize=0,
                    label=data_label)
    if level_overlay:
        # restore the data-driven x-limits afterwards -- a level far
        # outside this dataset's window must not stretch the axis
        xlim = ax.get_xlim()
        for name, xm, xlo, xhi in level_overlay:
            if xhi > xlo:
                ax.axvspan(xlo, xhi, color="gray", alpha=0.15, lw=0)
            ax.axvline(xm, color="gray", alpha=0.6, ls=":", lw=1.2)
            ax.text(xm, 0.98, name, transform=ax.get_xaxis_transform(),
                    rotation=90, va="top", ha="right", fontsize=7,
                    color="dimgray", alpha=0.8, clip_on=True)
        ax.set_xlim(xlim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(_ylabel(rxn, ds.angle))
    ax.set_yscale(yscale)
    ax.set_title(title)
    ax.legend()
    # finer x ticks (energies are the whole point of this plot) plus a
    # light major/minor grid on both axes
    ax.xaxis.set_major_locator(
        MaxNLocator(nbins=_CORNER_NBINS, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    if yscale == "linear":
        ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.grid(which="major", color="grey", alpha=0.35, linewidth=0.6)
    ax.grid(which="minor", color="grey", alpha=0.15, linewidth=0.35)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _stage3(spec, key, outdir, pool, run, central, labels="plain",
           yscale="linear", plot_frame="cm", plot_levels=False):
    """Corner plot, parameter table, and (per reaction/dataset) posterior
    cross-section band + quantiles file.

    In the single-dataset case (``len(spec.datasets) == 1``) the band
    figure and quantiles file keep the single-dataset filenames
    (``quantiles_<tag>.dat``, ``figures/<tag>_ensemble.png``, modulo the
    ``_<central>`` suffix) so :func:`mrmpy.postprocess.replot` and
    existing tooling survive unchanged; a multi-dataset spec suffixes
    both by the dataset's label (or ``rxn<i>`` if unlabelled).  A
    prediction-only reaction (``dataset.Y is None``) gets a curve figure
    with no data points/legend entry.

    ``plot_levels=True`` additionally overlays every declared level's
    energy posterior on each band figure: a dotted grey line at the
    marginal mode and a shaded band for the 95% credible interval (2.5th-
    97.5th percentile), labelled by the level's name.  A level whose
    energy is not a free parameter still gets a (zero-width) line at its
    fixed value, for a uniform overlay regardless of which energies are
    sampled.
    """
    _, corner, plt = _import_mcmc()
    tag = spec.tag
    flat, ess = run["flat"], run["ess"]
    t_plot0 = time.perf_counter()
    if labels == "tex":
        lmap = spec.tex_label_maps()["sampled"]
        corner_labels = [lmap.get(n, n) for n in spec.FREE]
    else:
        corner_labels = spec.FREE
    fig = corner.corner(flat, labels=corner_labels,
                        range=_corner_ranges(flat),
                        quantiles=_CREDIBLE_QUANTILES,
                        show_titles=True, title_fmt=".4f",
                        title_kwargs={"fontsize": 9},
                        label_kwargs={"fontsize": 11})
    fig.suptitle(f"{spec.name} posterior ({flat.shape[0]} samples, "
                 f"ESS ~ {ess:.0f})", fontsize=14)
    fig.savefig(os.path.join(outdir, "figures", f"{tag}_corner.png"),
                dpi=110, bbox_inches="tight")
    plt.close(fig)

    # text table of the sampled-parameter posteriors.  Central-dependent
    # outputs carry a "_<central>" suffix so median and mode results never
    # overwrite each other
    csuf = "" if central == "median" else f"_{central}"
    pfile = write_param_table(
        os.path.join(outdir, f"params_{tag}{csuf}.dat"),
        spec.name, spec.FREE, flat, ess, central=central)

    # x-axis frame: entrance c.m. (as computed) or compound-nucleus
    # excitation energy E_x = E_cm + excitation_shift, a fixed offset
    # independent of the model's own (level-declaration) energy_frame
    xshift = spec.model.excitation_shift if plot_frame == "excitation" \
        else 0.0
    xlabel = (r"$E_x$ (MeV)" if plot_frame == "excitation"
             else r"$E_{\rm c.m.}$ (MeV)")

    # level-position overlay (once, shared by every dataset's figure
    # below): mode + 95% CI of each level's *physical* resonance energy
    # (Brune-converted where applicable, see _level_energies_for),
    # expressed on the same x-axis as e_plot -- ``theta[E]`` is in the
    # model's declared energy_frame, so ``- model._eshift`` maps it to
    # the entrance-c.m. frame e_plot already uses, then ``+ xshift``
    # matches whatever frame this plot is drawn in.
    level_overlay = None
    if plot_levels:
        level_names = [lv.name for g in spec.model.groups for lv in g.levels]
        if level_names:
            m = spec.model
            E_all = np.array(pool.map(
                functools.partial(_level_energies_for, key), flat))
            x_all = E_all - m._eshift + xshift
            x_mode = _marginal_modes(x_all)
            x_lo, x_hi = np.percentile(x_all, [2.5, 97.5], axis=0)
            level_overlay = list(zip(level_names, x_mode, x_lo, x_hi))

    multi = len(spec.datasets) > 1
    qfiles = []
    for ds_i, ds in enumerate(spec.datasets):
        rxn = spec.model.reactions[ds.reaction]
        e_plot = ds.e_plot
        # sanitized the same way FitSpec.tag is, so label text can never
        # clobber another file or escape the output directory (path
        # separators, spaces, ... all become "_"); config.py already
        # rejects any two datasets whose sanitized labels collide
        suffix = f"_{sanitize_label(ds.name)}" if multi else ""

        q2, q50, q97, central_curve, clabel = _posterior_band(
            spec, key, pool, ds_i, flat, central)
        qfile = os.path.join(outdir, f"quantiles_{tag}{suffix}{csuf}.dat")
        np.savetxt(qfile,
                   np.column_stack([e_plot, q2, q50, q97, central_curve]),
                   delimiter=",", header="Energy,Q2.5,Q50,Q97.5,Qcentral",
                   comments="")
        qfiles.append(qfile)

        title = f"{spec.name}: posterior quantiles over {flat.shape[0]} samples"
        if multi:
            title = f"{spec.name} [{ds.name}]: " \
                    f"posterior quantiles over {flat.shape[0]} samples"
        _plot_band(ds, rxn, e_plot + xshift, q2, q97, central_curve, clabel,
                   level_overlay, xlabel, yscale, title,
                   os.path.join(outdir, "figures",
                                f"{tag}{suffix}_ensemble{csuf}.png"),
                   xshift)

    qfile_out = qfiles[0] if len(qfiles) == 1 else qfiles
    return dict(t_plot_s=time.perf_counter() - t_plot0, qfile=qfile_out,
                pfile=pfile)


def _resolve_options(spec, overrides):
    return resolve_fit_options(spec.fit_options, overrides,
                               ndim=len(spec.FREE))


def _archive_inputs(spec, outdir):
    """Copy the config and its dataset data file(s) into ``outdir`` so a
    finished run directory is self-describing and re-runnable, even after
    the source config is later edited in place.  No-op if ``spec`` wasn't
    loaded from a YAML path (``config_path is None``).  Never raises --
    an archiving problem is warned about, not fatal to the run."""
    if spec.config_path is None:
        print("  (no config_path on this FitSpec -- skipping input "
              "archiving)", flush=True)
        return
    config_dir = os.path.dirname(spec.config_path)
    try:
        shutil.copy2(spec.config_path,
                     os.path.join(outdir, os.path.basename(spec.config_path)))
        copied = set()
        for ds in spec.datasets:
            if ds.data_file is None or ds.data_file in copied:
                continue
            copied.add(ds.data_file)
            src = os.path.join(config_dir, ds.data_file)
            rel = os.path.relpath(src, config_dir)
            if rel.startswith(os.pardir) or os.path.isabs(ds.data_file):
                dst = os.path.join(outdir, os.path.basename(ds.data_file))
            else:
                dst = os.path.join(outdir, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
    except OSError as exc:
        print(f"  warning: failed to archive input file(s) into {outdir}: "
              f"{exc}", flush=True)


def _load_spec_timed(config):
    """``(spec, t_build, from_cache)``: load the spec (timed; detect
    whether the Coulomb tables were served from the warm disk cache)."""
    if isinstance(config, FitSpec):
        return config, 0.0, None
    before = _cache_snapshot()
    t0 = time.perf_counter()
    spec = load_config(config)
    t_build = time.perf_counter() - t0
    from_cache = not any(m != before.get(f)
                         for f, m in _cache_snapshot().items())
    if from_cache:
        print(f"  {spec.name}: model loaded from warm cache "
              f"({t_build:.1f} s)", flush=True)
    else:
        print(f"  {spec.name}: COLD build -- Coulomb tables computed "
              f"and cached ({t_build:.0f} s); the next run will load "
              "them from the warm cache", flush=True)
    return spec, t_build, from_cache


def _print_brune_domain(spec):
    """Brune domain diagnostic -- reporting only, never a refusal (the
    only refusal for this is model.to_formal(), on no fit path). Silent
    for a formal-mode model or a brune-mode model whose every group is
    positive-definite."""
    if spec.model.parametrization != "brune":
        return
    from . import brune as _brune
    lines = [
        _brune.summarize_domain_report(r, label=g.label)
        for g, r in zip(spec.model.groups, spec.model.domain_report())]
    lines = [ln for ln in lines if ln is not None]
    if lines:
        print("  Brune domain diagnostic (see mrmpy.brune.domain_report "
              "for the full pairwise report):", flush=True)
        for ln in lines:
            print("    " + ln.replace("\n", "\n    "), flush=True)


def _eta_string(seconds):
    """Rough duration text: seconds, minutes or hours by magnitude."""
    if seconds < _ETA_MINUTES_ABOVE:
        return f"~{seconds:.0f} s"
    if seconds < _ETA_HOURS_ABOVE:
        return f"~{seconds / 60:.0f} min"
    return f"~{seconds / 3600:.0f} h"


def _prepare_outdir(spec, outdir, plot_only, overwrite):
    """Resolve (default: fresh), validate and create the output
    directory; returns ``(outdir, backend_path)``."""
    tag = spec.tag
    if outdir is None:
        if plot_only:
            raise ValueError(
                "plot_only requires outdir: point it at the output "
                "directory of a previous run (the default outdir is "
                "always a fresh directory, which holds no chain)")
        outdir = _next_output_dir(tag)
        print(f"outdir not given: writing to new directory {outdir}",
              flush=True)
    backend_path = os.path.join(outdir, f"chain_{tag}_prod.h5")
    if plot_only and not os.path.exists(backend_path):
        raise FileNotFoundError(
            f"plot_only: no chain at {backend_path}; point outdir at a "
            "directory holding a previous run")
    if not plot_only and os.path.exists(backend_path) and not overwrite:
        raise FileExistsError(
            f"{backend_path} already exists; sampling would wipe that "
            "chain -- pick a fresh outdir or pass overwrite=True")
    os.makedirs(os.path.join(outdir, "figures"), exist_ok=True)
    if not plot_only:
        _archive_inputs(spec, outdir)
    return outdir, backend_path


def _optimize(spec, key, opts, procs, quick):
    """Stage 1: chi-square minimum (TRF), frequentist reference.  Pure
    data residuals (over every data-bearing dataset), bounded by the prior
    supports; the informative priors enter the DE search (via log_prob)
    and the emcee sampling, not this likelihood-only reference fit.
    Returns ``(x_start, sol, chi2_trf, t_opt)``."""
    x0 = spec.INITIAL
    chi2_trf = None
    # TRF's residuals() only ever covers likelihood="gaussian" datasets
    # (Poisson datasets have no chi-square residual); n_resid must reflect
    # that, not every data-bearing dataset, or the printed residual count
    # (and the "skip TRF entirely" decision below) is wrong.
    poisson_labels = [ds.label for ds in spec.datasets
                      if ds.Y is not None and ds.likelihood == "poisson"]
    n_resid = sum(len(ds.E) for ds in spec.datasets
                  if ds.Y is not None and ds.likelihood == "gaussian")
    t_opt0 = time.perf_counter()
    x_start = x0
    if opts["init"] == "de":
        # global search over the prior box: needs no starting point
        with _pool(procs) as de_pool:
            de = optimize.differential_evolution(
                functools.partial(_chi2_for, key),
                bounds=list(zip(spec.LO, spec.HI)), seed=opts["seed"],
                popsize=_DE_POPSIZE,
                maxiter=_QUICK["de_maxiter"] if quick else _DE_MAXITER,
                tol=_DE_TOL,
                polish=False, workers=de_pool.map, updating="deferred")
        x_start = de.x
        print(f"  DE global search: -2 lnP = {de.fun:.3f} "
              f"({de.nfev} evaluations)", flush=True)
    n_x = len(x_start)
    # no likelihood="gaussian" dataset to build a chi-square residual from
    # at all (least_squares would silently no-op and print a fake "perfect
    # fit"), or a user-requested skip (e.g. a high-dimensional case where
    # the single-process finite-difference Jacobian makes TRF impractically
    # slow)
    skip_reason = None
    if n_resid == 0:
        skip_reason = ("no likelihood='gaussian' dataset to build "
                       "residuals from")
    elif opts["skip_trf"]:
        skip_reason = "skip_trf requested"
    if skip_reason:
        print(f"  TRF polish skipped: {skip_reason} -- DE search "
              "and emcee sampling still use the full log_prob", flush=True)
        return (x_start, SimpleNamespace(x=x_start, cost=0.0), None,
                time.perf_counter() - t_opt0)
    if poisson_labels:
        print("  NOTE: TRF chi2 polish excludes likelihood="
              f"'poisson' dataset(s) {poisson_labels} -- DE search "
              "and emcee sampling still use the full log_prob",
              flush=True)
    t_resid0 = time.perf_counter()
    chi2_start = float(np.sum(spec.residuals(x0) ** 2))
    t_per_call = time.perf_counter() - t_resid0
    # scipy's max_nfev=100*n_x default caps trial steps only; each
    # iteration also costs a full n_x-call finite-difference Jacobian,
    # so the worst case is 100*n_x*(n_x+1) calls, not 100*n_x.
    max_calls = _TRF_NFEV_FACTOR * n_x * (n_x + 1)
    # Wall clock is shorter: the n_x Jacobian calls of each iteration
    # are spread over `jac_procs` processes; the trial-step call is
    # serial.  An in-memory spec has no config_path for a pool worker
    # to rebuild from, so it stays serial.
    parallel_jac = (procs > 1 and _LSQ_HAS_WORKERS
                    and not key.startswith("__mem__"))
    jac_procs = min(procs, n_x) if parallel_jac else 1
    eta = _eta_string(_TRF_NFEV_FACTOR * n_x * (n_x / jac_procs + 1)
                      * t_per_call)
    print(f"  TRF polish: ~{n_resid} residuals x {n_x} "
          f"parameters per Jacobian; up to {max_calls} likelihood "
          f"calls worst case ({n_x} parallel across {jac_procs} "
          f"process(es) per Jacobian + 1 serial trial-step call "
          f"per iteration); rough ETA {eta} (single-call timing, "
          "very noisy -- progress below)", flush=True)
    fun, kw = spec.residuals, {}
    with contextlib.ExitStack() as stack:
        if parallel_jac:
            pool = stack.enter_context(_pool(procs))
            fun = functools.partial(_residuals_for, key)
            kw = dict(workers=pool.map)
        sol = optimize.least_squares(fun, x_start,
                                     bounds=(spec.LO, spec.HI),
                                     method="trf", x_scale="jac",
                                     verbose=2, **kw)
    t_opt = time.perf_counter() - t_opt0
    chi2_trf = float(2 * sol.cost)
    print(f"  TRF minimum: chi2 = {chi2_trf:.3f} "
          f"(from {chi2_start:.3f}) in {t_opt:.0f} s", flush=True)
    return x_start, sol, chi2_trf, t_opt


def _sample(spec, key, opts, pool, backend_path, x0, sol, nwalk, procs,
            thin_by, max_steps, check_every):
    """Stage 2: sample to convergence, full chain on disk.  Returns
    ``(run, converged, acceptance, t_sample)``."""
    emcee, _, _ = _import_mcmc()
    ndim = len(spec.FREE)
    backend = emcee.backends.HDFBackend(backend_path)
    rng = np.random.default_rng(opts["seed"])
    initial = x0 if opts["init"] == "initial" else sol.x
    # reflect (not clip) off the prior box: clipping a start that sits on
    # a bound puts many walkers on the same value, and a walker that never
    # moves in one coordinate has an undefined autocorrelation time
    lo, hi = spec.LO + _P0_EDGE, spec.HI - _P0_EDGE
    p0 = initial + spec.MASK * rng.standard_normal((nwalk, ndim))
    p0 = np.where(p0 > hi, 2 * hi - p0, p0)
    p0 = np.clip(np.where(p0 < lo, 2 * lo - p0, p0), lo, hi)

    backend.reset(nwalk, ndim)
    sampler = emcee.EnsembleSampler(
        nwalk, ndim, functools.partial(_logprob_for, key),
        moves=_move_set(emcee, opts["moves"]), backend=backend,
        pool=pool)
    # emcee's moves draw from the sampler's own RandomState (in
    # this process, never the pool workers); seed it so `seed`
    # makes the whole run reproducible
    sampler.random_state = np.random.RandomState(
        opts["seed"]).get_state()
    old_tau = np.inf
    converged = False
    tau = None
    t_call0 = time.perf_counter()
    spec.log_prob(p0[0])
    t_call = time.perf_counter() - t_call0
    est = t_call * nwalk * thin_by * check_every / procs
    print(f"  sampling: one likelihood = {t_call * 1e3:.0f} ms -> "
          f"expect a progress line roughly every {est:.0f} s "
          f"({check_every} stored steps, {nwalk} walkers x "
          f"{thin_by} proposals / {procs} processes)", flush=True)
    t_sample0 = time.perf_counter()
    for _ in sampler.sample(p0, iterations=max_steps,
                            thin_by=thin_by, progress=False):
        if sampler.iteration % check_every:
            continue
        tau = sampler.get_autocorr_time(tol=0)
        tmax = np.max(tau)
        dtau = np.max(np.abs(old_tau - tau) / tau)
        print(f"  step {sampler.iteration:6d} (x{thin_by}): "
              f"tau_max = {tmax:7.1f} (dtau = {dtau:.3f}), "
              f"need > {opts['tau_factor'] * tmax:.0f} stored steps",
              flush=True)
        converged = (np.all(tau * opts["tau_factor"] < sampler.iteration)
                     and dtau < _CONVERGENCE_DTAU)
        if converged:
            break
        old_tau = tau
    t_sample = time.perf_counter() - t_sample0
    if tau is None:   # fewer stored steps than check_every -- the
        # convergence-check block above never ran, so compute tau
        # here instead of leaving it unbound.
        tau = sampler.get_autocorr_time(tol=0)
    # with thin_by, emcee samples the accepted flags once per
    # *stored* step, so acceptance_fraction is already a 0-1
    # fraction of proposals
    acceptance = float(np.mean(sampler.acceptance_fraction))
    run = _retain(spec, sampler.get_chain, sampler.get_log_prob,
                  tau, int(sampler.iteration), nwalk)
    return run, converged, acceptance, t_sample


def _print_sample_summary(run, converged, acceptance, t_sample, thin_by):
    """One-line sampling outcome (convergence status, tau, ESS, ...)."""
    flat, logp = run["flat"], run["logp"]
    tau_max, ess, steps = run["tau_max"], run["ess"], run["steps"]
    status = ("CONVERGED" if converged else
              "*** STEP CAP REACHED — chain NOT converged. If tau "
              "kept growing with chain length and/or the "
              "acceptance is far below ~0.2, the ensemble never "
              "burned in: rerun with init='trf' (or 'de'). "
              "Otherwise rerun with a larger max_steps ***")
    print(f"  {status} at {steps} stored steps "
          f"({steps * thin_by} proposals/walker) in "
          f"{t_sample:.0f} s | tau = {tau_max:.1f} | ESS = "
          f"{ess:.0f} | acc = {acceptance:.2f} | best -2 lnP = "
          f"{-2 * logp.max():.3f} | {flat.shape[0]} posterior "
          "samples", flush=True)


def _report_prior_wall(spec, flat):
    """Prior-wall diagnostic (reporting only, never a refusal);
    returns the list of one-line warnings."""
    wall_warnings = prior_wall_report(spec, flat)
    if wall_warnings:
        warnings.warn(
            "prior-wall diagnostic (shaped prior: max|z| "
            f"> {_WALL_Z_THRESHOLD:g} sigma from its mean, or "
            f"retained samples within {_WALL_FRACTION:g} sigma of "
            "its truncation wall; uniform prior: retained samples "
            f"within {_WALL_FRACTION_UNIFORM:g}*(HI-LO) of its "
            "bound) -- a censored posterior looks converged like an "
            "ordinary chain, with no other symptom:",
            RuntimeWarning, stacklevel=3)   # attributed to run_fit's caller
        for ln in wall_warnings:
            print("    " + ln, flush=True)
    return wall_warnings


def run_fit(config, *, outdir=None, procs=None, quick=False,
            plot_only=False, walkers=None, max_steps=None, thin_by=None,
            tau_factor=None, moves=None, init=None, seed=None, central=None,
            widths=None, labels=None, yscale=None, plot_frame=None,
            plot_levels=None, skip_trf=None, overwrite=False) -> dict:
    """Run the full pipeline for one case; returns the diagnostics dict.

    ``config`` is a YAML config path or an already-built :class:`FitSpec`.
    Keyword arguments override the config's ``fit:`` section (see
    :data:`mrmpy.config.FIT_DEFAULTS`); ``quick`` shrinks everything to a smoke test.
    ``plot_only`` redoes stage 3 from the chain in ``outdir`` (which is
    therefore required) without resampling — equivalent to
    :func:`mrmpy.postprocess.replot`.  Sampling into an ``outdir`` that
    already holds ``chain_<tag>_prod.h5`` raises ``FileExistsError``
    unless ``overwrite=True``.  ``widths=True`` additionally derives
    the partial-width posteriors from the retained samples (see
    :func:`mrmpy.postprocess.compute_widths` for the standalone version
    and the statistics rationale).  ``plot_levels=True`` overlays each
    declared level's energy posterior (mode + 95% CI) on the
    posterior-ensemble cross-section figure(s) -- see :func:`_stage3`.
    Unless ``plot_only``, the config file and each dataset's data file are
    copied into ``outdir`` at run start (see :func:`_archive_inputs`), so
    the run directory records exactly what produced it even if the source
    config is later edited in place.

    Returns (and writes to ``<outdir>/results.json``) a dict with keys
    ``name, tag, outdir, walkers, ndim, moves, init, central, thin_by,
    tau_factor, steps_stored, proposals_per_walker, tau_max, ess,
    posterior_samples, best_m2lnp, t_build_s, t_optimize_s, t_sample_s,
    t_plot_s, t_total_s`` (always set), plus ``chi2_trf``/``acceptance``/
    ``converged`` (``None`` in ``plot_only`` mode -- no optimize or
    sampling ran), ``from_cache`` (``True``/``False`` for a config-path
    run; ``None`` when ``config`` was already a built FitSpec, whose
    table provenance is unknown here), and ``prior_wall_warnings`` (a list of one-line
    strings from :func:`prior_wall_report`, empty when
    no shaped prior's retained posterior is pressed against its
    truncation wall or reaches ``|z| > 5``), and ``coulomb_term_check``
    (the list returned by :func:`coulomb_term_check`, ``None`` with
    ``fit: M_coulomb_check: false``).
    """
    _import_mcmc()
    spec, t_build, from_cache = _load_spec_timed(config)
    if not spec.model.M_penetrability:
        raise ValueError(
            "run_fit: M_penetrability=False is a diagnostic-only "
            "MRMModel option and is not allowed for fitting runs; "
            "use M_penetrability=True (the default)")
    key = register_spec(spec)
    _print_brune_domain(spec)

    opts = _resolve_options(spec, dict(
        walkers=walkers, max_steps=max_steps, thin_by=thin_by,
        tau_factor=tau_factor, moves=moves,
        init=init, seed=seed, central=central, widths=widths,
        labels=labels, yscale=yscale, plot_frame=plot_frame,
        plot_levels=plot_levels, skip_trf=skip_trf))
    coulomb_check = None
    if opts["M_coulomb_check"]:
        _announce_coulomb_term(spec)
        coulomb_check = coulomb_term_check(spec, opts["M_coulomb_warn"])
        _print_coulomb_report(coulomb_check)
    procs = _nprocs(procs)
    tag = spec.tag
    ndim = len(spec.FREE)
    nwalk = opts["walkers"] if opts["walkers"] else _MIN_WALKERS_PER_DIM * ndim
    thin_by = _QUICK["thin_by"] if quick else opts["thin_by"]
    max_steps = _QUICK["max_steps"] if quick else opts["max_steps"]
    check_every = _QUICK["check_every"] if quick else _CHECK_EVERY
    outdir, backend_path = _prepare_outdir(spec, outdir, plot_only, overwrite)

    print(f"\n=== {spec.name}: {nwalk} walkers, {ndim} free parameters, "
          f"{procs} processes, moves = {opts['moves']}, "
          f"thin_by = {thin_by} " + "=" * 8, flush=True)

    t_opt, chi2_trf, converged, acceptance, t_sample = 0.0, None, None, None, 0.0
    if not plot_only:
        _, sol, chi2_trf, t_opt = _optimize(spec, key, opts, procs, quick)
    with _pool(procs) as pool:
        if plot_only:
            run = _load_run(spec, outdir)
        else:
            run, converged, acceptance, t_sample = _sample(
                spec, key, opts, pool, backend_path, spec.INITIAL, sol,
                nwalk, procs, thin_by, max_steps, check_every)

        flat, logp = run["flat"], run["logp"]
        tau_max, ess = run["tau_max"], run["ess"]
        steps, nwalk = run["steps"], run["nwalk"]
        if not plot_only:
            _print_sample_summary(run, converged, acceptance, t_sample,
                                  thin_by)
        wall_warnings = _report_prior_wall(spec, flat)

        # ---- stage 3: corner plot, parameter table, posterior band -----
        st3 = _stage3(spec, key, outdir, pool, run, opts["central"],
                      labels=opts["labels"], yscale=opts["yscale"],
                      plot_frame=opts["plot_frame"],
                      plot_levels=opts["plot_levels"])

        # ---- optional: partial-width posteriors on the same samples ----
        wres = None
        if opts["widths"]:
            from .postprocess import _widths_impl
            wres = _widths_impl(spec, key, outdir, pool, flat,
                                central=opts["central"],
                                labels=opts["labels"], anc=opts["anc"])

    t_plot = st3["t_plot_s"]
    qfile, pfile = st3["qfile"], st3["pfile"]
    total = t_build + t_opt + t_sample + t_plot
    cache_note = {True: "warm cache", False: "incl. cold build",
                  None: "prebuilt spec"}[from_cache]
    print(f"  corner + quantile plots in {t_plot:.0f} s "
          f"(wrote {qfile}, {pfile}) | "
          f"TOTAL from zero ({cache_note}): {total:.0f} s", flush=True)
    results = dict(name=spec.name, tag=tag, outdir=outdir, walkers=nwalk,
                   ndim=ndim, moves=opts["moves"], init=opts["init"],
                   central=opts["central"], thin_by=thin_by,
                   tau_factor=opts["tau_factor"],
                   chi2_trf=chi2_trf, steps_stored=steps,
                   proposals_per_walker=steps * thin_by,
                   converged=None if converged is None else bool(converged),
                   tau_max=tau_max, ess=float(ess), acceptance=acceptance,
                   best_m2lnp=float(-2 * logp.max()),
                   posterior_samples=int(flat.shape[0]),
                   t_build_s=t_build, from_cache=from_cache,
                   t_optimize_s=t_opt, t_sample_s=t_sample,
                   t_plot_s=t_plot, t_total_s=total,
                   widths_files=wres["files"] if wres else None,
                   prior_wall_warnings=wall_warnings,
                   coulomb_term_check=coulomb_check)
    with open(os.path.join(outdir, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    return results
