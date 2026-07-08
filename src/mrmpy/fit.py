"""The fit pipeline: zero -> posterior for one YAML config / FitSpec.

:func:`run_fit` runs the three stages the example notebooks/scripts used
to hand-roll, and writes every output into one directory:

1. **optimize** -- a bounded least-squares (TRF) fit from the declared
   initial values gives the chi-square minimum as the frequentist
   reference.  ``init="trf"`` centres the walker ball on that minimum;
   ``init="de"`` prepends a differential-evolution global search over
   the prior box (recommended for a new reaction without hand-tuned
   starting values).
2. **sample** -- emcee with a multiprocessing pool and an HDF5 backend
   (``chain_<tag>_prod.h5``), advanced with ``thin_by`` until the
   convergence criterion is met: tau * 10 < stored iterations and tau
   stable to 1% between checks.
3. **plots + tables** -- corner plot, a text table of every sampled
   parameter's posterior (central estimate + 95% credible interval),
   and the posterior cross-section band with its pointwise quantiles.

Outputs land in ``outdir`` (default: a fresh ``<tag>_<n>`` directory
under the current directory, so successive runs never overwrite each
other): ``figures/<tag>_corner.png``, ``figures/<tag>_ensemble.png``,
``chain_<tag>_prod.h5``, ``params_<tag>.dat``, ``quantiles_<tag>.dat``
and ``results.json`` with all timings and convergence diagnostics.

Sampler settings resolve in three layers: built-in defaults, then the
config's ``fit:`` section, then explicit ``run_fit`` keyword arguments
(the CLI flags).  The optional ``[mcmc]`` dependencies (emcee, corner,
matplotlib, h5py) are imported lazily -- ``import mrmpy`` works without
them.
"""

from __future__ import annotations

import functools
import json
import multiprocessing
import os
import time

# one BLAS thread per pool worker; effective for the workers (and for the
# parent if numpy has not initialised its threadpool yet)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy import optimize

from .config import load_config
from .spec import (CENTRAL_NAMES, FIT_DEFAULTS, INIT_NAMES, LABEL_NAMES,
                   MOVE_NAMES, PLOT_FRAME_NAMES, YSCALE_NAMES, FitSpec)

#: built-in sampler defaults, overridden by the config's ``fit:`` section,
#: overridden by explicit run_fit()/CLI arguments (single source of
#: truth: spec.FIT_DEFAULTS)
DEFAULTS = FIT_DEFAULTS

#: process-lifetime spec cache, keyed by config path (or an in-memory
#: token): lets pool workers -- fork or spawn -- reuse/rebuild the spec
#: cheaply.  Entries (a full model + its tables each) are never evicted;
#: that is an accepted tradeoff for a CLI batch, but a long-lived driver
#: looping over many distinct configs should clear it between cases.
_SPEC_CACHE = {}


def _import_mcmc():
    try:
        import corner
        import emcee
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            f"the fit pipeline needs the optional MCMC dependencies "
            f"({exc.name} is missing) -- install them with: "
            "pip install mrmpy[mcmc]") from exc
    return emcee, corner, plt


def _move_set(emcee, name):
    return {
        "stretch": None,  # emcee default StretchMove(a=2)
        "de": [(emcee.moves.DEMove(), 0.8),
               (emcee.moves.DESnookerMove(), 0.2)],
        "mix": [(emcee.moves.StretchMove(), 0.5),
                (emcee.moves.DEMove(), 0.4),
                (emcee.moves.DESnookerMove(), 0.1)],
    }[name]


# ---------------------------------------------------------------------------
# spec loading (timed, with warm/cold table-cache detection) and the
# worker-side handles: workers receive the config path and lazily rebuild
# the spec, so the pool survives any multiprocessing start method (under
# fork they simply reuse the parent's cached spec)
# ---------------------------------------------------------------------------
def _cache_dir():
    return os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")),
        "mrmpy")


def _cache_snapshot():
    d = _cache_dir()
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


def _curve_for(key, x):
    spec = _get_spec(key)
    return spec.curve(spec.full(x), spec.e_plot)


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


def _marginal_modes(samples, n_grid=512):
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


def _load_run(spec, outdir):
    """Open the chain saved in ``outdir`` and return the retained posterior.

    Validates the stored dimensionality against the spec, then applies the
    standard tau-based burn/thin (same retention as a live fit).
    """
    emcee, _, _ = _import_mcmc()
    backend_path = os.path.join(outdir, f"chain_{spec.tag}_prod.h5")
    if not os.path.exists(backend_path):
        raise FileNotFoundError(
            f"no chain at {backend_path}; point outdir at a directory "
            "holding a previous run")
    backend = emcee.backends.HDFBackend(backend_path, read_only=True)
    print(f"  loading existing chain {backend_path}: "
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
    tau_max = float(np.max(tau))
    worst = np.argsort(tau)[::-1][:4]
    print("  slowest parameters: "
          + ", ".join(f"{spec.FREE[i]} (tau = {tau[i]:.0f})"
                      for i in worst), flush=True)
    burn = int(3 * tau_max)
    thin = max(1, int(tau_max / 2))
    flat = get_chain(discard=burn, thin=thin, flat=True)
    logp = get_log_prob(discard=burn, thin=thin, flat=True)
    return dict(flat=flat, logp=logp, tau_max=tau_max,
                ess=float(steps * nwalk / tau_max), steps=steps,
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


def _stage3(spec, key, outdir, pool, run, central, labels="plain",
           yscale="linear", plot_frame="cm"):
    """Corner plot, parameter table, posterior-curve quantiles + band."""
    _, corner, plt = _import_mcmc()
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator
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
                        quantiles=[0.16, 0.5, 0.84],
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

    # pointwise quantiles of the posterior curve
    e_plot = spec.e_plot
    curves = np.array(pool.map(functools.partial(_curve_for, key), flat))
    q2, q50, q97 = np.percentile(curves, [2.5, 50.0, 97.5], axis=0)
    # central best-fit curve: the pointwise (per-energy) marginal median
    # or marginal mode of the posterior cross-section distribution
    if central == "mode":
        central_curve, clabel = _marginal_modes(curves), "marginal mode"
    else:
        central_curve, clabel = q50, "median (50th percentile)"
    qfile = os.path.join(outdir, f"quantiles_{tag}{csuf}.dat")
    np.savetxt(qfile,
               np.column_stack([e_plot, q2, q50, q97, central_curve]),
               delimiter=",", header="Energy,Q2.5,Q50,Q97.5,Qcentral",
               comments="")

    # x-axis frame: entrance c.m. (as computed) or compound-nucleus
    # excitation energy E_x = E_cm + excitation_shift, a fixed offset
    # independent of the model's own (level-declaration) energy_frame
    xshift = spec.model.excitation_shift if plot_frame == "excitation" \
        else 0.0
    x_plot = e_plot + xshift
    xlabel = (r"$E_x$ (MeV)" if plot_frame == "excitation"
             else r"$E_{\rm c.m.}$ (MeV)")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.fill_between(x_plot, q2, q97, color="firebrick", alpha=0.25,
                    label="95% CI (2.5th–97.5th percentile)")
    ax.plot(x_plot, central_curve, color="darkred", lw=1.8,
            label=f"best fit ({clabel})")
    # show only the data inside the plotted window
    sel = (spec.E >= e_plot[0]) & (spec.E <= e_plot[-1])
    ax.errorbar(spec.E[sel] + xshift, spec.Y[sel], yerr=spec.DY[sel],
                fmt="o", color="black", ms=3.5, lw=1, capsize=0,
                label="THM data")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("HOES cross section (arb. units)")
    ax.set_yscale(yscale)
    ax.set_title(f"{spec.name}: posterior quantiles over "
                 f"{flat.shape[0]} samples")
    ax.legend()
    # finer x ticks (energies are the whole point of this plot) plus a
    # light major/minor grid on both axes
    ax.xaxis.set_major_locator(MaxNLocator(nbins=18, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    if yscale == "linear":
        ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.grid(which="major", color="grey", alpha=0.35, linewidth=0.6)
    ax.grid(which="minor", color="grey", alpha=0.15, linewidth=0.35)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "figures",
                             f"{tag}_ensemble{csuf}.png"), dpi=150)
    plt.close(fig)
    return dict(t_plot_s=time.perf_counter() - t_plot0, qfile=qfile,
                pfile=pfile)


def _resolve_options(spec, overrides):
    opts = {**DEFAULTS, **spec.fit_options}
    for k, v in overrides.items():
        if v is not None:
            opts[k] = v
    if opts["moves"] not in MOVE_NAMES:
        raise ValueError(f"moves must be one of {MOVE_NAMES}")
    if opts["init"] not in INIT_NAMES:
        raise ValueError(f"init must be one of {INIT_NAMES}")
    if opts["central"] not in CENTRAL_NAMES:
        raise ValueError(f"central must be one of {CENTRAL_NAMES}")
    if not isinstance(opts["widths"], bool):
        raise ValueError("widths must be true or false")
    if opts["labels"] not in LABEL_NAMES:
        raise ValueError(f"labels must be one of {LABEL_NAMES}")
    if opts["yscale"] not in YSCALE_NAMES:
        raise ValueError(f"yscale must be one of {YSCALE_NAMES}")
    if opts["plot_frame"] not in PLOT_FRAME_NAMES:
        raise ValueError(f"plot_frame must be one of {PLOT_FRAME_NAMES}")
    return opts


def run_fit(config, *, outdir=None, procs=None, quick=False,
            plot_only=False, walkers=None, max_steps=None, thin_by=None,
            moves=None, init=None, seed=None, central=None,
            widths=None, labels=None, yscale=None, plot_frame=None) -> dict:
    """Run the full pipeline for one case; returns the diagnostics dict.

    ``config`` is a YAML config path or an already-built :class:`FitSpec`.
    Keyword arguments override the config's ``fit:`` section (see
    :data:`DEFAULTS`); ``quick`` shrinks everything to a smoke test.
    ``plot_only`` redoes stage 3 from the chain in ``outdir`` (which is
    therefore required) without resampling — equivalent to
    :func:`mrmpy.postprocess.replot`.  ``widths=True`` additionally derives
    the partial-width posteriors from the retained samples (see
    :func:`mrmpy.postprocess.compute_widths` for the standalone version
    and the statistics rationale).

    Returns (and writes to ``<outdir>/results.json``) a dict with keys
    ``name, tag, outdir, walkers, ndim, moves, init, central, thin_by,
    steps_stored, proposals_per_walker, tau_max, ess, posterior_samples,
    best_m2lnp, t_build_s, t_optimize_s, t_sample_s, t_plot_s,
    t_total_s`` (always set), plus ``chi2_trf``/``acceptance``/
    ``converged`` (``None`` in ``plot_only`` mode -- no optimize or
    sampling ran) and ``from_cache`` (``True``/``False`` for a
    config-path run; ``None`` when ``config`` was already a built
    FitSpec, whose table provenance is unknown here).
    """
    emcee, _, _ = _import_mcmc()

    # --- load the spec (timed; detect whether the Coulomb tables were
    # served from the warm disk cache) --------------------------------
    if isinstance(config, FitSpec):
        spec, t_build, from_cache = config, 0.0, None
    else:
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
    key = spec.config_path or f"__mem__:{id(spec)}"
    _SPEC_CACHE[key] = spec

    opts = _resolve_options(spec, dict(
        walkers=walkers, max_steps=max_steps, thin_by=thin_by, moves=moves,
        init=init, seed=seed, central=central, widths=widths,
        labels=labels, yscale=yscale, plot_frame=plot_frame))
    procs = procs if procs else multiprocessing.cpu_count()
    tag = spec.tag
    ndim = len(spec.FREE)
    nwalk = opts["walkers"] if opts["walkers"] else 4 * ndim
    thin_by = 1 if quick else opts["thin_by"]
    max_steps = 100 if quick else opts["max_steps"]
    check_every = 20 if quick else 100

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
    os.makedirs(os.path.join(outdir, "figures"), exist_ok=True)

    print(f"\n=== {spec.name}: {nwalk} walkers, {ndim} free parameters, "
          f"{procs} processes, moves = {opts['moves']}, "
          f"thin_by = {thin_by} " + "=" * 8, flush=True)

    # ---- stage 1: chi-square minimum (TRF), frequentist reference -----
    # pure data residuals, bounded by the prior supports; the informative
    # priors enter the DE search (via log_prob) and the emcee sampling,
    # not this likelihood-only reference fit
    def resid(x):
        return (spec.Y - spec.curve(spec.full(x), spec.E)) / spec.DY

    x0 = spec.INITIAL
    t_opt = 0.0
    chi2_trf = None
    sol = None
    if not plot_only:
        chi2_start = float(np.sum(resid(x0) ** 2))
        t_opt0 = time.perf_counter()
        x_start = x0
        if opts["init"] == "de":
            # global search over the prior box: needs no starting point
            de = optimize.differential_evolution(
                functools.partial(_chi2_for, key),
                bounds=list(zip(spec.LO, spec.HI)), seed=opts["seed"],
                popsize=16, maxiter=10 if quick else 100, tol=1e-6,
                polish=False, workers=procs, updating="deferred")
            x_start = de.x
            print(f"  DE global search: -2 lnP = {de.fun:.3f} "
                  f"({de.nfev} evaluations)", flush=True)
        n_x = len(x_start)
        print(f"  TRF polish: ~{len(spec.E) + 1} residuals x {n_x} "
              f"parameters per Jacobian; up to {100 * n_x} likelihood "
              "calls (progress below)", flush=True)
        sol = optimize.least_squares(resid, x_start,
                                     bounds=(spec.LO, spec.HI),
                                     method="trf", x_scale="jac", verbose=2)
        t_opt = time.perf_counter() - t_opt0
        chi2_trf = float(2 * sol.cost)
        print(f"  TRF minimum: chi2 = {chi2_trf:.3f} "
              f"(from {chi2_start:.3f}) in {t_opt:.0f} s", flush=True)

    # ---- stage 2: sample to convergence, full chain on disk -----------
    backend = emcee.backends.HDFBackend(backend_path)
    t_sample = 0.0
    converged = None
    acceptance = None
    with multiprocessing.Pool(procs) as pool:
        if plot_only:
            run = _load_run(spec, outdir)
        else:
            rng = np.random.default_rng(opts["seed"])
            initial = x0 if opts["init"] == "initial" else sol.x
            p0 = np.clip(initial
                         + spec.MASK * rng.standard_normal((nwalk, ndim)),
                         spec.LO + 1e-9, spec.HI - 1e-9)

            backend.reset(nwalk, ndim)
            sampler = emcee.EnsembleSampler(
                nwalk, ndim, functools.partial(_logprob_for, key),
                moves=_move_set(emcee, opts["moves"]), backend=backend,
                pool=pool)
            old_tau = np.inf
            converged = False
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
                      f"need > {10 * tmax:.0f} stored steps", flush=True)
                converged = (np.all(tau * 10 < sampler.iteration)
                             and dtau < 0.01)
                if converged:
                    break
                old_tau = tau
            t_sample = time.perf_counter() - t_sample0
            # with thin_by, emcee samples the accepted flags once per
            # *stored* step, so acceptance_fraction is already a 0-1
            # fraction of proposals
            acceptance = float(np.mean(sampler.acceptance_fraction))
            run = _retain(spec, sampler.get_chain, sampler.get_log_prob,
                          tau, int(sampler.iteration), nwalk)

        flat, logp = run["flat"], run["logp"]
        tau_max, ess = run["tau_max"], run["ess"]
        steps, nwalk = run["steps"], run["nwalk"]
        if not plot_only:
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

        # ---- stage 3: corner plot, parameter table, posterior band -----
        st3 = _stage3(spec, key, outdir, pool, run, opts["central"],
                      labels=opts["labels"], yscale=opts["yscale"],
                      plot_frame=opts["plot_frame"])

        # ---- optional: partial-width posteriors on the same samples ----
        wres = None
        if opts["widths"]:
            from .postprocess import _widths_impl
            wres = _widths_impl(spec, key, outdir, pool, flat,
                                central=opts["central"],
                                labels=opts["labels"])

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
                   chi2_trf=chi2_trf, steps_stored=steps,
                   proposals_per_walker=steps * thin_by,
                   converged=None if converged is None else bool(converged),
                   tau_max=tau_max, ess=float(ess), acceptance=acceptance,
                   best_m2lnp=float(-2 * logp.max()),
                   posterior_samples=int(flat.shape[0]),
                   t_build_s=t_build, from_cache=from_cache,
                   t_optimize_s=t_opt, t_sample_s=t_sample,
                   t_plot_s=t_plot, t_total_s=total,
                   widths_files=wres["files"] if wres else None)
    with open(os.path.join(outdir, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    return results
