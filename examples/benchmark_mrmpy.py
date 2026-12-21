"""Complete performance benchmark of mrmpy across the example cases.

For every reaction case under ``examples/cases/`` (auto-discovered, same
mechanism as ``mrmpy fit`` -- see ``--case`` below), this script
measures:

1. model construction time (warm disk cache) and forward-model cost:
   raw cross section on the grid, smeared model at the data energies,
   and the full chi-square/log-probability call used in fits;

2. frequentist fits of the same likelihood (same forward model, data,
   bounds and starting points):
     * scipy.optimize.least_squares  (Trust Region Reflective, bounded,
       numerical Jacobian) from the reference values and from a
       perturbed start, with 1-sigma errors from the J^T J covariance;
     * scipy.optimize.minimize Nelder-Mead (derivative-free, bounded);
     * scipy.optimize.differential_evolution (global, bounded);

3. an emcee run on the identical log-probability: wall time, step
   rate, acceptance fraction, integrated autocorrelation time and
   effective samples per second. This chain is deliberately short
   (``--steps``/``--thin-by`` default to 300/1) -- it measures sampler
   *throughput* (cost per step, per likelihood call), not a converged
   posterior. For the complete, run-to-convergence result -- with real
   end-to-end wall time, corner plot and posterior cross-section band --
   use ``mrmpy fit`` instead.

Everything runs serially (no multiprocessing) so the numbers are
directly comparable.  Results are printed and saved to JSON, keyed by
case tag (the same key the production ``production_*.json`` uses,
so ``make_report.py`` can join the two by tag).

Run (with warm Coulomb-table caches; see the fit_* examples):

    python examples/benchmark_mrmpy.py [--case <tag> ...] [--quick] [--out results.json]

With no ``--case``, every discovered case is benchmarked (the boilerplate
``template`` case is skipped, same convention as ``--case
all`` of ``mrmpy fit``) -- so this script works unmodified whether the tree has every
example case or, as in the public release, just the shipped ones.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import sys
import time

import emcee
import numpy as np
import scipy
from scipy import optimize

import mrmpy

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXCLUDE_FROM_ALL = {"template"}  # boilerplate skeleton, not a real reaction


def _discover_cases():
    """``{tag: yaml path}`` for every case config under ``cases/*.yaml``."""
    return {os.path.splitext(os.path.basename(p))[0]: p
            for p in glob.glob(os.path.join(_HERE, "cases", "*.yaml"))}


def _timed_load(path):
    """Load a case YAML and return its FitSpec, timing the load (which
    builds/loads the model)."""
    t0 = time.perf_counter()
    spec = mrmpy.load_config(path)
    return spec, time.perf_counter() - t0


def _predict(fit):
    """Model curves of every data-bearing dataset at ``theta``, so the
    timing covers the same problem the fits solve."""
    return lambda theta: [fit.curve(theta, ds.E, i)
                          for i, ds in enumerate(fit.datasets)
                          if ds.Y is not None]


def _build_cases(tags, modules, steps, thin_by):
    """Import each requested case tag and assemble its ``CASES`` entry.

    ``walkers`` defaults to ``4 * ndim`` (as in ``mrmpy fit``);
    ``steps``/``thin_by`` are the same for every case, overridable with
    ``--steps``/``--thin-by`` (default: 300/1 -- a short, unthinned probe
    sized to measure sampler throughput, deliberately decoupled from
    ``mrmpy fit``'s production ``--max-steps``/``--thin-by``
    defaults, which run to actual convergence instead). Any case module
    is benchmarked with these defaults; no registration is required.
    """
    cases = []
    for tag in tags:
        fit, build_s = _timed_load(modules[tag])
        ndim = len(fit.FREE)
        cases.append(dict(name=fit.name, tag=tag, fit=fit,
                          predict=_predict(fit), build_s=build_s,
                          walkers=max(4 * ndim, 8), steps=steps,
                          thin_by=thin_by))
    return cases


def time_call(f, target_s=2.0):
    """Mean wall time per call, auto-choosing the repeat count."""
    f()  # warm-up
    t0 = time.perf_counter()
    f()
    dt = time.perf_counter() - t0
    n = max(3, min(500, int(target_s / max(dt, 1e-9))))
    t0 = time.perf_counter()
    for _ in range(n):
        f()
    return (time.perf_counter() - t0) / n


def bench_model(case):
    fit = case["fit"]
    m = fit.model
    th = fit.theta_full
    x0 = th[fit.FREE_IDX]
    res = {
        "grid_points": int(m.e_grid.size),
        "n_levels": sum(len(g.levels) for g in m.groups),
        "n_free": int(len(fit.FREE)),
        "n_data": int(sum(len(ds.E) for ds in fit.datasets
                              if ds.Y is not None)),
        "build_warm_s": case["build_s"],
        "t_unsmeared_ms": 1e3 * time_call(lambda: m.unsmeared(th[:m.n_params])),
        "t_predict_ms": 1e3 * time_call(lambda: case["predict"](th)),
        "t_logprob_ms": 1e3 * time_call(lambda: fit.log_prob(x0)),
        "chi2_start": float(-2 * fit.log_prob(x0)),
    }
    return res


def _counted(f):
    def g(x):
        g.n += 1
        return f(x)
    g.n = 0
    return g


def bench_frequentist(case, quick=False):
    fit = case["fit"]
    if any(ds.Y is not None and ds.likelihood != "gaussian"
           for ds in fit.datasets):
        print("  frequentist fits skipped: a non-Gaussian dataset has no "
              "chi-square residual", flush=True)
        return {}
    LO, HI = fit.LO, fit.HI
    x0 = fit.INITIAL.copy()
    rng = np.random.default_rng(7)
    x0p = np.clip(x0 * (1 + 0.10 * rng.standard_normal(x0.size)),
                  LO + 1e-9, HI - 1e-9)

    def resid(x):
        return fit.residuals(x)  # every Gaussian data-bearing dataset

    def chi2(x):
        return float(np.sum(resid(x) ** 2))

    out = {}

    # -- least squares (TRF, bounded), reference + perturbed start ------
    for tag, start in (("lsq_trf", x0), ("lsq_trf_perturbed", x0p)):
        r = _counted(resid)
        t0 = time.perf_counter()
        sol = optimize.least_squares(
            r, start, bounds=(LO, HI), method="trf", x_scale="jac",
            max_nfev=30 if quick else None)
        dt = time.perf_counter() - t0
        # 1-sigma errors from the Gauss-Newton covariance (J^T J)^-1
        try:
            cov = np.linalg.inv(sol.jac.T @ sol.jac)
            sigma = np.sqrt(np.diag(cov)).tolist()
        except np.linalg.LinAlgError:
            sigma = None
        out[tag] = dict(time_s=dt, nfev=r.n, chi2=2 * sol.cost,
                        success=bool(sol.success), sigma=sigma,
                        x=sol.x.tolist())

    # -- Nelder-Mead (derivative-free, bounded) -------------------------
    c = _counted(chi2)
    t0 = time.perf_counter()
    sol = optimize.minimize(
        c, x0p, method="Nelder-Mead", bounds=list(zip(LO, HI)),
        options=dict(maxfev=50 if quick else 3000, xatol=1e-6,
                     fatol=1e-8))
    out["nelder_mead"] = dict(time_s=time.perf_counter() - t0, nfev=c.n,
                              chi2=float(sol.fun), success=bool(sol.success))

    # -- differential evolution (global, bounded) -----------------------
    c = _counted(chi2)
    t0 = time.perf_counter()
    sol = optimize.differential_evolution(
        c, bounds=list(zip(LO, HI)), seed=11, polish=True,
        maxiter=2 if quick else 30, popsize=8, tol=1e-8)
    out["diff_evolution"] = dict(time_s=time.perf_counter() - t0, nfev=c.n,
                                 chi2=float(sol.fun),
                                 success=bool(sol.success))
    return out


def bench_mcmc(case, quick=False):
    fit = case["fit"]
    ndim = len(fit.FREE)
    nwalk = max(case["walkers"], 2 * ndim + 2)
    nstep = 40 if quick else case["steps"]
    thin_by = 1 if quick else case["thin_by"]
    x0 = fit.INITIAL
    rng = np.random.default_rng(42)
    p0 = np.clip(x0 + fit.MASK * rng.standard_normal((nwalk, ndim)),
                 fit.LO + 1e-9, fit.HI - 1e-9)

    sampler = emcee.EnsembleSampler(nwalk, ndim, fit.log_prob)
    t0 = time.perf_counter()
    sampler.run_mcmc(p0, nstep, thin_by=thin_by, progress=False)
    dt = time.perf_counter() - t0

    # with thin_by, emcee still evaluates the likelihood once per proposal
    # (nstep * thin_by of them), even though only nstep steps are stored
    n_like = nwalk * (nstep * thin_by + 1)
    try:
        tau = float(np.max(sampler.get_autocorr_time(quiet=True, tol=0)))
    except Exception:
        tau = float("nan")
    ess = nwalk * nstep / tau if tau == tau and tau > 0 else float("nan")
    burn = min(nstep // 2, int(3 * tau) if tau == tau else nstep // 2)
    flat = sampler.get_chain(discard=burn, flat=True)
    logp = sampler.get_log_prob(discard=burn, flat=True)
    half_width = (np.percentile(flat, 84, axis=0)
                  - np.percentile(flat, 16, axis=0)) / 2
    return dict(walkers=nwalk, steps=nstep, thin_by=thin_by, time_s=dt,
                likelihood_calls=n_like,
                ms_per_likelihood=1e3 * dt / n_like,
                steps_per_s=nstep / dt,
                proposals_per_s=nstep * thin_by / dt,
                acceptance=float(np.mean(sampler.acceptance_fraction)),
                tau_max=tau, ess=ess,
                ess_per_s=ess / dt if ess == ess else float("nan"),
                chi2_best=float(-2 * logp.max()),
                mcmc_sigma=half_width.tolist())


def main():
    available = _discover_cases()
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", nargs="+", default=None,
                    help="case tag(s) to benchmark, e.g. --case mycase (default: "
                         "every discovered case except 'template'). "
                         "Available: " + ", ".join(sorted(available)))
    ap.add_argument("--steps", type=int, default=300,
                    help="emcee stored steps per case (default: 300 -- a "
                         "short throughput probe, not a converged run; "
                         "ignored with --quick)")
    ap.add_argument("--thin-by", type=int, default=1,
                    help="emcee thin_by per case (default: 1, i.e. no "
                         "thinning; ignored with --quick)")
    ap.add_argument("--quick", action="store_true",
                    help="tiny settings, just to check the script runs")
    ap.add_argument("--out", default="benchmark_results.json")
    args = ap.parse_args()

    if args.case:
        unknown = [t for t in args.case if t not in available]
        if unknown:
            ap.error(f"unknown case(s) {unknown}; available: "
                     + ", ".join(sorted(available)))
        tags = args.case
    else:
        tags = sorted(t for t in available if t not in _EXCLUDE_FROM_ALL)
        if not tags:
            ap.error("no case modules found under examples/cases/")
    CASES = _build_cases(tags, available, args.steps, args.thin_by)

    results = {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "emcee": emcee.__version__,
        "mrmpy": mrmpy.__version__,
        "quick": args.quick,
        "cases": {},
    }

    for case in CASES:
        name = case["name"]
        print(f"\n=== {name} " + "=" * (60 - len(name)), flush=True)
        r = {"model": bench_model(case)}
        mdl = r["model"]
        print(f"  grid {mdl['grid_points']} pts, {mdl['n_levels']} levels, "
              f"{mdl['n_free']} free params, {mdl['n_data']} data points",
              flush=True)
        print(f"  build (warm cache) {mdl['build_warm_s']:.2f} s | "
              f"unsmeared {mdl['t_unsmeared_ms']:.2f} ms | "
              f"predict {mdl['t_predict_ms']:.2f} ms | "
              f"log_prob {mdl['t_logprob_ms']:.2f} ms | "
              f"chi2_start {mdl['chi2_start']:.2f}", flush=True)

        r["frequentist"] = bench_frequentist(case, args.quick)
        for tag, f in r["frequentist"].items():
            print(f"  {tag:>18s}: chi2 = {f['chi2']:.4f}  "
                  f"nfev = {f['nfev']:5d}  t = {f['time_s']:.2f} s",
                  flush=True)

        r["mcmc"] = bench_mcmc(case, args.quick)
        mc = r["mcmc"]
        print(f"  {'emcee':>18s}: chi2 = {mc['chi2_best']:.4f}  "
              f"calls = {mc['likelihood_calls']}  t = {mc['time_s']:.2f} s  "
              f"acc = {mc['acceptance']:.2f}  tau = {mc['tau_max']:.1f}  "
              f"ESS/s = {mc['ess_per_s']:.1f}", flush=True)

        # keyed by tag (not the display name) so make_report.py can join
        # this against production_*.json, which are keyed by tag
        results["cases"][case["tag"]] = {**r, "name": name}

    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
