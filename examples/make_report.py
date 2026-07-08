"""Assemble the final production report from the saved timing JSONs.

Reads ``examples/cache_build_times.json`` (written by
``build_cache.py``), ``examples/benchmark_results.json`` (written by
``benchmark_mrmpy.py`` -- the synthetic, single-process component
benchmark: forward-model cost, optimizer comparison, a short emcee
throughput probe) and every ``examples/production_*.json`` (written by
``run_example.py`` -- the real, run-to-convergence result, one file per
case or one merged file), and writes a self-contained markdown report to
``REPORT.md`` at the repo root: per-stage timings, convergence
diagnostics, the grand total including the one-off cache build, and the
corner/posterior-band figures. Each case section shows the synthetic
throughput probe (if benchmarked) directly above the real converged run
(if one was made) for the same case, rather than trying to extrapolate
one from the other -- production runs don't even record ``--procs``, so
that extrapolation can't be done reliably; showing both real
measurements side by side is the honest alternative.

    python examples/make_report.py
"""

from __future__ import annotations

import argparse
import glob
import json
import multiprocessing
import os
import platform
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def fmt_s(x) -> str:
    if x is None:
        return "--"
    if x >= 90:
        return f"{x:.0f} s ({x / 60:.1f} min)"
    return f"{x:.1f} s"


# benchmark_mrmpy.py's bench_frequentist() keys -> report labels
_FREQ_LABELS = {
    "lsq_trf": "TRF (start)",
    "lsq_trf_perturbed": "TRF (perturbed start)",
    "nelder_mead": "Nelder-Mead",
    "diff_evolution": "differential evolution",
}


def _bench_lines(tag, b):
    """Markdown lines for one case's synthetic component benchmark (``b`` is
    ``benchmark_results.json``'s per-case dict: ``model``/``frequentist``/
    ``mcmc``, as written by ``benchmark_mrmpy.py``)."""
    mdl, mc = b["model"], b["mcmc"]
    lines = ["### Component benchmark (synthetic, single process)\n"]
    lines.append("| forward model | |")
    lines.append("|---|---|")
    lines.append(f"| grid points / levels (free params) / data points | "
                 f"{mdl['grid_points']} / {mdl['n_levels']} "
                 f"({mdl['n_free']}) / {mdl['n_data']} |")
    lines.append(f"| build (warm cache) | {fmt_s(mdl['build_warm_s'])} |")
    lines.append(f"| unsmeared / predict / log_prob | "
                 f"{mdl['t_unsmeared_ms']:.2f} ms / "
                 f"{mdl['t_predict_ms']:.2f} ms / "
                 f"{mdl['t_logprob_ms']:.2f} ms |")
    lines.append(f"| chi2 at start | {mdl['chi2_start']:.2f} |")
    lines.append("")
    lines.append("| optimizer | chi2 | calls | time |")
    lines.append("|---|---|---|---|")
    for key, label in _FREQ_LABELS.items():
        f = b["frequentist"][key]
        lines.append(f"| {label} | {f['chi2']:.2f} | {f['nfev']} | "
                     f"{fmt_s(f['time_s'])} |")
    lines.append("")
    lines.append("| emcee throughput probe (short, *not* a converged run) | |")
    lines.append("|---|---|")
    lines.append(f"| walkers x steps (x thin_by) | {mc['walkers']} x "
                 f"{mc['steps']} (x{mc['thin_by']}) |")
    lines.append(f"| wall time / ms per likelihood call | "
                 f"{fmt_s(mc['time_s'])} / {mc['ms_per_likelihood']:.2f} ms |")
    acc = f"{mc['acceptance']:.2f}" if mc["acceptance"] is not None else "--"
    lines.append(f"| acceptance / tau_max (est.) / ESS/s | {acc} / "
                 f"{mc['tau_max']:.1f} / {mc['ess_per_s']:.1f} |")
    lines.append("")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "REPORT.md"))
    ap.add_argument("runs", nargs="*", metavar="RUN",
                    help="`mrmpy fit` output directories (or their "
                         "results.json files) to include; legacy "
                         "examples/production_*.json files are picked up "
                         "automatically")
    args = ap.parse_args()

    cache = {}
    cache_file = os.path.join(HERE, "cache_build_times.json")
    if os.path.exists(cache_file):
        with open(cache_file) as f:
            cache = json.load(f)

    prod = {}
    # legacy multi-case files written by the old run_example.py
    for path in sorted(glob.glob(os.path.join(HERE, "production_*.json"))):
        with open(path) as f:
            prod.update(json.load(f))
    # per-run results.json files written by `mrmpy fit` (one case each)
    for run in args.runs:
        path = run if run.endswith(".json") else os.path.join(
            run, "results.json")
        with open(path) as f:
            r = json.load(f)
        prod[r.get("tag", os.path.basename(os.path.dirname(path)))] = r

    bench = {}
    bench_file = os.path.join(HERE, "benchmark_results.json")
    if os.path.exists(bench_file):
        with open(bench_file) as f:
            bench = json.load(f).get("cases", {})

    if not prod and not cache and not bench:
        raise SystemExit("nothing to report: run build_cache.py, "
                         "benchmark_mrmpy.py and/or `mrmpy fit` first "
                         "(pass fit output directories as arguments)")

    # report every case tag that shows up in any timing file, in a stable
    # order -- data-driven so this works whether 1 or N cases were
    # actually run, with no hardcoded case list to keep in sync
    ORDER = sorted(set(cache) | set(prod) | set(bench))

    import emcee
    import numpy
    import scipy

    import mrmpy

    lines = []
    lines.append("# mrmpy production run report\n")
    lines.append(f"Generated {time.strftime('%Y-%m-%d %H:%M')} on "
                 f"{platform.node()} ({platform.platform()}, "
                 f"{multiprocessing.cpu_count()} CPUs), Python "
                 f"{platform.python_version()}, numpy {numpy.__version__}, "
                 f"scipy {scipy.__version__}, emcee {emcee.__version__}, "
                 f"mrmpy {mrmpy.__version__}.\n")

    if cache:
        lines.append("## One-off Coulomb/Bessel table cache build\n")
        lines.append("| case | wall time | measured |")
        lines.append("|---|---|---|")
        for tag in ORDER:
            if tag in cache:
                c = cache[tag]
                kind = "cold build" if c["cold"] else "warm cache load"
                lines.append(f"| {tag} | {fmt_s(c['t_build_s'])} | {kind} |")
        cache_total = sum(c["t_build_s"] for c in cache.values())
        lines.append(f"| **total** | **{fmt_s(cache_total)}** | |")
        lines.append("")
    else:
        cache_total = 0.0
        lines.append("*(no cache_build_times.json found -- cache build "
                     "not timed)*\n")

    grand = cache_total
    for tag in ORDER:
        if tag not in prod and tag not in bench:
            continue
        name = prod[tag]["name"] if tag in prod else bench[tag]["name"]
        lines.append(f"## {name}\n")

        if tag in bench:
            lines.extend(_bench_lines(tag, bench[tag]))

        if tag not in prod:
            continue
        r = prod[tag]
        cache_t = cache.get(tag, {}).get("t_build_s")
        lines.append("### Production run (real, run to convergence)\n")
        lines.append("| | |")
        lines.append("|---|---|")
        lines.append(f"| walkers x free parameters | {r['walkers']} x "
                     f"{r['ndim']} |")
        lines.append(f"| moves / walker init | {r['moves']} / "
                     f"{r['init']} values |")
        lines.append(f"| stored steps (thin_by) | {r['steps_stored']} "
                     f"(x{r['thin_by']} = {r['proposals_per_walker']} "
                     f"proposals/walker) |")
        lines.append(f"| converged (tau x 10, dtau < 1%) | "
                     f"{r['converged']} |")
        lines.append(f"| tau_max / ESS / acceptance | {r['tau_max']:.1f} / "
                     f"{r['ess']:.0f} / "
                     + (f"{r['acceptance']:.2f} |" if r["acceptance"]
                        is not None else "-- |"))
        lines.append("| chi2 TRF minimum / best -2 lnP sampled | "
                     + (f"{r['chi2_trf']:.2f}" if r["chi2_trf"]
                        is not None else "--")
                     + f" / {r['best_m2lnp']:.2f} |")
        lines.append(f"| posterior samples (after burn/thin) | "
                     f"{r['posterior_samples']} |")
        lines.append(f"| optimize / sample / plots | "
                     f"{fmt_s(r['t_optimize_s'])} / "
                     f"{fmt_s(r['t_sample_s'])} / {fmt_s(r['t_plot_s'])} |")
        lines.append(f"| **total, warm cache** | "
                     f"**{fmt_s(r['t_total_s'])}** |")
        if cache_t is not None:
            lines.append(f"| **total incl. its cache build** | "
                         f"**{fmt_s(r['t_total_s'] + cache_t)}** |")
        lines.append("")
        lines.append(f"![{tag} corner](examples/figures/{tag}_corner.png)")
        lines.append(f"![{tag} posterior band]"
                     f"(examples/figures/{tag}_ensemble.png)")
        lines.append("")
        grand += r["t_total_s"]

    lines.append("## Grand total\n")
    lines.append(f"Cache build ({fmt_s(cache_total)}) + "
                 + " + ".join(f"{t} ({fmt_s(prod[t]['t_total_s'])})"
                              for t in ORDER if t in prod)
                 + f" = **{fmt_s(grand)}** from a blank machine to all "
                 "posteriors, corner plots and cross-section bands.\n")
    if bench:
        lines.append("(the component-benchmark tables above are a "
                     "synthetic, single-process, short-chain measurement "
                     "for context -- they are not counted in this total.)\n")

    out = os.path.abspath(args.out)
    with open(out, "w") as f:
        f.write("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
