"""The ``mrmpy`` command line: YAML-config-driven THM fits.

::

    mrmpy normalize case.yaml            # once: anchor N to a reference
    mrmpy fit case.yaml [case2.yaml ...] # optimize + sample + plots

``mrmpy fit`` accepts several configs (each gets its own output
directory) and keeps going if one case fails.  Flags override the
config's ``fit:`` section; see ``mrmpy fit --help``.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys

from ._yamledit import LEVEL_TOL, TargetExistsError
from .config import (CENTRAL_NAMES, INIT_NAMES, LABEL_NAMES, MOVE_NAMES,
                     PLOT_FRAME_NAMES, YSCALE_NAMES)


def _ref_level(s):
    """argparse type for --ref-levels: an int index, or the literal 'all'."""
    if s.strip().lower() == "all":
        return "all"
    return int(s)


def _dataset_selector(s):
    """argparse type for --dataset: a CLI-only convenience coercion, NOT
    the same rule ``FitSpec._resolve_dataset`` applies to a Python-API
    ``int``/``str`` argument.  On the command line there is no way to
    pass an actual ``int``, so a digit-only string is coerced to a
    position (``--dataset 1`` -> index ``1``) and anything else is left
    as a label string; from Python, call
    ``anchor_normalization(..., dataset=1)`` for a position and
    ``dataset="1"`` for the (unusual) label literally named ``"1"``."""
    try:
        return int(s)
    except ValueError:
        return s


def _add_plot_options(parser):
    """The plot-appearance options shared by ``fit`` and ``plot``."""
    parser.add_argument("--yscale", default=None, choices=list(YSCALE_NAMES),
                        help="y-axis scale for the posterior-ensemble "
                             "cross-section plot (default: linear)")
    parser.add_argument("--plot-frame", default=None,
                        choices=list(PLOT_FRAME_NAMES),
                        help="x-axis energy frame for the posterior-ensemble "
                             "cross-section plot: entrance c.m. (default) or "
                             "compound-nucleus excitation energy")
    parser.add_argument("--plot-levels", action="store_true", default=None,
                        help="overlay each declared level's energy posterior "
                             "(grey dotted line at the marginal mode, shaded "
                             "95%% CI) on the posterior-ensemble cross-section "
                             "plot(s)")


def _build_parser():
    ap = argparse.ArgumentParser(
        prog="mrmpy", description="Modified R-matrix THM fits from a "
        "YAML config (see examples/cases/template.yaml)")
    sub = ap.add_subparsers(dest="command", required=True)

    fit = sub.add_parser(
        "fit", help="run the full pipeline: optimize -> emcee -> plots")
    fit.add_argument("configs", nargs="+", metavar="config.yaml",
                     help="one or more YAML case configs")
    fit.add_argument("--outdir", default=None,
                     help="output directory (single config only; default: "
                          "a fresh <tag>_<n> directory per case, so runs "
                          "never overwrite each other)")
    fit.add_argument("--overwrite", action="store_true",
                     help="replace an existing chain in --outdir instead "
                          "of refusing")
    fit.add_argument("--procs", type=int, default=None,
                     help="pool size for likelihood/curve evaluations "
                          "(default: all cores)")
    fit.add_argument("--walkers", type=int, default=None,
                     help="number of walkers (default: 4 x ndim)")
    fit.add_argument("--max-steps", type=int, default=None,
                     help="cap on *stored* steps per walker")
    fit.add_argument("--thin-by", type=int, default=None,
                     help="store every thin_by-th step (emcee thin_by)")
    fit.add_argument("--tau-factor", type=int, default=None,
                     help="convergence gate: require tau * tau_factor < "
                          "stored steps (default 10; emcee recommends 50)")
    fit.add_argument("--moves", default=None, choices=list(MOVE_NAMES),
                     help="emcee move set (default: StretchMove)")
    fit.add_argument("--init", default=None, choices=list(INIT_NAMES),
                     help="walker-ball centre: the config's declared "
                          "values (default), the TRF minimum, or a "
                          "differential-evolution global search")
    fit.add_argument("--skip-trf", action="store_true", default=None,
                     help="skip the stage-1 TRF least-squares polish "
                          "entirely (chi2_trf stays unset); its "
                          "single-process finite-difference Jacobian "
                          "scales poorly past ~O(100) free parameters. "
                          "Incompatible with --init trf")
    fit.add_argument("--seed", type=int, default=None,
                     help="random seed for the DE search and walker ball")
    fit.add_argument("--central", default=None,
                     choices=list(CENTRAL_NAMES),
                     help="central estimate for tables/curves (default: "
                          "median)")
    fit.add_argument("--widths", action="store_true", default=None,
                     help="also derive the partial-width posterior PDFs "
                          "from the retained samples (equivalent to "
                          "running `mrmpy widths` on the finished run)")
    fit.add_argument("--labels", default=None, choices=list(LABEL_NAMES),
                     help="corner-plot axis labels: parameter names "
                          "(plain, default) or publication LaTeX "
                          "(tex: E/gamma/Gamma/C^2 with J^pi subscripts)")
    _add_plot_options(fit)
    fit.add_argument("--quick", action="store_true",
                     help="tiny settings, just to check the setup runs")

    plot = sub.add_parser(
        "plot", help="regenerate plots/tables from a saved chain, "
        "without resampling")
    plot.add_argument("config", metavar="config.yaml")
    plot.add_argument("--outdir", required=True,
                      help="output directory of the previous run "
                           "(holding chain_<tag>_prod.h5)")
    plot.add_argument("--procs", type=int, default=None)
    plot.add_argument("--central", default=None,
                      choices=list(CENTRAL_NAMES),
                      help="central estimate for tables/curves")
    plot.add_argument("--labels", default=None, choices=list(LABEL_NAMES),
                      help="corner-plot axis labels: plain (default) or "
                           "publication LaTeX (tex)")
    _add_plot_options(plot)

    wid = sub.add_parser(
        "widths", help="derive the partial-width (and bound-channel "
        "ANC^2) posterior PDFs from a saved chain, by transforming "
        "every retained sample")
    wid.add_argument("config", metavar="config.yaml")
    wid.add_argument("--outdir", required=True,
                     help="output directory of the previous run "
                          "(holding chain_<tag>_prod.h5)")
    wid.add_argument("--procs", type=int, default=None)
    wid.add_argument("--central", default=None,
                     choices=list(CENTRAL_NAMES),
                     help="central estimate for the summary table")
    wid.add_argument("--exact", action="store_true",
                     help="use the exact mpmath penetrability/shift per "
                          "sample instead of the fast spline tables "
                          "(slow; for final published numbers)")
    wid.add_argument("--labels", default=None, choices=list(LABEL_NAMES),
                     help="corner-plot axis labels: plain (default) or "
                          "publication LaTeX (tex)")

    imp = sub.add_parser(
        "import-azure2", help="build/refresh a case YAML's pairs, levels "
        "(J^pi, energy) and reaction entrance/exit from an AZURE2 "
        "project file")
    imp.add_argument("azr", metavar="project.azr")
    imp.add_argument("-o", "--out", default=None, metavar="FILE",
                     help="output YAML (default: same basename as the "
                          ".azr)")
    imp.add_argument("--force", action="store_true",
                     help="overwrite an existing target without prompting")

    upd = sub.add_parser(
        "update-par-azr2out", help="transcribe AZURE2 parameters.out "
        "(level energies, reduced-width amplitudes) into an existing "
        "case YAML")
    upd.add_argument("parameters", metavar="parameters.out")
    upd.add_argument("config", metavar="case.yaml")
    upd.add_argument("--out", default=None, metavar="FILE",
                     help="write here instead of overwriting the config")
    upd.add_argument("--tol", type=float, default=LEVEL_TOL,
                     help="level energy match tolerance in MeV "
                          f"(default: {LEVEL_TOL})")
    upd.add_argument("--prior-frac", type=float, default=None,
                     help="recompute each updated width prior's sigma as "
                          "|value|*FRAC + floor (default: keep the "
                          "existing sigma/bounds, only re-centre); also "
                          "sets the sigma fraction for a brand-new "
                          "default prior on a width that has none yet "
                          "(default: 0.5)")
    upd.add_argument("--prior-floor", type=float, default=0.0,
                     help="floor added to the rescaled/default sigma "
                          "(with --prior-frac, or always for a "
                          "brand-new default prior)")
    upd.add_argument("--energy-prior-sigma", type=float, default=None,
                     help="sigma (MeV) for a brand-new, narrow default "
                          "prior on a level energy that has none yet "
                          "(default: --tol)")
    upd.add_argument("--azr", default=None, metavar="FILE.azr",
                     help="resolve AZURE2's R->pair mapping exactly from "
                          "this project file's own per-pair kinematics, "
                          "instead of assuming pairs: declaration order "
                          "matches R numbering (default: positional, "
                          "cross-checked against parameters.out's own "
                          "l/s per R where possible)")

    mc = sub.add_parser(
        "update-par-azr2mcmc", help="copy an AZURE2+emcee posterior "
        "chain's marginal mean/std into a case YAML's priors")
    mc.add_argument("chain", metavar="chain.h5")
    mc.add_argument("config", metavar="case.yaml")
    mc.add_argument("--azr", default=None, metavar="FILE.azr",
                    help="reconstruct column labels from this project "
                         "file (default: --labels must be given instead)")
    mc.add_argument("--labels", nargs="+", default=None,
                    help="explicit column labels, overriding --azr "
                         "reconstruction")
    mc.add_argument("--out", default=None, metavar="FILE",
                    help="write here instead of overwriting the config")
    mc.add_argument("--tol", type=float, default=LEVEL_TOL,
                    help="level energy match tolerance in MeV "
                         f"(default: {LEVEL_TOL})")
    mc.add_argument("--discard", type=int, default=0)
    mc.add_argument("--thin", type=int, default=1)

    try:    # optional config-conversion tool (not in every distribution)
        from .migrate import add_cli_command
    except ImportError:
        add_cli_command = None
    if add_cli_command is not None:
        add_cli_command(sub)

    calc = sub.add_parser(
        "calculate", help="evaluate 'predictions:' segments (AZURE2-style "
        "\"segments without data\") over a saved posterior chain, as an "
        "ensemble of curves")
    calc.add_argument("config", metavar="config.yaml")
    calc.add_argument("--chain", required=True, metavar="chain.h5",
                      help="the posterior chain to evaluate (an emcee "
                           "HDFBackend file from a previous `mrmpy fit`)")
    seg_group = calc.add_mutually_exclusive_group()
    seg_group.add_argument("--segment", action="append", default=None,
                           metavar="LABEL",
                           help="a declared 'predictions:' label to "
                                "evaluate (repeatable; give at least one, "
                                "or use --all)")
    seg_group.add_argument("--all", action="store_true",
                           help="evaluate every declared 'predictions:' "
                                "segment")
    calc.add_argument("-o", "--out", default=None, metavar="OUT.h5",
                      help="output HDF5 (default: "
                           "<config-basename>_predictions.h5)")
    calc.add_argument("--force", action="store_true",
                      help="overwrite an existing output file without "
                           "prompting")
    calc.add_argument("--procs", type=int, default=None,
                      help="pool size for per-sample curve evaluations "
                           "(default: all cores)")
    thin_group = calc.add_mutually_exclusive_group()
    thin_group.add_argument("--thin", type=int, default=None,
                            help="keep every thin-th tau-retained sample")
    thin_group.add_argument("--max-samples", type=int, default=None,
                            help="randomly subsample down to this many "
                                 "tau-retained samples")
    calc.add_argument("--seed", type=int, default=None,
                      help="random seed for the --max-samples subsample")
    calc.add_argument("--central", default="median",
                      choices=list(CENTRAL_NAMES),
                      help="central estimate per segment/energy point "
                           "(default: median)")
    calc.add_argument("--frame", default="cm", choices=list(PLOT_FRAME_NAMES),
                      help="primary energy axis in the output: entrance "
                           "c.m. (default) or compound-nucleus excitation "
                           "(both are always stored)")
    calc.add_argument("--exact", action="store_true",
                      help="force a covering-grid rebuild and evaluate "
                           "exactly at each segment's energies, even for "
                           "an in-range segment (instead of interpolating "
                           "the fit grid's own curve)")

    norm = sub.add_parser(
        "normalize", help="anchor the dataset normalization N to the "
        "literature reference resonance(s)")
    norm.add_argument("config", metavar="config.yaml")
    norm.add_argument("--ref-levels", type=_ref_level, nargs="+",
                      default=None,
                      help="flat indices of the reference level(s), or "
                           "'all' to treat every declared level as a "
                           "reference (default: the config's "
                           "normalization_anchor)")
    norm.add_argument("--window", type=float, nargs=2, default=None,
                      metavar=("LO", "HI"),
                      help="energy window (MeV) dominated by the "
                           "reference (default: normalization_anchor)")
    norm.add_argument("--plot", default=None, metavar="OUT.png",
                      help="write the diagnostic figure here")
    norm.add_argument("--dataset", type=_dataset_selector, default=None,
                      metavar="LABEL|INDEX",
                      help="which dataset to anchor (label or position; "
                           "default: auto-select the one hoes dataset, "
                           "erroring if several are declared)")
    return ap


def _cmd_fit(args) -> int:
    from .fit import run_fit

    if args.outdir is not None and len(args.configs) > 1:
        print("--outdir is only valid with a single config (each case "
              "would overwrite the previous one)", file=sys.stderr)
        return 2
    results, failed = {}, {}
    for cfg in args.configs:
        try:
            r = run_fit(cfg, outdir=args.outdir, procs=args.procs,
                        quick=args.quick,
                        overwrite=args.overwrite,
                        walkers=args.walkers, max_steps=args.max_steps,
                        thin_by=args.thin_by, tau_factor=args.tau_factor,
                        moves=args.moves,
                        init=args.init, seed=args.seed,
                        central=args.central, widths=args.widths,
                        labels=args.labels, yscale=args.yscale,
                        plot_frame=args.plot_frame,
                        plot_levels=args.plot_levels,
                        skip_trf=args.skip_trf)
            results[r["tag"]] = r
        except Exception as exc:  # noqa: BLE001 - batch driver, keep going
            failed[cfg] = str(exc)
            print(f"  *** FAILED {cfg}: {exc}", flush=True)

    print("\n" + "=" * 70)
    print(f"{'case':12s} {'optimize':>9s} {'sample':>9s} {'plots':>7s} "
          f"{'TOTAL':>8s} {'tau':>7s} {'ESS':>7s}  converged")
    for tag, r in results.items():
        t_o = f"{r['t_optimize_s']:.0f} s"
        print(f"{r['name']:12s} {t_o:>9s} {r['t_sample_s']:>7.0f} s "
              f"{r['t_plot_s']:>5.0f} s {r['t_total_s']:>6.0f} s "
              f"{r['tau_max']:>7.1f} {r['ess']:>7.0f}  {r['converged']}")
        print(f"{'':12s} -> {r['outdir']}")
    for cfg, msg in failed.items():
        print(f"{cfg}: FAILED: {msg}")
    return 1 if failed else 0


def _run_guarded(label, fn) -> int:
    """Call ``fn()``; on any exception print a one-line failure to stderr
    and return 1, else return 0."""
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - CLI boundary, clean message
        print(f"*** FAILED {label}: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_plot(args) -> int:
    from .postprocess import replot

    return _run_guarded(args.config, lambda: replot(
        args.config, outdir=args.outdir, procs=args.procs,
        central=args.central, labels=args.labels, yscale=args.yscale,
        plot_frame=args.plot_frame, plot_levels=args.plot_levels))


def _cmd_widths(args) -> int:
    from .postprocess import compute_widths

    return _run_guarded(args.config, lambda: compute_widths(
        args.config, outdir=args.outdir, procs=args.procs,
        central=args.central, exact=args.exact, labels=args.labels))


def _run_with_overwrite_prompt(run, label, target, prompt, interactive=True,
                               force=False) -> int:
    """Call ``run(force)``; if the target exists and we are interactive,
    ask once and retry with ``force=True``."""
    try:
        run(force)
    except TargetExistsError:
        if not force and interactive and sys.stdin.isatty():
            if input(prompt).strip().lower() == "y":
                return _run_guarded(label, lambda: run(True))
        print(f"*** FAILED {label}: {target} exists (use --force or "
              "confirm the prompt)", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary, clean message
        print(f"*** FAILED {label}: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_import_azure2(args) -> int:
    from .azure2 import import_azure2_project

    target = args.out or os.path.splitext(args.azr)[0] + ".yaml"
    return _run_with_overwrite_prompt(
        lambda force: import_azure2_project(args.azr, out=args.out,
                                            overwrite=force),
        args.azr, target,
        f"{target} exists; overwrite pairs/levels/reaction."
        "entrance+exit (widths preserved)? [y/N] ", force=args.force)


def _cmd_update_par_azr2out(args) -> int:
    from .azure2 import update_config_from_azure2

    return _run_guarded(args.config, lambda: update_config_from_azure2(
        args.parameters, args.config, out=args.out, tol=args.tol,
        prior_frac=args.prior_frac, prior_floor=args.prior_floor,
        energy_prior_sigma=args.energy_prior_sigma, azr=args.azr))


def _cmd_update_par_azr2mcmc(args) -> int:
    from .azure2 import update_config_from_mcmc_chain

    if args.azr is None and args.labels is None:
        print("*** FAILED: give one of --azr or --labels", file=sys.stderr)
        return 2
    return _run_guarded(args.config, lambda: update_config_from_mcmc_chain(
        args.chain, args.config, out=args.out, azr=args.azr,
        labels=args.labels,
        discard=args.discard, thin=args.thin, tol=args.tol))


def _cmd_normalize(args) -> int:
    from .normalize import anchor_normalization

    window = tuple(args.window) if args.window is not None else None
    ref_levels = args.ref_levels
    if ref_levels == ["all"]:
        ref_levels = "all"
    elif ref_levels is not None and "all" in ref_levels:
        raise SystemExit("--ref-levels: 'all' cannot be combined with "
                         "explicit indices")
    return _run_guarded(args.config, lambda: anchor_normalization(
        args.config, ref_levels=ref_levels, window=window,
        plot_path=args.plot, dataset=args.dataset))


def _cmd_calculate(args) -> int:
    from .calculate import run_calculate

    if not args.segment and not args.all:
        print(f"*** FAILED {args.config}: give --segment LABEL (one or "
              "more) or --all", file=sys.stderr)
        return 2
    results = []
    rc = _run_guarded(args.config, lambda: results.append(run_calculate(
        args.config, chain=args.chain, segments=args.segment,
        all_segments=args.all, out=args.out, force=args.force,
        procs=args.procs, thin=args.thin, max_samples=args.max_samples,
        seed=args.seed, central=args.central, frame=args.frame,
        exact=args.exact)))
    if rc:
        return rc
    result = results[0]
    print(f"  {result['name']}: {len(result['segments'])} segment(s), "
          f"{result['n_samples']} samples -> {result['out']}")
    return 0


def main(argv=None) -> int:
    multiprocessing.freeze_support()
    args = _build_parser().parse_args(argv)
    if hasattr(args, "handler"):
        return args.handler(args)
    return {"fit": _cmd_fit, "plot": _cmd_plot, "widths": _cmd_widths,
            "import-azure2": _cmd_import_azure2,
            "update-par-azr2out": _cmd_update_par_azr2out,
            "update-par-azr2mcmc": _cmd_update_par_azr2mcmc,
            "normalize": _cmd_normalize,
            "calculate": _cmd_calculate}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
