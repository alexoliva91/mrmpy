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

from .spec import (CENTRAL_NAMES, INIT_NAMES, LABEL_NAMES, MOVE_NAMES,
                   PLOT_FRAME_NAMES, YSCALE_NAMES)


def _ref_level(s):
    """argparse type for --ref-levels: an int index, or the literal 'all'."""
    if s.strip().lower() == "all":
        return "all"
    return int(s)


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
    fit.add_argument("--procs", type=int, default=None,
                     help="pool size for likelihood/curve evaluations "
                          "(default: all cores)")
    fit.add_argument("--walkers", type=int, default=None,
                     help="number of walkers (default: 4 x ndim)")
    fit.add_argument("--max-steps", type=int, default=None,
                     help="cap on *stored* steps per walker")
    fit.add_argument("--thin-by", type=int, default=None,
                     help="store every thin_by-th step (emcee thin_by)")
    fit.add_argument("--moves", default=None, choices=list(MOVE_NAMES),
                     help="emcee move set (default: StretchMove)")
    fit.add_argument("--init", default=None, choices=list(INIT_NAMES),
                     help="walker-ball centre: the config's declared "
                          "values (default), the TRF minimum, or a "
                          "differential-evolution global search")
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
    fit.add_argument("--yscale", default=None, choices=list(YSCALE_NAMES),
                     help="y-axis scale for the posterior-ensemble "
                          "cross-section plot (default: linear)")
    fit.add_argument("--plot-frame", default=None,
                     choices=list(PLOT_FRAME_NAMES),
                     help="x-axis energy frame for the posterior-ensemble "
                          "cross-section plot: entrance c.m. (default) or "
                          "compound-nucleus excitation energy")
    fit.add_argument("--plot-only", action="store_true",
                     help="redo plots/tables from the existing chain in "
                          "--outdir (required with this flag), without "
                          "resampling; see also the `mrmpy plot` "
                          "subcommand")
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
    plot.add_argument("--yscale", default=None, choices=list(YSCALE_NAMES),
                      help="y-axis scale for the posterior-ensemble "
                           "cross-section plot (default: linear)")
    plot.add_argument("--plot-frame", default=None,
                      choices=list(PLOT_FRAME_NAMES),
                      help="x-axis energy frame for the posterior-ensemble "
                           "cross-section plot: entrance c.m. (default) or "
                           "compound-nucleus excitation energy")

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
    upd.add_argument("--tol", type=float, default=1e-3,
                     help="level energy match tolerance in MeV "
                          "(default: 1e-3)")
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

    mc = sub.add_parser(
        "update-par-azr2mcmc", help="copy an AZURE2+emcee posterior "
        "chain's marginal mean/std into a case YAML's priors")
    mc.add_argument("chain", metavar="chain.h5")
    mc.add_argument("config", metavar="case.yaml")
    mc.add_argument("--azr", default=None, metavar="FILE.azr",
                    help="reconstruct column labels from this project "
                         "file (default: --labels must be given instead)")
    mc.add_argument("--parameters", default=None, metavar="parameters.out",
                    help="cross-reference l/s per channel (recommended "
                         "whenever --azr is used)")
    mc.add_argument("--labels", nargs="+", default=None,
                    help="explicit column labels, overriding --azr "
                         "reconstruction")
    mc.add_argument("--out", default=None, metavar="FILE",
                    help="write here instead of overwriting the config")
    mc.add_argument("--discard", type=int, default=0)
    mc.add_argument("--thin", type=int, default=1)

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
    return ap


def _cmd_fit(args) -> int:
    from .fit import run_fit

    if args.outdir is not None and len(args.configs) > 1:
        print("--outdir is only valid with a single config (each case "
              "would overwrite the previous one)", file=sys.stderr)
        return 2
    if args.plot_only and args.outdir is None:
        print("--plot-only needs --outdir pointing at a previous run's "
              "output directory", file=sys.stderr)
        return 2
    results, failed = {}, {}
    for cfg in args.configs:
        try:
            r = run_fit(cfg, outdir=args.outdir, procs=args.procs,
                        quick=args.quick, plot_only=args.plot_only,
                        walkers=args.walkers, max_steps=args.max_steps,
                        thin_by=args.thin_by, moves=args.moves,
                        init=args.init, seed=args.seed,
                        central=args.central, widths=args.widths,
                        labels=args.labels, yscale=args.yscale,
                        plot_frame=args.plot_frame)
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


def _cmd_plot(args) -> int:
    from .postprocess import replot

    try:
        replot(args.config, outdir=args.outdir, procs=args.procs,
               central=args.central, labels=args.labels,
               yscale=args.yscale, plot_frame=args.plot_frame)
    except Exception as exc:  # noqa: BLE001 - CLI boundary, clean message
        print(f"*** FAILED {args.config}: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_widths(args) -> int:
    from .postprocess import compute_widths

    try:
        compute_widths(args.config, outdir=args.outdir, procs=args.procs,
                       central=args.central, exact=args.exact,
                       labels=args.labels)
    except Exception as exc:  # noqa: BLE001 - CLI boundary, clean message
        print(f"*** FAILED {args.config}: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_import_azure2(args) -> int:
    from .azure2 import TargetExistsError, import_azure2_project

    target = args.out or os.path.splitext(args.azr)[0] + ".yaml"
    try:
        import_azure2_project(args.azr, out=args.out, overwrite=args.force)
    except TargetExistsError:
        if not args.force and sys.stdin.isatty():
            answer = input(
                f"{target} exists; overwrite pairs/levels/reaction."
                "entrance+exit (widths preserved)? [y/N] ")
            if answer.strip().lower() == "y":
                try:
                    import_azure2_project(args.azr, out=args.out,
                                          overwrite=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"*** FAILED {args.azr}: {exc}", file=sys.stderr)
                    return 1
                return 0
        print(f"*** FAILED {args.azr}: {target} exists (use --force or "
              "confirm the prompt)", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary, clean message
        print(f"*** FAILED {args.azr}: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_update_par_azr2out(args) -> int:
    from .azure2 import update_config_from_azure2

    try:
        update_config_from_azure2(
            args.parameters, args.config, out=args.out, tol=args.tol,
            prior_frac=args.prior_frac, prior_floor=args.prior_floor,
            energy_prior_sigma=args.energy_prior_sigma)
    except Exception as exc:  # noqa: BLE001 - CLI boundary, clean message
        print(f"*** FAILED {args.config}: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_update_par_azr2mcmc(args) -> int:
    from .azure2 import update_config_from_mcmc_chain

    if args.azr is None and args.labels is None:
        print("*** FAILED: give one of --azr or --labels", file=sys.stderr)
        return 2
    try:
        update_config_from_mcmc_chain(
            args.chain, args.config, out=args.out, azr=args.azr,
            parameters=args.parameters, labels=args.labels,
            discard=args.discard, thin=args.thin)
    except Exception as exc:  # noqa: BLE001 - CLI boundary, clean message
        print(f"*** FAILED {args.config}: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_normalize(args) -> int:
    from .normalize import anchor_normalization

    window = tuple(args.window) if args.window is not None else None
    ref_levels = args.ref_levels
    if ref_levels == ["all"]:
        ref_levels = "all"
    elif ref_levels is not None and "all" in ref_levels:
        raise SystemExit("--ref-levels: 'all' cannot be combined with "
                         "explicit indices")
    try:
        anchor_normalization(args.config, ref_levels=ref_levels,
                             window=window, plot_path=args.plot)
    except Exception as exc:  # noqa: BLE001 - CLI boundary, clean message
        print(f"*** FAILED {args.config}: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    multiprocessing.freeze_support()
    args = _build_parser().parse_args(argv)
    return {"fit": _cmd_fit, "plot": _cmd_plot, "widths": _cmd_widths,
            "import-azure2": _cmd_import_azure2,
            "update-par-azr2out": _cmd_update_par_azr2out,
            "update-par-azr2mcmc": _cmd_update_par_azr2mcmc,
            "normalize": _cmd_normalize}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
