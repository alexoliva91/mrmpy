"""DEPRECATED shim -- use ``mrmpy fit <config.yaml>`` instead.

The fit pipeline now lives in the package (:func:`mrmpy.fit.run_fit`;
console script ``mrmpy fit``), and each case is one YAML config under
``examples/cases/``.  This wrapper only maps the old ``--case <tag>``
interface onto those configs and forwards every other flag verbatim to
``mrmpy fit`` (same flags: --procs, --walkers, --max-steps, --thin-by,
--moves, --init, --seed, --central, --plot-only, --quick, --outdir).

    python examples/run_example.py --case <tag> --quick
    # ==
    mrmpy fit examples/cases/<tag>.yaml --quick
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    yamls = {os.path.splitext(os.path.basename(p))[0]: p
             for p in glob.glob(os.path.join(HERE, "cases", "*.yaml"))}
    ap = argparse.ArgumentParser(
        description=__doc__, add_help=False,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default="all",
                    help="case tag (a YAML under examples/cases/) or "
                         "'all'. Available: "
                         + ", ".join(sorted(yamls)))
    args, rest = ap.parse_known_args()

    if args.case == "all":
        tags = sorted(t for t in yamls if t != "template")
    elif args.case in yamls:
        tags = [args.case]
    else:
        ap.error(f"unknown case {args.case!r}; available: "
                 + ", ".join(sorted(yamls)) + ", or 'all'")

    print("NOTE: run_example.py is deprecated -- use: mrmpy fit "
          + " ".join(yamls[t] for t in tags)
          + (" " + " ".join(rest) if rest else ""), flush=True)
    from mrmpy.cli import main as mrmpy_main
    return mrmpy_main(["fit", *(yamls[t] for t in tags), *rest])


if __name__ == "__main__":
    sys.exit(main())
