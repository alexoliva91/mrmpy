"""DEPRECATED shim -- use ``mrmpy normalize <config.yaml>`` instead.

The normalization-anchoring step now lives in the package
(:func:`mrmpy.normalize.anchor_normalization`; console script
``mrmpy normalize``), and each case's reference level(s)/window are the
``normalization_anchor:`` section of its YAML config under
``examples/cases/``.  This wrapper maps the old ``--case <tag>``
interface onto those configs and forwards the remaining flags
(--ref-levels, --window, --plot) verbatim.

    python examples/normalize_thm.py --case <tag>
    # ==
    mrmpy normalize examples/cases/<tag>.yaml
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
    ap.add_argument("--case", required=True, choices=sorted(yamls))
    args, rest = ap.parse_known_args()

    print("NOTE: normalize_thm.py is deprecated -- use: mrmpy normalize "
          f"{yamls[args.case]}" + (" " + " ".join(rest) if rest else ""),
          flush=True)
    from mrmpy.cli import main as mrmpy_main
    return mrmpy_main(["normalize", yamls[args.case], *rest])


if __name__ == "__main__":
    sys.exit(main())
