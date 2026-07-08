"""Build (and time) the Coulomb/Bessel table cache of each example case.

Constructing a model triggers the one-off arbitrary-precision table
build for its grid and channels, which is then cached on disk
(``$XDG_CACHE_HOME/mrmpy`` or ``~/.cache/mrmpy``).  This script does
exactly that, one case at a time, and records the wall time, so the
one-off cache cost can be quoted separately from the (warm-cache) fit
and MCMC times.

The timing is only a *cold-build* measurement if the cache does not
exist yet; rerunning on a warm cache measures the load time instead
(the script prints which one it saw).  Use ``--fresh`` to wipe the
mrmpy cache directory first.

Timings accumulate in ``examples/cache_build_times.json`` across
invocations, so the cases can be built in separate runs:

    python examples/build_cache.py --case <tag>
    python examples/build_cache.py --case all

Case modules are discovered automatically from ``examples/cases/*.py``
(same mechanism as ``run_example.py``/``benchmark_mrmpy.py``), so this
works whether the tree has every example case or, as in the public
release, just the shipped ones -- no per-case registration needed.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import time

import mrmpy

HERE = os.path.dirname(os.path.abspath(__file__))

_EXCLUDE_FROM_ALL = {"template"}  # boilerplate skeleton, not a real reaction


def _discover_cases():
    """``{tag: yaml path}`` for every case config under ``cases/*.yaml``."""
    return {os.path.splitext(os.path.basename(p))[0]: p
            for p in glob.glob(os.path.join(HERE, "cases", "*.yaml"))}


def cache_dir() -> str:
    return os.path.join(os.environ.get("XDG_CACHE_HOME",
                                       os.path.expanduser("~/.cache")),
                        "mrmpy")


def main():
    available = _discover_cases()
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="all",
                    choices=["all"] + sorted(available),
                    help="case tag to build, or 'all' (every discovered "
                         "case except 'template')")
    ap.add_argument("--fresh", action="store_true",
                    help="delete the mrmpy cache directory first, to "
                         "force (and time) a cold build")
    ap.add_argument("--out", default=os.path.join(HERE,
                                                  "cache_build_times.json"))
    args = ap.parse_args()

    if args.fresh and os.path.isdir(cache_dir()):
        shutil.rmtree(cache_dir())
        print(f"removed {cache_dir()}")

    results = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            results = json.load(f)

    if args.case == "all":
        tags = sorted(t for t in available if t not in _EXCLUDE_FROM_ALL)
    else:
        tags = [args.case]
    for tag in tags:
        n_before = len(glob.glob(os.path.join(cache_dir(), "*.npz")))
        t0 = time.perf_counter()
        # loading the case config builds its MRMModel (with whichever
        # parametrization/grid that case declares) -- the same trigger
        # `mrmpy fit`/benchmark_mrmpy.py rely on, so no per-case build
        # kwargs need repeating here.
        mrmpy.load_config(available[tag])
        dt = time.perf_counter() - t0
        n_after = len(glob.glob(os.path.join(cache_dir(), "*.npz")))
        cold = n_after > n_before
        results[tag] = dict(t_build_s=dt, cold=cold)
        print(f"{tag}: {'cold table build' if cold else 'warm cache load'} "
              f"in {dt:.1f} s")

    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
