# 2. Installation & quick start

[← The physics](01-physics.md) · [Wiki home](HOME.md) · [Next: The data model →](03-data-model.md)

**Contents**

- [Installation](#installation)
- [The mental model](#the-mental-model)
- [The five-command workflow](#the-five-command-workflow)
- [Your first fit, end to end](#your-first-fit-end-to-end)
- [The Python API underneath](#the-python-api-underneath)
- [What a run produces](#what-a-run-produces)
- [First run is slow, then fast](#first-run-is-slow-then-fast)

---

## Installation

mrmpy requires Python ≥ 3.9 (the development environment uses 3.12).

```bash
git clone <this-repo-url> mrmpy && cd mrmpy
python3 -m venv .venv && source .venv/bin/activate

pip install -e .              # core: numpy, scipy, mpmath, pyyaml
pip install -e ".[mcmc]"      # + emcee, corner, matplotlib, h5py (for fitting)
pip install -e ".[mcmc,dev]"  # + pytest, ruff (for development)
```

Installing also puts the `mrmpy` command on your `PATH`. The core install is
enough to *build and evaluate* a model; the `[mcmc]` extra is only needed to
*fit* one. The package is careful to import emcee/matplotlib/corner/h5py lazily,
so `import mrmpy` and `load_config` work with the core dependencies alone.

## The mental model

A complete THM analysis in mrmpy is described by **one YAML file per reaction**.
That file declares:

- the **particle pairs** (entrance and exit), with their kinematics and thresholds;
- the **resonant levels** of the compound system — values *and* priors together;
- the **measured reaction** (which pair is entrance, which is exit, the THM binding energy, the energy resolution, the normalization);
- the **model grid** and parametrization;
- your **data**;
- the **sampler** settings and the **normalization anchor**.

The free/fixed distinction is dead simple: **a parameter with a `prior:` is
sampled; a parameter without one is held fixed.** There is no separate "free
parameter list" to keep in sync.

The commented, runnable skeleton is
[`examples/cases/template.yaml`](../../examples/cases/template.yaml) — it fits a
generic `p + A → alpha + B` reaction out of the box with placeholder data. The
full schema is documented on the [Configuration](05-configuration.md) page.

## The five-command workflow

```bash
cp examples/cases/template.yaml my_reaction.yaml   # 1. start from the skeleton
#    ... edit the >>> EDIT blocks ...
mrmpy normalize my_reaction.yaml                   # 2. anchor the yield normalization N
#    ... paste the printed prior into the reaction's norm: ...
mrmpy fit my_reaction.yaml --quick                 # 3. smoke test (short chain)
mrmpy fit my_reaction.yaml --init de               # 4. the real fit (global-search start)
mrmpy widths my_reaction.yaml --outdir my_reaction_1  # 5. derive partial-width posteriors
```

The THM workflow deliberately fixes the dataset normalization *first*, against a
literature reference resonance, over a window that resonance dominates
([step 2](06-fitting-and-postprocessing.md#normalization-anchoring)). Only then
is the full fit run.

## Your first fit, end to end

The template runs as-is, so you can try the whole pipeline before editing
anything (write outputs to a scratch directory to keep your tree clean):

```bash
mrmpy fit examples/cases/template.yaml --quick --outdir /tmp/scratch
```

This builds the model (caching its Coulomb/penetrability tables on the first
run — see [below](#first-run-is-slow-then-fast)), runs a short emcee chain, and
writes a corner plot, a posterior cross-section band, parameter and quantile
tables, and the HDF5 chain into `/tmp/scratch`.

## The Python API underneath

Everything the YAML layer does, the Python API can do too (and vice versa). The
vocabulary follows AZURE2 — a `Pair` is a two-body particle pair, a `Channel` is
a partial channel `(pair, l, s)`, a `Level` is an R-matrix level tagged with its
`J^pi`, a `Reaction` is one measured entrance→exit cross section:

```python
import numpy as np
from mrmpy import Pair, Level, Reaction, MRMModel

# a generic A(x,y)B transfer reaction: entrance pair x+A, exit pair y+B.
# Only the *difference* of separation_energy between pairs matters (= Q-value).
xA = Pair(mass1=1.0, mass2=12.0, z1=1, z2=6, radius=4.3,
          separation_energy=1.5, name="xA")   # entrance carries the Q-value
yB = Pair(mass1=4.0, mass2=9.0, z1=2, z2=4, radius=5.0, name="yB")

levels = [
    # the two 1- levels interfere (they share group="d"); the 2+ does not
    Level("1-", -0.05, {(xA, 1): 0.40, (yB, 1): 0.30}, group="d"),
    Level("1-",  0.30, {(xA, 1): 0.20, (yB, 1): 0.50}, group="d"),
    Level("2+",  0.25, {(xA, 2): 0.25, (yB, 2): 0.15}),
]

model = MRMModel(
    levels,
    Reaction(entrance=xA, exit=yB, binding_energy=2.225,
             norm=1.0e4, sigma_res=0.020),
    e_grid=np.arange(-0.3, 0.8, 0.001))

theta = model.theta0()            # initial [er, *gammas, ...] per level + norm per reaction
E_data = np.array([0.05, 0.10, 0.20, 0.40])
y = model(theta, E_data)          # smeared HOES cross section (arb. units)
```

`theta` is a flat parameter vector — `[per level: er, *gammas] + one norm per
reaction]` — exactly what an emcee log-probability wants. **Never index it by
hand**; use `model.param_index(level, channel)` and `model.norm_index(reaction)`
(see [the parameter vector](03-data-model.md#the-parameter-vector)). Pairs are
inferred automatically from the levels and reactions — there is no separate pair
registry.

To load a YAML config from Python instead:

```python
from mrmpy import load_config, run_fit

spec = load_config("my_reaction.yaml")   # -> a FitSpec (model + data + priors)
model = spec.model
run_fit("my_reaction.yaml", procs=16)    # or run the whole pipeline
```

## What a run produces

Every `mrmpy fit` run writes into a **fresh** `<tag>_<n>` directory under the
current working directory (never overwriting a previous run):

- a **corner plot** of the posterior;
- the **posterior cross-section band** over the data;
- a **parameter table** and a **quantile table**;
- the full **HDF5 chain**.

With `--widths` (or a later `mrmpy widths`) it also derives the observed
partial-width and ANC² posteriors. See
[Fitting & post-processing](06-fitting-and-postprocessing.md) for the details.

> **Keep smoke-test output out of the real tree.** `mrmpy fit` writes into the
> *current* working directory by default. When you are just testing, pass
> `--outdir /tmp/<scratch>`.

## First run is slow, then fast

The first time you build a model for a given reaction, mrmpy precomputes Coulomb
wave functions, shift functions `S_l(E)`, penetrabilities `P_l(E)` and Bessel
tables with arbitrary-precision `mpmath` (~1–2 minutes), then caches them on disk
at `~/.cache/mrmpy/tables_<key>.npz`. Every later model construction reloads the
cache in milliseconds, and each `model(theta, E)` call is ~3 ms of vectorised
numpy.

The cache key is derived from the pair kinematics and the energy grids
([`ChannelTables._cache_key`](08-numerical-internals.md#the-on-disk-cache));
changing those invalidates the cache and forces a rebuild. So the first fit (or
`build_cache.py` run) for a new reaction is slow; every run after that reuses the
cache and is fast.

---

[← The physics](01-physics.md) · [Wiki home](HOME.md) · [Next: The data model →](03-data-model.md)
