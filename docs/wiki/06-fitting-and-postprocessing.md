# 6. Fitting and post-processing

| command | does |
|---------|------|
| `mrmpy normalize CASE` | [anchor the THM normalization](#normalization) |
| `mrmpy fit CASE` | [optimize, sample, plot](#the-fit) |
| `mrmpy plot CASE --outdir DIR` | plots and tables again, from a saved chain |
| `mrmpy widths CASE --outdir DIR` | [partial widths and ANCs](#partial-widths-and-ancs) |
| `mrmpy calculate CASE --chain FILE` | [predictions](#predictions) |
| `mrmpy import-azure2`, `update-par-azr2out`, `update-par-azr2mcmc` | [AZURE2 import](07-azure2-interop.md) |

`mrmpy COMMAND --help` lists the options.

## Normalization

THM data are in arbitrary units. `mrmpy normalize` computes the cross section
of the reference levels alone, with their literature parameters, and fits its
scale to the data in an energy window that they dominate:

```bash
mrmpy normalize my_reaction.yaml [--dataset run1] [--plot norm.png]
```

It prints `N`, its error and a `prior:` line to paste into the dataset's
`norm:`. The levels and the window come from
[`normalization_anchor`](05-configuration.md#normalization_anchor). `--dataset`
is needed only when several datasets are `hoes`.

## The fit

```bash
mrmpy fit my_reaction.yaml --init de --procs 16
```

1. A bounded least-squares fit gives the reference χ². `--init trf` starts the
   walkers from it; `--init de` runs a global search first, recommended when
   you have no good starting point.
2. `emcee` samples until the chain is longer than `tau_factor` autocorrelation
   times (default 10; 50 for publication) or reaches `max_steps`.
3. The corner plot, the posterior bands and the tables are written.

Each run uses a new `<case>_<n>` directory, or `--outdir`. `results.json` holds
the diagnostics: check `converged`, `tau_max` and `acceptance`. If the run
stopped at `max_steps`, raise it with `--max-steps`.

The fit warns when a posterior presses against its prior, and when a Brune
level has [no formal counterpart](01-physics.md#formal-and-brune-parametrizations).

## Partial widths and ANCs

```bash
mrmpy widths my_reaction.yaml --outdir my_reaction_1 [--exact]
```

The observed widths are computed for every posterior sample. Inserting the
median amplitudes in the width formula would give a different, wrong result,
because the formula is not linear.

- `widths_<case>.dat`: summary table.
- `width_samples_<case>.npz`: all samples.
- a corner plot of energies and widths.

Channels that are always bound are given as ANCs, in
[both conventions](01-physics.md#sub-threshold-levels-and-ancs). Channels that
cross a threshold within the posterior are flagged and not summarized.
`--exact` uses exact Coulomb functions, for final numbers.

## Predictions

```bash
mrmpy calculate my_reaction.yaml --chain my_reaction_1/chain_my_reaction_prod.h5 --all
```

evaluates the [`predictions:`](05-configuration.md#predictions) segments for
the posterior samples and writes the curves, their central value and quantiles
to an HDF5 file. Use it to extrapolate, to resample a curve, or to compute the
S-factor from a THM fit. `--segment LABEL` selects one; `--thin` and
`--max-samples` reduce the number of samples.

## Plot labels

`--labels tex` replaces the parameter names in the plots with γ (amplitudes), Γ
(widths), C² (ANCs), E and N. The subscripts give the emitted particle and the
level. Set the symbols with `tex:` keys on pairs, levels and datasets. No LaTeX
installation is needed.

## FitSpec

`load_config` returns a `FitSpec`: the model, the datasets and the priors.

```python
from mrmpy import load_config, run_fit, anchor_normalization, compute_widths

spec = load_config("my_reaction.yaml")
theta = spec.theta0()                       # full vector
x = theta[spec.FREE_IDX]                    # sampled parameters, named in spec.FREE
spec.log_prob(x)                            # emcee target
spec.residuals(x)                           # (Y - model)/DY over all datasets
spec.curve(theta, E, dataset="run1")        # model with resolution and norm

run_fit("my_reaction.yaml", procs=16)
```

Pass a file path rather than a `FitSpec` to `run_fit` when using several
processes: the workers load the configuration again.
