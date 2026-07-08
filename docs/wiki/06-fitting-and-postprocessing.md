# 6. Fitting & post-processing

[← The YAML configuration](05-configuration.md) · [Wiki home](HOME.md) · [Next: AZURE2 interoperability →](07-azure2-interop.md)

This page covers everything from the config file to the posterior: the
normalization anchoring, the fit pipeline, the `FitSpec` that defines the
log-probability, the post-processing (re-plots and partial-width posteriors), the
CLI, and publication-quality plot labels.

**Contents**

- [The workflow](#the-workflow)
- [Normalization anchoring](#normalization-anchoring)
- [The fit pipeline (`run_fit`)](#the-fit-pipeline-run_fit)
- [The `FitSpec`](#the-fitspec)
- [Post-processing: re-plot and widths](#post-processing-re-plot-and-widths)
- [Partial-width posteriors](#partial-width-posteriors)
- [Publication-quality labels](#publication-quality-labels)
- [The `mrmpy` command](#the-mrmpy-command)

---

## The workflow

```bash
mrmpy normalize my_reaction.yaml         # 1. anchor the normalization N
#    paste the printed prior into the reaction's norm:
mrmpy fit my_reaction.yaml --quick       # 2. smoke test
mrmpy fit my_reaction.yaml --init de      # 3. the real fit
mrmpy widths my_reaction.yaml --outdir my_reaction_1   # 4. width posteriors
mrmpy plot   my_reaction.yaml --outdir my_reaction_1   # (re-plot from the chain)
```

Each of these has a Python equivalent: `anchor_normalization`, `run_fit`,
`compute_widths`, `replot` — all exported from the top-level package as thin lazy
wrappers (so `import mrmpy` never requires the `[mcmc]` extra).

## Normalization anchoring

THM cross sections are in arbitrary units, so the dataset normalization `N` is
fixed **first**, against a literature reference resonance, over an energy window
that resonance dominates. This decouples the overall scale from the resonance
parameters you actually want to fit.

```python
from mrmpy import anchor_normalization
res = anchor_normalization("my_reaction.yaml", ref_levels=[1], window=(0.20, 0.30))
# res = {"n": ..., "sigma_n": ..., "chi2": ..., "n_points": ...}
```

```
anchor_normalization(config, ref_levels=None, window=None, plot_path=None, verbose=True)
```

- `config`: a YAML path or a built `FitSpec`.
- `ref_levels`: indices (0-based, into the config's `levels` list in declaration
  order) of the literature-fixed reference level(s). Pass `"all"` to treat every
  declared level as a reference — the reference-only curve then *is* the full
  model curve, and the fit reduces to a plain normalization of the complete
  literature model to the data. Defaults to `normalization_anchor.ref_levels`.
- `window`: the `(lo, hi)` energy window the reference resonance dominates.
  Defaults to `normalization_anchor.window`.
- `plot_path`: optionally write a diagnostic figure (data, window,
  reference-only curve).
- `verbose`: print the result and a ready-to-paste YAML prior line.

It builds a cross section from the reference level(s) alone, analytically fits
the one-parameter scale to the data in the window, and returns
`{n, sigma_n, chi2, n_points}`. Paste the printed `{normal: [n, sigma_n]}` prior
into the reaction's `norm:` and proceed to the fit.

## The fit pipeline (`run_fit`)

```
run_fit(config, *, outdir=None, procs=None, quick=False, plot_only=False,
        walkers=None, max_steps=None, thin_by=None, moves=None, init=None,
        seed=None, central=None, widths=None, labels=None) -> dict
```

`config` is a YAML path or a built `FitSpec`. Keyword arguments override the
config's `fit:` section; option resolution is **built-in defaults ← config `fit:`
section ← explicit kwargs/CLI flags**. The pipeline runs in three stages:

1. **Reference optimize.** A bounded least-squares (trust-region reflective)
   reference fit, optionally preceded by a differential-evolution global search
   (`init="de"` — recommended for a new reaction with no hand-tuned starting
   point). `init="trf"` starts from the TRF optimum; `init="initial"` starts from
   the declared values.
2. **Sample.** emcee to a τ-based convergence criterion, with an HDF5 backend.
   `walkers=0` means `4 × (number of sampled parameters)`; `moves` is `stretch`,
   `de`, or a `mix`; `max_steps` caps stored steps and `thin_by` stores every
   *n*-th proposal. `quick=True` shrinks everything to a smoke test.
3. **Plots & tables.** A corner plot, the posterior cross-section band over
   `fit.e_plot`, a parameter table and a quantile table. `central` (`median` or
   `mode`) chooses the reported central estimate; `labels` (`plain` or `tex`)
   chooses the corner labels.

Each run writes into a **fresh** `<tag>_<n>` directory (never overwriting a
previous run). `plot_only=True` redoes stage 3 from an existing chain in `outdir`
without resampling (equivalent to `replot`). `widths=True` additionally derives
the partial-width posteriors.

`run_fit` returns (and writes to `<outdir>/results.json`) a diagnostics dict:
`name, tag, outdir, walkers, ndim, moves, init, central, thin_by, steps_stored,
proposals_per_walker, tau_max, ess, posterior_samples, best_m2lnp, t_build_s,
t_optimize_s, t_sample_s, t_plot_s, t_total_s`, plus `chi2_trf`, `acceptance`,
`converged` (all `None` in `plot_only` mode) and `from_cache`.

**Multiprocessing note:** pool workers rebuild the spec from
`FitSpec.config_path`, so a config-path run survives any multiprocessing start
method (fork *or* spawn). An in-memory `FitSpec` built without a path only works
under fork.

## The `FitSpec`

`mrmpy.spec.FitSpec` bundles everything one fit needs and derives the
free-parameter plumbing and the log-probability that emcee consumes. It is
usually built by `load_config`, but can be assembled directly from Python for
non-standard cases.

```python
FitSpec(name, model, data, priors, e_plot,
        mask_overrides=None, curve=None, config_path=None,
        tag=None, fit_options=None, anchor=None, tex_labels=None)
```

- `data` is `(E, Y, DY)` — energies, yields, 1σ errors.
- `priors` is `{param_name: frozen prior}` for the free parameters; keys are
  entries of `model.param_names`, values are anything exposing `.logpdf(x)` and
  `.support()` (a `scipy.stats` frozen distribution or the module's `flat`
  helper). **The iteration order of this dict is the free-parameter order.**
- `curve(theta_full, e_out)` defaults to `model(theta, e_out)`.

Derived attributes and methods:

| member | meaning |
|--------|---------|
| `FREE` | the free-parameter names (iteration order of `priors`) |
| `FREE_IDX` | their indices into the full `theta` |
| `LO`, `HI` | support bounds (quantile-clipped for unbounded priors); used for optimizer bounds and walker-ball clipping |
| `INITIAL` | the initial free-parameter vector |
| `MASK` | per-parameter walker-ball 1σ scatter (defaults `0.001` for `.E`, `0.01` otherwise; overridable via `mask_overrides`) |
| `full(theta_free)` | scatter a free vector into a full `theta` |
| `curve(theta, e_out)` | the smeared, normalised model cross section |
| `log_prior(theta_free)` | `-inf` outside `[LO, HI]`, else the summed shaped-prior logpdf |
| `log_prob(theta_free)` | `log_prior − ½ χ²` — the emcee target |
| `tex_label_maps()` | publication label maps (built on demand) |

The module also exports small helpers: `flat(lo, hi)` (a uniform prior),
`energy_name(model, level)` and `width_name(model, level, pair)` (parameter-name
lookups).

## Post-processing: re-plot and widths

Both operate on a **saved chain** in an existing output directory, so you can
regenerate outputs without re-running the fit:

```python
from mrmpy import replot, compute_widths
replot("my_reaction.yaml", outdir="my_reaction_1", central="median", labels="tex")
compute_widths("my_reaction.yaml", outdir="my_reaction_1", exact=True)
```

- `replot(config, *, outdir, procs=None, central=None, labels=None)` regenerates
  the stage-3 plots and tables (CLI: `mrmpy plot`).
- `compute_widths(config, *, outdir, procs=None, central=None, exact=False, labels=None)`
  derives the observed partial-width and ANC² posteriors (CLI: `mrmpy widths`).

## Partial-width posteriors

The **sampled** parameters are the reduced-width amplitudes; the observed partial
widths are **derived**. Because the width formula is a non-affine, multivariate
function of correlated parameters, posterior summaries do not commute with it —
plugging the median/mode of the amplitudes into the formula does not give the
median/mode of the width (the mode can be ~10% off, and credible intervals fail
badly when an amplitude is compatible with zero). mrmpy therefore pushes **every
retained chain sample** through `observed_widths` and summarizes the transformed
samples.

The outputs are:

- a summary table `widths_<tag>.dat`;
- the full posterior samples for every channel and every level's resonance energy
  in `width_samples_<tag>.npz` (the PDFs themselves, for custom analysis);
- a corner plot over the resonance energies and derived widths, mirroring the
  sampled-parameter corner's column layout.

Channels that are **bound for every posterior sample** are reported as squared
ANCs instead of widths; channels whose resonance energy straddles a threshold
across the posterior are flagged and left unsummarized. `--exact` recomputes the
penetrability/shift derivative with the exact arbitrary-precision primitives per
sample, for final published numbers.

## Publication-quality labels

By default corner plots are labelled with the greppable parameter names
(`2+@0.25.exit_l2`). Pass `--labels tex` (on `fit`, `plot` or `widths`), or set
`fit: {labels: tex}`, to relabel them with standard R-matrix notation instead:

- lower-case **γ** for the sampled reduced-width amplitudes;
- upper-case **Γ** (or **C²** for bound channels) for the derived widths;
- **E** for resonance energies, **N** for the normalization.

Width subscripts read *channel, level*: the emitting particle (with the orbital
`l` appended only when a level couples to that pair through more than one partial
wave), then the level as *Jᵖ* with a 1-based per-*Jᵖ* index. Choose the particle
symbols and level tags with `tex:` tokens in the YAML:

```yaml
pairs:
  proton: {..., tex: p}
  alpha:  {..., tex: '\alpha'}
levels:
  - {jpi: "2+", tex: "2^+_a", ...}   # -> E_{2^+_a}, gamma_{alpha, 2^+_a}
```

The labels are plain matplotlib mathtext — no LaTeX installation required. The
label builder is `mrmpy.labels.tex_labels`; `FitSpec.tex_label_maps()` applies
the config overrides.

## The `mrmpy` command

The console script (`mrmpy.cli`) has these subcommands:

| command | does |
|---------|------|
| `mrmpy fit CONFIG…` | the full pipeline (`--outdir`, `--procs`, `--walkers`, `--max-steps`, `--thin-by`, `--moves`, `--init`, `--seed`, `--central`, `--widths`, `--labels`, `--plot-only`, `--quick`) |
| `mrmpy plot CONFIG --outdir DIR` | re-plot from a saved chain (`--procs`, `--central`, `--labels`) |
| `mrmpy widths CONFIG --outdir DIR` | partial-width posteriors from a saved chain (`--procs`, `--central`, `--exact`, `--labels`) |
| `mrmpy normalize CONFIG` | anchor the normalization (`--ref-levels`, `--window`, `--plot`) |
| `mrmpy import-azure2 PROJECT.azr` | scaffold/refresh a case YAML from an AZURE2 project — see [AZURE2 interop](07-azure2-interop.md) |
| `mrmpy update-par-azr2out PARAMETERS.out CASE.yaml` | transcribe AZURE2 `parameters.out` into a case YAML |
| `mrmpy update-par-azr2mcmc CHAIN.h5 CASE.yaml` | copy an AZURE2+emcee chain's marginals into priors |

CLI flags override the config's `fit:` section, which overrides the built-in
defaults.

---

[← The YAML configuration](05-configuration.md) · [Wiki home](HOME.md) · [Next: AZURE2 interoperability →](07-azure2-interop.md)
