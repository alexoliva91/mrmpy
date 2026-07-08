# 7. AZURE2 interoperability

[← Fitting & post-processing](06-fitting-and-postprocessing.md) · [Wiki home](HOME.md) · [Next: Numerical internals →](08-numerical-internals.md)

If you already have an [AZURE2](https://azure.nd.edu/) fit of the same level
scheme, you don't have to retype it. mrmpy has **three verbs, one per AZURE2
artifact**, that build or update a case YAML while preserving every comment and
bit of formatting (they edit the YAML at the character level, splicing only the
numbers that change). All three are in `mrmpy.azure2` and exposed both as CLI
subcommands and as Python functions.

| AZURE2 artifact | verb | what it fills in |
|-----------------|------|------------------|
| project file `project.azr` | `import-azure2` | `pairs:`, `levels:` (`J^pi` + energy), `reaction.entrance`/`exit` |
| `parameters.out` | `update-par-azr2out` | physical (Brune) level energies and reduced-width amplitudes |
| emcee `.h5` chain | `update-par-azr2mcmc` | per-column posterior mean/std → Gaussian priors |

> **Caveat that matters for the physics.** mrmpy and AZURE2 compute *different
> observables* (see [The physics](01-physics.md#relation-to-conventional-r-matrix)).
> These verbs transcribe the **interior** R-matrix parameters — level energies
> and reduced widths — which *are* shared between the two codes. They give you a
> correct starting point for a THM refit, not a finished THM result.

**Contents**

- [`import-azure2` — the project scaffold](#import-azure2)
- [`update-par-azr2out` — physical parameters](#update-par-azr2out)
- [`update-par-azr2mcmc` — a posterior chain](#update-par-azr2mcmc)

---

## `import-azure2`

Builds or refreshes a case YAML's `pairs:`, `levels:` (`J^pi` and energy only)
and `reaction.entrance`/`exit` from the AZURE2 project file.

```bash
mrmpy import-azure2 project.azr -o my_reaction.yaml           # create a scaffold
mrmpy import-azure2 project.azr -o my_reaction.yaml --force   # refresh in place
```

```python
from mrmpy import import_azure2_project
import_azure2_project("project.azr", out="my_reaction.yaml", overwrite=True)
```

- **Target does not exist → a new scaffold.** The levels are written out in full
  (`J^pi`, energy, an interference group per `J^pi`) with zero, fixed,
  placeholder widths (`l: 0`, since a `.azr` alone cannot reliably give `l`/`s`).
  The sections a `.azr` cannot provide — real isotope masses, the reaction's
  binding energy, the model grid, and the data — are left as clearly marked
  `>>> EDIT` placeholders.
- **Target exists + `--force` (or you answer the confirmation prompt) → a
  surgical refresh.** `pairs:`, `levels:` and `reaction.entrance`/`exit` are
  replaced in place, at the character level: levels matched by `J^pi` + energy
  keep their existing `widths:` **verbatim** (comments, priors and all); unmatched
  new levels get zero-placeholder widths; levels no longer in the `.azr` are
  dropped and reported. Everything else — `name:`, `model:`, `data:`, `fit:`,
  every other `reaction:` key — is untouched.

The command prompts `y/N` when overwriting an existing file, and fails closed off
a non-tty unless `--force` is given.

## `update-par-azr2out`

Transcribes AZURE2's physical (Brune) level energies and reduced-width amplitudes
(`g_int`) into the matching levels of an **existing** case YAML, editing only the
affected numbers.

```bash
mrmpy update-par-azr2out parameters.out my_reaction.yaml
mrmpy update-par-azr2out parameters.out my_reaction.yaml --out updated.yaml
```

```python
from mrmpy import update_config_from_azure2
update_config_from_azure2("parameters.out", "my_reaction.yaml",
                          prior_frac=0.5, prior_floor=0.0)
```

- **Matching.** Levels are matched by `J^pi` and energy (within `--tol`, default
  `1e-3` MeV), channels by orbital `l`. Anything present in only one of the two
  files is reported, never guessed. A matched level with no `widths:` key yet
  (e.g. straight out of `import-azure2`) has one inserted, positionally from the
  YAML's own declared pair order.
- **Priors that already exist.** A `normal` prior is re-centred on the new value;
  a `uniform` prior's bounds shift by the same delta (keeping the range width).
  `--prior-frac F --prior-floor c` optionally reset each *width* prior's half-width
  to `|value|·F + c` around the new value. An already-existing *energy* prior's
  width is never rescaled this way — only its mean re-centred.
- **Parameters with no prior yet.** A width or energy transcribed from
  `parameters.out` that has no prior at all yet (every width is fixed straight out
  of an `import-azure2` scaffold) gets a **brand-new default Gaussian prior**
  rather than silently staying fixed forever:
  - a width gets `{normal: [g_int, sigma]}`, `sigma = |g_int|·F + c` (`F`
    defaulting to `0.5`);
  - a level energy gets a deliberately **narrow** `{normal: [E_level, sigma]}`,
    `sigma` defaulting to `--tol` (a small absolute MeV value, since energies can
    sit near zero) unless `--energy-prior-sigma` is given.

  This last behaviour prevents a subtle failure mode: without it, a scaffold's
  only would-be-fittable parameter could stay fixed and trip `load_config`'s
  "nothing to fit" guard with no obvious cause.

Full signature:

```
update_config_from_azure2(parameters, config, *, out=None, tol=1e-3,
                          prior_frac=None, prior_floor=0.0,
                          energy_prior_sigma=None)
```

## `update-par-azr2mcmc`

Copies an AZURE2+emcee posterior chain's marginal mean/std, column by column,
into the matching parameter's `prior: {normal: [mean, std]}`.

```bash
mrmpy update-par-azr2mcmc chain.h5 my_reaction.yaml --azr project.azr
mrmpy update-par-azr2mcmc chain.h5 my_reaction.yaml --labels "E:1-@0.1" "W:1-@0.1:c1" ...
```

```python
from mrmpy import update_config_from_mcmc_chain
update_config_from_mcmc_chain("chain.h5", "my_reaction.yaml", azr="project.azr")
```

The `.h5` file carries **no column labels** — the labels are an AZURE2-side
artifact not stored in the file. Its columns are exactly the fit's floated
variables, level by level in **`.azr` file order** (not re-sorted): for each
level, its energy (if not fixed) followed by its partial widths in `.azr` row
order (each, if not fixed).

- **Reconstructing the labels.** Pass `--azr` (add `--parameters` too to
  disambiguate `l`/`s`) and the column labels are reconstructed automatically in
  that order; or give them explicitly with `--labels`. The reconstructed labels
  are mrmpy's own self-describing scheme (`E:{J^pi}@{energy}` /
  `W:{J^pi}@{energy}:c{c}`), not AZURE2's native label strings.
- **Why file order, not a re-sort.** Reading a chain always requires the *same*
  `.azr` that produced it, whose on-disk order is the one AZURE2 itself used to
  build the column list. Two distinct levels can legitimately share both `J` and
  energy with different parity, so any re-sort risks disagreeing with AZURE2's own
  column order in exactly that case. File order is authoritative.
- **Skipped columns.** `n_*`/`TT_*` columns (AZURE2 normalization /
  target-integration parameters) are skipped and reported, not an error.
- **Safety.** The command checks the reconstructed column count against the
  chain's and **fails clearly** on a mismatch (e.g. a mismatched `.azr`/chain
  pair) rather than silently misaligning columns.

Full signature:

```
update_config_from_mcmc_chain(chain, config, *, out=None, azr=None,
                              parameters=None, labels=None, discard=0, thin=1)
```

---

[← Fitting & post-processing](06-fitting-and-postprocessing.md) · [Wiki home](HOME.md) · [Next: Numerical internals →](08-numerical-internals.md)
