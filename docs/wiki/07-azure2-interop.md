# 7. AZURE2 import

Three commands fill a case file from AZURE2. They change only the affected
numbers; comments and formatting are kept.

| from | command | fills |
|------|---------|-------|
| `project.azr` | `import-azure2` | pairs, levels (`J^pi`, energy), entrance and exit of the first reaction |
| `parameters.out` | `update-par-azr2out` | level energies and width amplitudes |
| emcee chain `.h5` | `update-par-azr2mcmc` | normal priors from the posterior |

Level energies and widths have the same meaning in both codes in Brune mode;
[HOES cross sections do not](01-physics.md#comparison-with-azure2). The last
two commands refuse a case with a
[split `J^pi`](03-data-model.md#interference-groups).

## `import-azure2`

```bash
mrmpy import-azure2 project.azr -o my_reaction.yaml          # new file
mrmpy import-azure2 project.azr -o my_reaction.yaml --force  # refresh an existing one
```

A new file has zero, fixed widths, and `>>> EDIT` marks where the project has
no information: binding energy, grid and data. Pair `mass1`/`mass2` values are
populated automatically with exact AME2020 atomic masses in u (Wang et al.,
*Chinese Physics C* **45**, 030003 (2021)) looked up from each pair's `(Z, A)`
in the `.azr` file; if an isotope is outside the built-in table ($Z = 0..20$
plus $^{44}\text{Ti}, ^{56}\text{Fe}, ^{56}\text{Ni}$), mrmpy emits a
`UserWarning` and falls back to integer `A`. A refresh keeps the widths of the
levels that match in `J^pi` and energy, adds new levels and reports the dropped
ones.

## `update-par-azr2out`

```bash
mrmpy update-par-azr2out parameters.out my_reaction.yaml --azr project.azr
```

The case must use `parametrization: brune`. Levels are matched by `J^pi` and
energy (`--tol`, 1e-3 MeV), channels by pair and `l`. Whatever is in only one
of the two files is reported. With `--azr` the pairs are identified from the
project; without it the order of `pairs:` must be that of AZURE2, and the
command stops if it detects a mismatch.

Existing priors are moved to the new values; `--prior-frac F --prior-floor c`
also sets their width to `F·|value| + c`. Parameters without a prior get a
normal one, with `F = 0.5` for widths and a sigma of `--energy-prior-sigma`
(default `--tol`) for energies.

## `update-par-azr2mcmc`

```bash
mrmpy update-par-azr2mcmc chain.h5 my_reaction.yaml --azr project.azr
```

Writes the mean and standard deviation of each column verbatim as a normal
prior. The case must declare both `model.parametrization: brune` and
`model.energy_frame: excitation` (otherwise the command refuses before writing
anything).

`update-par-azr2mcmc` expects `pyazr` RWA chains
(`params_rwa`: Brune excitation energies in MeV and reduced-width amplitudes
$\tilde{\gamma}$ in $\text{MeV}^{1/2}$), not BRICK or AZURE2
observed-width chains ($\pm\Gamma$ in eV, ANCs $\pm C$ in $\text{fm}^{-1/2}$,
or `--no-transform` formal widths). No unit or width-to-RWA conversion is
performed, and a `UserWarning` is always emitted as a reminder to verify the
chain's parametrization and units.

The chain has no labels: they are rebuilt from the project that produced it, so
use the same `.azr`, or give them with `--labels`. The command stops if the
number of columns does not match. Normalization columns (`n_*`, `TT_*`) are
skipped.
