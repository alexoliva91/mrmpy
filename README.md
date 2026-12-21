# mrmpy

A modified R-matrix model for Trojan Horse Method (THM) reactions, fast enough
for MCMC fits.

mrmpy computes the half-off-energy-shell (HOES) cross sections measured with
the [Trojan Horse Method](https://en.wikipedia.org/wiki/Trojan_Horse_Method).
From the same levels it also computes ordinary on-shell observables (cross
section, S-factor, angular distributions, elastic scattering), so THM and
direct data can be fitted together.

- Any number of interfering levels and channels per `J^pi`, including
  sub-threshold levels.
- Formal and Brune (physical) parametrizations.
- Several datasets per fit, each with its own normalization, resolution and
  energy offset.
- About 3 ms per model evaluation: Coulomb functions are computed once and
  cached on disk.
- AZURE2 vocabulary, and import of AZURE2 projects and results.

## Installation

Python 3.9 or later.

```bash
pipx install mrmpy        # the mrmpy command, in its own environment
pip install mrmpy         # or into the current environment, to import mrmpy
```

From source, with the example template:

```bash
git clone https://github.com/alexoliva91/mrmpy.git && cd mrmpy
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

## Quick start

One YAML file describes a fit: particle pairs, levels with their priors,
reactions, datasets and sampler settings. Start from the commented template:

```bash
cp examples/cases/template.yaml my_reaction.yaml   # edit the >>> EDIT blocks
mrmpy normalize my_reaction.yaml                   # anchor the THM normalization
mrmpy fit my_reaction.yaml --quick                 # short test run
mrmpy fit my_reaction.yaml --init de               # full fit, global search first
```

The template runs as it is, with placeholder data. Each run writes a new
`<case>_<n>` directory with the corner plot, the posterior band, the parameter
tables, the chain and a copy of the input. The first run of a reaction takes
1-2 minutes longer, to build its Coulomb tables.

A minimal configuration:

```yaml
name: A(x,y)B
pairs:
  entrance: {mass1: 1.0, mass2: 12.0, z1: 1, z2: 6, radius: 4.278, separation_energy: 1.5}
  exit:     {mass1: 4.0, mass2: 9.0, z1: 2, z2: 4, radius: 5.0}
levels:
  - jpi: 1-
    energy: {value: 0.10, prior: {normal: [0.10, 0.005]}}    # with a prior: sampled
    widths:
      - {pair: entrance, l: 1, value: 0.30, prior: {uniform: [0.0, 1.0]}}
      - {pair: exit,     l: 1, value: 0.20}                  # without: fixed
reactions:
  - {label: thm, entrance: entrance, exit: exit, binding_energy: 2.225}
datasets:
  - label: run1
    reaction: thm
    sigma_res: 0.020
    norm: {value: 1.0e4, prior: {normal: [1.0e4, 200.0]}}
    data: {file: my_reaction.csv}   # columns E, Y, DY; a header line starts with #
model:
  e_grid: [{start: -0.3, stop: 0.8, step: 1.0e-3}]
  er_bounds: [-0.3, 0.8]
  parametrization: brune
```

From Python:

```python
from mrmpy import load_config, run_fit

spec = load_config("my_reaction.yaml")
curve = spec.curve(spec.theta0(), [0.05, 0.10, 0.20], dataset="run1")
run_fit("my_reaction.yaml", procs=16)
```

## The model in brief

In the HOES cross section the entrance penetrability of ordinary R-matrix
theory is replaced by the THM transfer amplitude

```
M_l(E) = (B - 1) j_l(rho) - rho j_l'(rho),   rho = p R / hbar,   p = sqrt(2 mu (E + binding_energy))
```

The level matrix and the exit channels are those of a conventional R-matrix
code. Levels with the same `J^pi` interfere; different `J^pi`, exit channels
and entrance `(l, s)` add incoherently. A HOES curve is therefore not
comparable with AZURE2 output, while the on-shell observables are.

## Documentation

| | |
|---|---|
| [The physics](docs/wiki/01-physics.md) | formulas and conventions |
| [Installation and first fit](docs/wiki/02-installation-and-quickstart.md) | step by step |
| [Data model](docs/wiki/03-data-model.md), [model engine](docs/wiki/04-model-engine.md) | using mrmpy from Python |
| [Configuration](docs/wiki/05-configuration.md) | every YAML key |
| [Fitting and post-processing](docs/wiki/06-fitting-and-postprocessing.md) | commands, widths, ANCs, predictions, plot labels |
| [AZURE2 import](docs/wiki/07-azure2-interop.md) | from an AZURE2 project or fit |
| [Numerics](docs/wiki/08-numerical-internals.md), [architecture](docs/ARCHITECTURE.md), [spin formalism](docs/SPIN_FORMALISM.md), [benchmark](docs/BENCHMARK.md) | internals |

[`examples/multichannel_demo.py`](examples/multichannel_demo.py) fits synthetic
data for a level with two entrance partial waves and two exit pairs.

## Validation

The HOES branch has been compared with an independent high-precision
calculation of a published THM analysis, and the on-shell branch with
established R-matrix codes. See the
[known limitations](docs/ARCHITECTURE.md#known-limitations).

## References

- A. M. Mukhamedzhanov et al., J. Phys. G **35**, 014016 (2008).
- A. M. Mukhamedzhanov, Phys. Rev. C **84**, 044616 (2011).
- A. M. Mukhamedzhanov, Shubhchintak & C. A. Bertulani, arXiv (2017).
- A. M. Mukhamedzhanov & R. E. Tribble, Phys. Rev. C (1999).
- R. E. Tribble et al., Rep. Prog. Phys. (2014).
- ApJ **708**, 796 (2010); ApJ **723**, 1512 (2010); ApJ **777**, 143 (2013).
- A. M. Lane & R. G. Thomas, Rev. Mod. Phys. **30**, 257 (1958).
- C. R. Brune, Phys. Rev. C **66**, 044611 (2002).
- K. Hagino & N. Takigawa, Prog. Theor. Phys. (2012).

## License

MIT, see [`LICENSE`](LICENSE).
