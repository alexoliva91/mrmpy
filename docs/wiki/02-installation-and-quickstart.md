# 2. Installation and first fit

## Installation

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

Python 3.9 or later. Every option installs the `mrmpy` command. The
template used below comes with the source.

## Try the template

```bash
mrmpy fit examples/cases/template.yaml --quick --outdir /tmp/mrmpy_test
```

This fits placeholder data with a short chain. The first run builds the
Coulomb tables (1-2 minutes) and stores them in `~/.cache/mrmpy`; later runs
load them.

## Fit your reaction

1. Copy the template and edit the blocks marked `>>> EDIT`:

   ```bash
   cp examples/cases/template.yaml my_reaction.yaml
   ```

   A parameter with a `prior:` is sampled; without one it is fixed. The keys
   are described in [the configuration page](05-configuration.md). An AZURE2
   project can [provide the pairs and levels](07-azure2-interop.md).

2. Anchor the THM normalization to a known resonance, and paste the printed
   prior into the dataset's `norm:`:

   ```bash
   mrmpy normalize my_reaction.yaml
   ```

3. Test, then fit:

   ```bash
   mrmpy fit my_reaction.yaml --quick
   mrmpy fit my_reaction.yaml --init de      # global search for the starting point
   ```

4. Derive partial widths and ANCs from the chain:

   ```bash
   mrmpy widths my_reaction.yaml --outdir my_reaction_1
   ```

Each fit writes a new `<case>_<n>` directory in the current directory, with the
corner plot, the posterior bands, the parameter and quantile tables, the HDF5
chain and a copy of the input files.

## From Python

The configuration builds ordinary Python objects, which can also be built by
hand:

```python
import numpy as np
from mrmpy import Pair, Level, Reaction, MRMModel
from mrmpy.spec import DataSet, FitSpec

xA = Pair(mass1=1.0, mass2=12.0, z1=1, z2=6, radius=4.3, separation_energy=1.5, name="xA")
yB = Pair(mass1=4.0, mass2=9.0, z1=2, z2=4, radius=5.0, name="yB")
levels = [
    Level("1-", -0.05, {(xA, 1): 0.40, (yB, 1): 0.30}),   # the two 1- levels interfere
    Level("1-",  0.30, {(xA, 1): 0.20, (yB, 1): 0.50}),
    Level("2+",  0.25, {(xA, 2): 0.25, (yB, 2): 0.15}),
]
model = MRMModel(levels, Reaction(entrance=xA, exit=yB, binding_energy=2.225),
                 e_grid=np.arange(-0.3, 0.8, 0.001))

E = np.array([0.05, 0.10, 0.20, 0.40])
y = model(model.theta0(), E)                  # cross section, no resolution or norm

data = DataSet(reaction=0, E=E, Y=np.array([1200, 3500, 8200, 2400]),
               DY=np.array([300, 500, 900, 400]), e_plot=np.linspace(-0.1, 0.5, 400),
               label="run1", norm=1.0e4, sigma_res=0.020)
spec = FitSpec("A(x,y)B", model, datasets=[data], priors={})
y = spec.curve(spec.theta0(), E, dataset="run1")   # with resolution and norm
```
