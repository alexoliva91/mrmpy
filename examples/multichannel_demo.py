"""Synthetic multichannel demo: capabilities a two-channel case lacks.

Exercises ``MRMModel`` on a configuration a two-channel case could
not express:

* **one J^pi level fed by two entrance partial waves** (l = 1 and l = 3,
  same channel spin -> incoherent (l, s) terms, each with its own
  transfer amplitude M_l),
  and
* **two open exit pairs** (``EXIT_A``, ``EXIT_B``) that both enter the
  level matrix (width competition); the measured reaction is ``in -> a``
  while ``EXIT_B`` is an additional open channel.

It uses the AZURE2 **absolute separation-energy** convention with
``energy_frame="excitation"``: the level energy is the compound-nucleus
excitation energy and each :class:`Pair` carries its real separation
energy, so a channel's c.m. energy is ``E_exc - S_pair`` (the data/grid
are entrance c.m.).  Neutral pairs keep the Coulomb tables cheap.

Synthetic data are generated from known parameters; a short emcee run
recovers the resonance energy and the two entrance partial-wave amplitudes
(exit widths and norm fixed -- a single reaction fixes only the entrance
vs. exit *product*).  Per-channel observed widths are printed.

Run:
    python examples/multichannel_demo.py --steps 400 --walkers 32
    python examples/multichannel_demo.py --quick      # tiny smoke run
"""

from __future__ import annotations

import argparse

import numpy as np

from mrmpy import Level, MRMModel, Pair, Reaction

# neutral pairs (fast tables); absolute separation energies (MeV)
IN = Pair(mass1=1, mass2=12, z1=0, z2=6, radius=4.0,
          separation_energy=5.0, name="in")
EXIT_A = Pair(mass1=4, mass2=9, z1=0, z2=4, radius=4.5,
              separation_energy=3.0, name="a")
EXIT_B = Pair(mass1=1, mass2=12, z1=0, z2=6, radius=4.2,
              separation_energy=4.0, name="b")

BINDING_ENERGY = 2.0

#: one J^pi = 2 level fed by two entrance partial waves (l=1, l=3) and two
#: exit pairs; truth widths (g_in1, g_in3, g_a, g_b).  Energy is excitation.
LEVEL = Level("2-", 6.2, {(IN, 1): 0.5, (IN, 3): 0.3,
                          (EXIT_A, 2): 0.4, (EXIT_B, 0): 0.35})

#: measured reaction: in -> a (EXIT_B is an open competitor only)
REACTION = Reaction(entrance=IN, exit=EXIT_A,
                    binding_energy=BINDING_ENERGY, label="in->a")

#: entrance-c.m. grid (= excitation - S_in in [0.3, 2.2])
E_GRID = np.linspace(0.3, 2.2, 220)
ER_BOUNDS = (5.5, 7.0)   # excitation-energy window for the boundary splines


def build_model(**kwargs) -> MRMModel:
    """Build the synthetic multichannel model (truth in ``LEVEL``)."""
    opts = dict(e_grid=E_GRID, energy_frame="excitation",
                er_bounds=ER_BOUNDS, b_step=0.01)
    opts.update(kwargs)
    return MRMModel([LEVEL], REACTION, **opts)


# ---------------------------------------------------------------------------
# synthetic data and likelihood
# ---------------------------------------------------------------------------
def make_data(model, rng, n=40, rel_err=0.05):
    """Synthetic HOES yield: truth + 5% Gaussian noise (entrance c.m.)."""
    e = np.linspace(0.4, 2.0, n)
    truth = model(model.theta0(), e)
    dy = rel_err * truth.max() + 0.05 * rel_err * truth.max()
    y = truth + dy * rng.standard_normal(n)
    return e, y, np.full_like(y, dy)


def _free_indices(model):
    """Resonance energy + the two entrance partial-wave amplitudes."""
    return np.array([model.param_index(LEVEL, "E"),
                     model.param_index(LEVEL, (IN, 1)),
                     model.param_index(LEVEL, (IN, 3))])


FREE_LABELS = ["er", "g_in(l=1)", "g_in(l=3)"]
LO = np.array([6.0, 0.0, 0.0])     # er in the excitation frame
HI = np.array([6.4, 1.5, 1.5])


def log_prob(x, model, theta_full, free_idx, e, y, dy):
    if np.any(x < LO) or np.any(x > HI):
        return -np.inf
    theta = theta_full.copy()
    theta[free_idx] = x
    return -0.5 * np.sum(((y - model(theta, e)) / dy) ** 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--walkers", type=int, default=32)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--burn", type=int, default=100)
    ap.add_argument("--quick", action="store_true",
                    help="tiny run (smoke test): 12 walkers x 10 steps")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.walkers, args.steps, args.burn = 12, 10, 2

    import emcee

    model = build_model()
    theta_full = model.theta0()
    free_idx = _free_indices(model)
    truth = theta_full[free_idx].copy()

    rng = np.random.default_rng(0)
    e, y, dy = make_data(model, rng)

    ndim = len(free_idx)
    p0 = truth + np.array([0.02, 0.05, 0.05]) \
        * rng.standard_normal((args.walkers, ndim))
    p0 = np.clip(p0, LO + 1e-6, HI - 1e-6)

    sampler = emcee.EnsembleSampler(
        args.walkers, ndim, log_prob,
        args=(model, theta_full, free_idx, e, y, dy))
    print(f"sampling: {args.walkers} walkers x {args.steps} steps, "
          f"{ndim} free parameters: {FREE_LABELS}")
    sampler.run_mcmc(p0, args.steps, progress=not args.quick)

    flat = sampler.get_chain(discard=args.burn, flat=True)
    logp = sampler.get_log_prob(discard=args.burn, flat=True)
    best = flat[np.argmax(logp)]

    print("\nrecovered (median +/- 1sigma)   vs   truth:")
    for lab, t, (lo, med, hi) in zip(
            FREE_LABELS, truth, np.percentile(flat, [16, 50, 84], axis=0).T):
        print(f"  {lab:>10s} = {med:7.4f} (+{hi - med:.4f}/-{med - lo:.4f})"
              f"    truth {t:.4f}")

    theta_best = theta_full.copy()
    theta_best[free_idx] = best
    print("\nobserved widths at best fit (MeV), per channel:")
    for ch, w in zip(model.groups[0].channels,
                     model.observed_widths(theta_best)[0][0]):
        print(f"  {ch.pair.name:>4s} l={ch.l}: {complex(w).real:.4e}")

    if args.plot:
        import matplotlib.pyplot as plt

        e_plot = np.linspace(E_GRID[0], E_GRID[-1], 400)
        plt.figure(figsize=(9, 5))
        plt.errorbar(e, y, yerr=dy, fmt="ko", ms=3, label="synthetic data")
        plt.plot(e_plot, model(theta_best, e_plot), "r-", label="best fit")
        plt.plot(e_plot, model(theta_full, e_plot), "b--", lw=1, label="truth")
        plt.xlabel(r"$E_{\rm c.m.}$ (MeV)")
        plt.ylabel("HOES cross section (arb. units)")
        plt.legend()
        plt.tight_layout()
        plt.savefig("multichannel_demo.png", dpi=150)
        print("\nwrote multichannel_demo.png")


if __name__ == "__main__":
    main()
