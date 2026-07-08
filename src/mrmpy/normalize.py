"""Anchor the THM data normalization to a reference resonance.

The THM workflow for the modified R-matrix analysis: the energies and
reduced widths of one or more well-known (usually higher-energy)
resonances are taken from the literature.  The HOES cross section is
computed with ONLY those reference levels active, and the dataset
normalization N is fitted by matching that curve to the data over an
energy window dominated by the reference resonance(s) -- ignoring the
points that belong to the resonances still to be determined.  Only then
is the full modified R-matrix fit run, with N constrained.

Every reaction needs this step at least once, so it lives in the
package: ``mrmpy normalize case.yaml`` on the command line, or
:func:`anchor_normalization` from Python.  The reference-only curve is
obtained by zeroing the reduced-width amplitudes of every non-reference
level (no new Coulomb tables needed), and the one-parameter scale fit
is solved analytically::

    N       = sum(y m / dy^2) / sum(m^2 / dy^2)
    sigma_N = 1 / sqrt(sum(m^2 / dy^2))

with m the unit-normalization smeared model at the data energies in the
window.  Use the result as the Gaussian prior on the reaction norm in
the YAML config::

    norm: {value: ..., prior: {normal: [N, sigma_N]}}
"""

from __future__ import annotations

import numpy as np

from .config import load_config
from .spec import FitSpec


def anchor_normalization(config, ref_levels=None, window=None,
                         plot_path=None, verbose=True) -> dict:
    """Fit the dataset normalization from the reference resonance(s).

    Parameters
    ----------
    config : str or FitSpec
        YAML config path or an already-built spec.
    ref_levels : list of int or "all", optional
        Indices of the literature-fixed reference level(s) into the
        config's ``levels`` list, in declaration order (independent of
        how the levels are assembled into interference groups).  Pass
        ``"all"`` (or set ``ref_levels: all`` in the config) to treat
        every declared level as a reference -- the reference-only curve
        then equals the full model curve, and the fit reduces to a
        plain normalization of the complete literature model to the
        data.  Defaults to the config's ``normalization_anchor.ref_levels``.
    window : (lo, hi), optional
        Energy window (MeV) dominated by the reference resonance(s).
        Defaults to ``normalization_anchor.window``.
    plot_path : str, optional
        Write a diagnostic figure (data, window, reference-only curve)
        to this path; needs matplotlib.
    verbose : bool
        Print the result and the ready-to-paste YAML prior line.

    Returns
    -------
    dict with ``n``, ``sigma_n``, ``chi2``, ``n_points``.
    """
    spec = config if isinstance(config, FitSpec) else load_config(config)
    anchor = spec.anchor or {}
    ref_levels = ref_levels if ref_levels is not None \
        else anchor.get("ref_levels")
    window = window if window is not None else anchor.get("window")
    if ref_levels is None or window is None:
        raise ValueError(
            "no reference levels / window: give ref_levels= and window=, "
            "or add a 'normalization_anchor:' section to the config -- the "
            "reference resonance and its window are a physics choice "
            "specific to each reaction")
    model = spec.model
    levels = model.user_levels
    if isinstance(ref_levels, str):
        if ref_levels.strip().lower() != "all":
            raise ValueError(
                f"ref_levels {ref_levels!r}: the only accepted string "
                "value is 'all'")
        ref_levels = set(range(len(levels)))
    else:
        ref_levels = set(int(i) for i in ref_levels)
    lo, hi = (float(x) for x in window)

    if not ref_levels <= set(range(len(levels))):
        raise ValueError(f"ref_levels {sorted(ref_levels)}: the model has "
                         f"levels 0..{len(levels) - 1}")
    # reference-only parameter vector: zero the widths of every other
    # level, unit normalization.  Indices follow the declaration order
    # of the config's levels list (model.user_levels), *not* the
    # interference-group assembly order -- the two differ when grouped
    # levels are declared non-contiguously.
    theta = spec.theta_full.copy()
    step = float(np.min(np.diff(model.e_grid)))
    for i, lv in enumerate(levels):
        if i in ref_levels:
            continue
        gi, li = model.level_position(lv)
        for c in range(len(model.groups[gi].channels)):
            theta[model.param_index((gi, li), c)] = 0.0
        # a zero-width level contributes nothing, but its bare pole
        # 1/(er - E) must not sit exactly on a grid node
        theta[model.param_index((gi, li), "E")] += 0.5 * step
    theta[model.norm_index()] = 1.0

    E, Y, DY = spec.E, spec.Y, spec.DY
    win = (E >= lo) & (E <= hi)
    if not np.any(win):
        raise ValueError(f"no data points inside the window ({lo}, {hi})")

    m = spec.curve(theta, E[win])
    w = 1.0 / DY[win] ** 2
    denom = np.sum(m ** 2 * w)
    n_hat = float(np.sum(Y[win] * m * w) / denom)
    sigma_n = float(1.0 / np.sqrt(denom))
    chi2 = float(np.sum(((Y[win] - n_hat * m) / DY[win]) ** 2))

    if verbose:
        print(f"{spec.name}: reference level(s) {sorted(ref_levels)}, "
              f"window ({lo}, {hi}) MeV, {int(win.sum())} data points")
        print(f"  N       = {n_hat:.6g}")
        print(f"  sigma_N = {sigma_n:.3g}  ({100 * sigma_n / n_hat:.2f}%, "
              "statistical only)")
        print(f"  chi2 / points = {chi2:.2f} / {int(win.sum())}")
        print("\n  -> in the config's reaction block:  "
              f"norm: {{value: {n_hat:.6g}, "
              f"prior: {{normal: [{n_hat:.6g}, {sigma_n:.3g}]}}}}")

    if plot_path is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        e_plot = spec.e_plot
        curve_plot = n_hat * spec.curve(theta, e_plot)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.axvspan(lo, hi, color="gold", alpha=0.2,
                   label="anchoring window")
        ax.errorbar(E[~win], Y[~win], yerr=DY[~win], fmt="o", color="grey",
                    ms=3.5, lw=1, label="THM data (excluded)")
        ax.errorbar(E[win], Y[win], yerr=DY[win], fmt="o", color="black",
                    ms=3.5, lw=1, label="THM data (anchoring)")
        ax.plot(e_plot, curve_plot, color="darkred", lw=1.8,
                label=f"reference level(s) only, N = {n_hat:.4g}")
        ax.set_xlabel(r"$E_{\rm c.m.}$ (MeV)")
        ax.set_ylabel("HOES cross section (arb. units)")
        ax.set_title(f"{spec.name}: normalization anchoring")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        if verbose:
            print(f"  wrote {plot_path}")

    return dict(n=n_hat, sigma_n=sigma_n, chi2=chi2,
                n_points=int(win.sum()))
