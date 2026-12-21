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

import warnings

import numpy as np

from .config import load_config, resolve_fit_options
from .spec import _COULOMB_CHECK_WARN as _SPEC_COULOMB_CHECK_WARN
from .spec import FitSpec

#: a reduced chi2 above this triggers the "sigma_N is statistical only"
#: warning of the normalization anchor.
_CHI2_RED_WARN = 2.0


#: relative floor (fraction of the curve's maximum over the data range)
#: below which a point is left out of the secondary shape measure
_SHAPE_FLOOR = 1e-6

#: default ``|C_l / M_l|`` warning threshold for :func:`coulomb_term_check`
#: (shared with ``spec.FIT_DEFAULTS["M_coulomb_warn"]``).
_COULOMB_CHECK_WARN: float = _SPEC_COULOMB_CHECK_WARN


def coulomb_term_check(spec, warn=None, *,
                       warn_threshold: float | None = None):
    """Size of the Coulomb external term C_l of the THM transfer amplitude
    M_l, for every HOES reaction of ``spec`` (the term itself stays out of
    the fitted model).

    If C_l is not small compared with M_l, the plane-wave approximation is
    in question, and so are the factorised form of the cross section
    ((ApJ 777, 143 (2013)) Eq. 14) and the reduction of the data
    by dividing the yield by the kinematic factor times |Phi(p_s)|^2.

    Over the energy range of the reaction's data (every dataset with data
    bound to it, energies ``E + de`` at ``spec.theta0()``; model-grid points
    inside that range, or the whole grid if no dataset of the reaction has
    data; points with M_l = 0 excluded), per entrance l: the largest
    and median ``|C_l / M_l|`` (primary) and the energy of the maximum.
    Near a zero of M_l the ratio is large by construction -- the energy of
    the maximum and the median tell a zero of M from a global effect; no
    filtering.  Secondary, per reaction, for information: the median and
    largest relative change of the unsmeared HOES curve when C_l (all l)
    is added, after one free overall rescaling s (least squares on the
    ratio, ``s = sum(r) / sum(r^2)``, change ``|s r - 1|``,
    ``r = y_with / y_without``); evaluated by switching
    ``model.M_coulomb`` on and off around ``model.raw`` (restored on exit).

    ``warn`` / ``warn_threshold`` (default: the resolved ``M_coulomb_warn``
    fit option, itself defaulting to ``_COULOMB_CHECK_WARN``, see
    :func:`mrmpy.config.resolve_fit_options`): a warning string is added to
    the reaction's ``warnings`` when the largest ``|C_l / M_l|`` of a
    reaction exceeds it.  Nothing is printed; see
    :func:`_print_coulomb_report`.

    Returns a list with one dict per HOES reaction: ``reaction``
    (label), ``neutral`` (bool; then nothing else is computed), ``l``
    (``{l: dict(max, e_max, median, n)}``), ``shape`` (``dict(median,
    max)``) and ``warnings`` (list of strings); with a diagnostic
    ``form_factor`` variant (where C_l is undefined) a single
    ``dict(skipped=True, reason=...)`` instead.
    """
    if warn is not None and warn_threshold is not None:
        raise ValueError(
            "coulomb_term_check: pass at most one of 'warn' or "
            "'warn_threshold'")
    if warn is None:
        warn = (warn_threshold if warn_threshold is not None
                else resolve_fit_options(spec.fit_options)["M_coulomb_warn"])
    model = spec.model
    theta = spec.theta0()
    theta_phys = theta[:spec.model.n_params]
    out = []
    if model.form_factor != "pwia":
        msg = "Coulomb term: skipped (diagnostic form_factor variant)"
        return [dict(skipped=True, reason=msg)]
    for ri, rxn in enumerate(model.reactions):
        if rxn.observable != "hoes":
            continue
        res = dict(reaction=rxn.label, neutral=False, l={}, shape=None,
                   warnings=[])
        out.append(res)
        if rxn.entrance.z1 * rxn.entrance.z2 == 0:
            res["neutral"] = True
            continue
        lo, hi = np.inf, -np.inf
        for i, ds in enumerate(spec.datasets):
            if ds.reaction != ri or ds.E is None:
                continue
            de = theta[spec._de_idx[i]] if i in spec._de_idx else ds.de
            lo = min(lo, float(np.min(ds.E)) + de)
            hi = max(hi, float(np.max(ds.E)) + de)
        if lo > hi:                  # no dataset with data: whole grid
            lo, hi = -np.inf, np.inf
        sel = (model.e_grid >= lo) & (model.e_grid <= hi)
        for l, (c, m) in model.coulomb_term(ri).items():
            ok = sel & (m != 0)
            ratio = np.abs(c[ok] / m[ok])
            if not ratio.size:
                continue
            j = int(np.argmax(ratio))
            res["l"][l] = dict(max=float(ratio[j]),
                               e_max=float(model.e_grid[ok][j]),
                               median=float(np.median(ratio)),
                               n=int(ratio.size))
            if ratio[j] > warn:
                res["warnings"].append(
                    f"reaction {rxn.label!r}, l = {l}: max |C_l/M_l| = "
                    f"{ratio[j]:.3g} at E = {model.e_grid[ok][j]:.4g} MeV "
                    f"(median {np.median(ratio):.3g} over the data range) "
                    f"exceeds {warn:g}; the plane-wave approximation, the "
                    "factorised cross section (ApJ 777, "
                    "143 (2013), Eq. 14) and the division of the yield by the "
                    "kinematic factor times |Phi(p_s)|^2 are in question")
        # runs in the parent process, before any worker pool exists
        was = model.M_coulomb
        try:
            model.M_coulomb = False
            y0 = model.raw(theta_phys, ri)
            model.M_coulomb = True
            y1 = model.raw(theta_phys, ri)
        finally:
            model.M_coulomb = was
        # points where the curve without the term is below a small
        # fraction of its maximum are left out, so a near-zero of the
        # curve cannot dominate the rescale
        ok = sel & np.isfinite(y0) & np.isfinite(y1)
        ok &= y0 > _SHAPE_FLOOR * (y0[ok].max() if ok.any() else 0.0)
        if ok.any():
            r = y1[ok] / y0[ok]
            d = np.abs(np.sum(r) / np.sum(r * r) * r - 1.0)
            res["shape"] = dict(median=float(np.median(d)),
                                max=float(d.max()))
    return out


def _announce_coulomb_term(spec):
    """Heads-up printed by the callers before the slow first
    :func:`coulomb_term_check` call (the term is then cached on disk)."""
    model = spec.model
    if model.form_factor == "pwia" and any(
            r.observable == "hoes" and r.entrance.z1 * r.entrance.z2 != 0
            for r in model.reactions):
        print("  computing the Coulomb term C_l for the size check "
              "(first call can take about a minute; cached on disk)",
              flush=True)


def _print_coulomb_report(results):
    """Print the :func:`coulomb_term_check` result."""
    for res in results:
        if res.get("skipped"):
            print("  " + res["reason"], flush=True)
            continue
        label = res["reaction"]
        if res["neutral"]:
            print(f"  Coulomb term, {label}: not applicable "
                  "(neutral entrance)", flush=True)
            continue
        for l, v in res["l"].items():
            print(f"  Coulomb term, {label}, l = {l}: |C/M| max "
                  f"{v['max']:.3g} at E = {v['e_max']:.4g} MeV, median "
                  f"{v['median']:.3g} ({v['n']} grid points)",
                  flush=True)
        if res["shape"]:
            print(f"  Coulomb term, {label}: shape change after "
                  f"rescaling: median {res['shape']['median']:.3g}, "
                  f"max {res['shape']['max']:.3g}", flush=True)
        for w in res["warnings"]:
            warnings.warn(w, RuntimeWarning, stacklevel=2)


def anchor_normalization(config, ref_levels=None, window=None,
                         plot_path=None, verbose=True, dataset=None) -> dict:
    """Fit the dataset normalization from the reference resonance(s).

    Parameters
    ----------
    config : str or FitSpec
        YAML config path or an already-built spec.
    dataset : str, int or None
        Which of ``spec.datasets`` to anchor (a label, a position, or
        ``None``).  ``None`` (the default) auto-selects: if exactly one
        dataset is bound to a ``"hoes"`` reaction, that one is used; if
        several are, a :class:`ValueError` lists the candidate labels and
        asks for an explicit ``dataset=``; if none are, a dedicated
        :class:`ValueError` says so (normalization anchoring is a THM
        concept -- there is nothing sensible to fall back to).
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
    if dataset is None:
        hoes_i = [i for i, ds in enumerate(spec.datasets)
                 if spec.model.reactions[ds.reaction].observable == "hoes"]
        if len(hoes_i) == 1:
            ds_i = hoes_i[0]
        elif len(hoes_i) == 0:
            raise ValueError(
                "anchor_normalization: no dataset in this config is bound "
                "to a 'hoes' reaction; normalization anchoring only "
                "applies to THM data")
        else:
            labels = [spec.datasets[i].name for i in hoes_i]
            raise ValueError(
                f"anchor_normalization: {len(hoes_i)} datasets are bound "
                f"to a hoes reaction ({', '.join(labels)}) -- pass "
                "dataset=<label or index> to pick which one to anchor")
    else:
        ds_i = spec._resolve_dataset(dataset)
    ds0 = spec.datasets[ds_i]
    rxn0 = spec.model.reactions[ds0.reaction]
    if ds0.likelihood == "poisson":
        raise ValueError(
            f"anchor_normalization: dataset {ds0.name!r} has "
            "likelihood='poisson'; the analytic 1/DY^2 scale fit is only "
            "valid for Gaussian errors and Poisson anchoring is not "
            "supported")
    if rxn0.observable != "hoes":
        raise ValueError(
            f"anchor_normalization: reaction {rxn0.label!r} has "
            f"observable={rxn0.observable!r} -- normalization anchoring "
            "is a THM (hoes) concept (an analytic scale fit to a "
            "reference-only curve); point it at a hoes reaction instead")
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
    theta[spec.norm_index(ds_i)] = 1.0

    E, Y, DY = ds0.E, ds0.Y, ds0.DY
    if Y is None:
        label = ds0.name
        raise ValueError(
            f"anchor_normalization: dataset {label!r} is prediction-only "
            "(no data) -- pass dataset=<label or index> naming a "
            "data-bearing hoes dataset instead")
    win = (E >= lo) & (E <= hi)
    if not np.any(win):
        raise ValueError(f"no data points inside the window ({lo}, {hi})")

    try:
        m = spec.curve(theta, E[win], dataset=ds_i)
    except ValueError as exc:
        # The +0.5*step nudge above (needed to keep a zeroed level's
        # bare pole off a grid node) can push that level's energy outside
        # model.er_bounds/b_grid, surfacing here as an unrelated-looking
        # shift_interp range error -- re-raise with context naming this
        # as an anchoring artefact rather than a genuine model error.
        raise ValueError(
            "anchor_normalization: could not evaluate the reference-only "
            "model -- zeroing every non-reference level's widths nudges "
            "its energy by half a grid step (0.5 * min(diff(model.e_grid)))"
            " to keep its bare pole off a grid node, and that nudge "
            "pushed a level's energy outside the model's valid range; "
            f"this is an anchoring artefact, not a genuine model error: "
            f"{exc}") from exc
    w = 1.0 / DY[win] ** 2
    denom = np.sum(m ** 2 * w)
    if not denom > 0:
        raise ValueError(
            "anchor_normalization: the reference-only model is "
            f"identically zero over the window ({lo}, {hi}) MeV -- check "
            "ref_levels and the window")
    n_hat = float(np.sum(Y[win] * m * w) / denom)
    sigma_n = float(1.0 / np.sqrt(denom))
    chi2 = float(np.sum(((Y[win] - n_hat * m) / DY[win]) ** 2))
    dof = max(1, int(win.sum()) - 1)
    chi2_red = chi2 / dof

    if verbose:
        label = ds0.name
        print(f"{spec.name}: reference level(s) {sorted(ref_levels)}, "
              f"window ({lo}, {hi}) MeV, {int(win.sum())} data points")
        print(f"  N       = {n_hat:.6g}")
        print(f"  sigma_N = {sigma_n:.3g}  ({100 * sigma_n / n_hat:.2f}%, "
              "statistical only)")
        print(f"  chi2 / points = {chi2:.2f} / {int(win.sum())}")
        print(f"\n  -> in {label!r}'s dataset block:  "
              f"norm: {{value: {n_hat:.6g}, "
              f"prior: {{normal: [{n_hat:.6g}, {sigma_n:.3g}]}}}}")
        if chi2_red > _CHI2_RED_WARN:
            print(
                f"  WARNING: chi2/dof = {chi2_red:.1f} >> 1 -- the "
                "reference-only model does not describe this window; "
                "sigma_N is statistical only and likely too tight (a "
                "scaled-error convention would quote "
                f"{sigma_n * np.sqrt(chi2_red):.3g}).  Widen the prior or "
                "revisit ref_levels/window.")

    opts = resolve_fit_options(spec.fit_options)
    if verbose and opts["M_coulomb_check"]:
        _announce_coulomb_term(spec)
        _print_coulomb_report(coulomb_term_check(spec, opts["M_coulomb_warn"]))

    if plot_path is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        e_plot = ds0.e_plot
        curve_plot = n_hat * spec.curve(theta, e_plot, dataset=ds_i)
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
