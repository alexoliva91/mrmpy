"""Post-processing of a saved chain: regenerate plots, derive width PDFs.

Two public entry points, both operating on the output directory of a
previous :func:`mrmpy.fit.run_fit` run (CLI: ``mrmpy plot`` /
``mrmpy widths``):

* :func:`replot` — regenerate the stage-3 outputs (corner plot,
  parameter table, posterior cross-section band) from the stored chain,
  without resampling.
* :func:`compute_widths` — derive the **full posterior PDFs of the
  observed partial widths** (and, for bound channels, of the squared
  ANCs) by pushing *every* retained chain sample through
  :meth:`MRMModel.observed_widths` and summarizing the transformed
  samples.

Why per-sample transformation is mandatory (not plugging posterior
summaries of the reduced widths into the width formula): the map
``Gamma_c = 2 P_c(E_R) gamma_c^2 / (1 + sum gamma^2 dS/dE)`` is a
multivariate function of correlated parameters, non-affine, and
two-to-one in each signed amplitude.  Means do not commute with it
(Jensen bias), modes do not (Jacobian shift), and credible-interval
endpoints commute only for sign-definite, effectively-univariate
posteriors — and fail by orders of magnitude when a gamma posterior
straddles zero.  Summarizing the transformed samples is exact for every
summary.

Channel classification (by *sample*, not by central value):

* channel energy ``E_R + offset > 0`` for all retained samples — a real
  observed width Gamma (MeV);
* ``< 0`` for all samples — a bound channel: Gamma is the analytically
  continued (complex) value and not a physical width, so the squared
  ANC (fm^-1) via :meth:`MRMModel.anc2` is reported instead;
* threshold-straddling posteriors — flagged as ``mixed``; the raw
  (complex) samples are stored but no single summary is quoted, because
  the quantity is physically inhomogeneous across the posterior.

In the formal parametrization only the reference level's parameters
(each group's lowest-energy level, or the one flagged ``boundary_level``)
are physical, so for formal-mode models with interference
groups every sample is converted with :meth:`MRMModel.to_physical`
before the transform (noted in the table header).
"""

from __future__ import annotations

import functools
import os
import time

import numpy as np

from . import fit as _fit
from .config import load_config
from .spec import FitSpec


def _load_spec(config):
    """Accept a YAML path or a FitSpec; register it for pool workers."""
    spec = config if isinstance(config, FitSpec) else load_config(config)
    return spec, _fit.register_spec(spec)


def replot(config, *, outdir, procs=None, central=None, labels=None,
          yscale=None, plot_frame=None, plot_levels=None) -> dict:
    """Regenerate plots and tables from the chain saved in ``outdir``.

    ``config`` is the case's YAML path (or a built FitSpec); ``central``
    overrides the config's ``fit.central``, ``labels``
    (``"plain"``/``"tex"``) the config's ``fit.labels``, ``yscale``
    (``"linear"``/``"log"``) the config's ``fit.yscale``, ``plot_frame``
    (``"cm"``/``"excitation"``) the config's ``fit.plot_frame``, and
    ``plot_levels`` (bool) the config's ``fit.plot_levels`` (overlay each
    level's energy posterior -- mode + 95% CI -- on the figure) -- all
    for the posterior-ensemble cross-section plot.  Returns the run
    diagnostics (fit-only fields ``chi2_trf``/``acceptance``/
    ``converged`` are None).
    """
    spec, key = _load_spec(config)
    opts = _fit._resolve_options(spec, dict(central=central, labels=labels,
                                            yscale=yscale,
                                            plot_frame=plot_frame,
                                            plot_levels=plot_levels))
    run = _fit._load_run(spec, outdir)
    os.makedirs(os.path.join(outdir, "figures"), exist_ok=True)
    with _fit._pool(procs) as pool:
        st3 = _fit._stage3(spec, key, outdir, pool, run, opts["central"],
                           labels=opts["labels"], yscale=opts["yscale"],
                           plot_frame=opts["plot_frame"],
                           plot_levels=opts["plot_levels"])
    print(f"  plots + tables in {st3['t_plot_s']:.0f} s "
          f"(wrote {st3['qfile']}, {st3['pfile']})", flush=True)
    return dict(name=spec.name, tag=spec.tag, outdir=outdir,
                central=opts["central"], chi2_trf=None, converged=None,
                acceptance=None, tau_max=run["tau_max"], ess=run["ess"],
                steps_stored=run["steps"], walkers=run["nwalk"],
                posterior_samples=int(run["flat"].shape[0]),
                t_plot_s=st3["t_plot_s"])


# ---------------------------------------------------------------------------
# partial-width posteriors
# ---------------------------------------------------------------------------
def _widths_for(key, exact, x):
    """Pool worker: one retained sample -> [physical resonance energy per
    level] + [flattened complex width vector], both in groups -> levels
    (-> channels) order.  The energies come from the same (Brune-converted
    where applicable) theta the widths are derived from."""
    spec = _fit._get_spec(key)
    m = spec.model
    # physics-only prefix: the model does not own the nuisance
    # (norm/de) tail FitSpec.full() appends
    theta = _fit._physical_theta(spec, x)
    rows = m.observed_widths(theta, fast=not exact, _physical=True)
    ers = [theta[m.param_index((gi, li), "E")]
           for gi, g in enumerate(m.groups) for li in range(len(g.levels))]
    return np.array([*ers, *(w for glev in rows for row in glev
                             for w in row)], dtype=complex)


def _anc_for(key, level_pos, ci, x):
    """Pool worker: one retained sample -> ``(C^2, C~^2)`` of one bound
    channel (see :meth:`MRMModel.anc2`)."""
    spec = _fit._get_spec(key)
    m = spec.model
    return m._anc2_both(level_pos, ci, spec.full(x)[:m.n_params])


def _domain_flagged_levels(model):
    """(gi, li) -> True for every level appearing in a Brune mass-matrix
    ``|M_ij| > 1`` violating pair (:meth:`MRMModel.domain_report`,
    evaluated once at ``theta0`` -- a structural diagnostic of the
    declared level scheme, not a per-sample quantity).  ``{}`` for a
    formal-mode model (``domain_report`` is only defined in brune mode)
    or a brune-mode model with no multi-level group.  A level in a
    violating pair has no real formal counterpart, so *any* single-level
    summary derived from it -- an observed width Gamma_obs foremost --
    is not a physical quantity; see the Brune mass-matrix domain
    condition described in ``docs/ARCHITECTURE.md``'s "The level matrix
    and cross section" section.  This is a WARN-ONLY annotation on the
    postprocess output, never a refusal."""
    if model.parametrization != "brune":
        return {}
    flagged = {}
    for gi, (g, report) in enumerate(zip(model.groups, model.domain_report())):
        if report is None or not report.violating_pairs:
            continue
        for p in report.violating_pairs:
            flagged[(gi, p["i"])] = g.label
            flagged[(gi, p["j"])] = g.label
    return flagged


def _channel_meta(model):
    """Level and channel metadata in the flattened groups -> levels ->
    channels order used by :func:`_widths_for`.  Returns
    ``(levels, channels)`` with ``levels = [(energy_name, (gi, li))]`` and
    ``channels = [(name, (gi, li), ci, offset, level_flat_index)]``."""
    names = model.param_names
    levels, channels = [], []
    for gi, g in enumerate(model.groups):
        for li in range(len(g.levels)):
            lj = len(levels)
            levels.append((names[model.param_index((gi, li), "E")],
                           (gi, li)))
            for ci, ch in enumerate(g.channels):
                channels.append((names[model.param_index((gi, li), ci)],
                                 (gi, li), ci, model.offsets[ch.pair], lj))
    return levels, channels


def _widths_impl(spec, key, outdir, pool, flat, central, exact=False,
                 labels="plain", anc="tilde"):
    """Core width-posterior computation on already-retained samples.
    ``anc`` (``"tilde"``/``"plain"``) selects which ANC^2 convention is
    the primary one (summary dict, corner plot, ``<name>`` npz key); the
    table and the npz carry both."""
    m = spec.model
    tag = spec.tag
    n = flat.shape[0]
    t0 = time.perf_counter()
    formal_converted = _fit._formal_multilevel(m)

    lev_meta, ch_meta = _channel_meta(m)
    names = [mt[0] for mt in ch_meta]
    nlev = len(lev_meta)
    # Levels whose Brune M fails |M_ij| <= 1 for some partner in
    # their group -- see _domain_flagged_levels; additive/warn-only, does
    # not change any computed value below.
    flagged_levels = _domain_flagged_levels(m)
    # Levels whose J^pi group has >1 level -- their observed widths are
    # the per-level Thomas approximation
    approx = [len(m.groups[mt[1][0]].levels) > 1 for mt in ch_meta]

    # every retained sample through observed_widths (the exact procedure;
    # see module docstring); the worker also returns the physical
    # resonance energies of the same converted theta
    mapper = pool.map if pool is not None else lambda f, it: list(map(f, it))
    W_all = np.array(mapper(functools.partial(_widths_for, key, exact), flat))
    er = np.real(W_all[:, :nlev])
    W = W_all[:, nlev:]

    # channel energies per sample decide the physical meaning of the
    # transform, so classify by sample, never by a central value
    kinds = []
    for _, _, _, off, lj in ch_meta:
        e_ch = er[:, lj] - m._eshift + off
        if np.all(e_ch > 0):
            kinds.append("gamma")
        elif np.all(e_ch < 0):
            kinds.append("anc2")
        else:
            kinds.append("mixed")

    samples = {}
    anc_both = {}           # npz-only: <name>.C2 and <name>.Ct2
    for j, kind in enumerate(kinds):
        if kind == "gamma":
            samples[names[j]] = np.real(W[:, j])
        elif kind == "anc2":
            _, level_pos, ci, _, _ = ch_meta[j]
            both = np.array(mapper(
                functools.partial(_anc_for, key, level_pos, ci), flat))
            anc_both[names[j] + ".C2"] = both[:, 0]
            anc_both[names[j] + ".Ct2"] = both[:, 1]
            samples[names[j]] = both[:, 0 if anc == "plain" else 1]
        else:
            print(f"  WARNING: {names[j]}: the resonance energy straddles "
                  "this channel's threshold across the posterior -- the "
                  "derived width is not a homogeneous physical quantity; "
                  "raw complex samples stored, no summary quoted",
                  flush=True)
            samples[names[j]] = W[:, j]          # raw complex, unsummarized

    # Warn once per flagged level (not once per channel) that its
    # channels' Gamma_obs/ANC^2 below are not physical quantities -- see
    # _domain_flagged_levels.
    warned_levels = set()
    for j, (name, level_pos, _, _, lj) in enumerate(ch_meta):
        jpi_label = flagged_levels.get(level_pos)
        if jpi_label is None or level_pos in warned_levels:
            continue
        warned_levels.add(level_pos)
        print(f"  WARNING: {lev_meta[lj][0]} (J^pi {jpi_label}): this "
              "level's Brune mass matrix M has |M_ij| > 1 with another "
              "level in its group -- no real formal counterpart exists, "
              "so its observed width(s)/ANC^2 below are not physical "
              "quantities (see mrmpy.brune.domain_report for the full "
              "pairwise report)", flush=True)

    # ---- summary table -------------------------------------------------
    csuf = "" if central == "median" else f"_{central}"
    kind_label = {"gamma": "Gamma [MeV]", "mixed": "mixed"}
    anc_rows = (("Ct2", "C~^2 [fm^-1]"), ("C2", "C^2 [fm^-1]"))
    if central == "mode":
        cdesc = "mode (most probable value)"
    else:
        cdesc = "median"
    wfile = os.path.join(outdir, f"widths_{tag}{csuf}.dat")
    with open(wfile, "w") as f:
        f.write(f"# {spec.name} observed-width posteriors: marginal "
                f"{cdesc} with the 95% credible interval, computed by "
                "transforming every\n# retained chain sample (never by "
                "transforming parameter summaries -- the map does not "
                "commute with mean/mode/quantiles)\n")
        f.write(f"# {n} posterior samples | penetrability/shift: "
                f"{'exact mpmath' if exact else 'fast spline tables'}"
                + (" | formal -> physical (Brune) conversion applied "
                   "per sample" if formal_converted else "") + "\n")
        f.write("# kinds: Gamma = observed partial width (channel open "
                "for every sample); C~^2, C^2 = squared ANC (channel "
                "bound for every sample;\n#        C~ = l! C / Gamma(l+1+eta), "
                "Tribble et al., Rep. Prog. Phys., 2014, Eq. 2.16);\n"
                "#        mixed = threshold-"
                "straddling posterior, no summary (see the npz for the "
                "raw samples)\n")
        if warned_levels:
            f.write("# * = this level's Brune M has |M_ij| > 1 with "
                    "another level in its group -- no real formal "
                    "counterpart exists, so Gamma_obs/ANC^2 is not a "
                    "physical quantity there\n")
        if any(approx):
            f.write("# ~ = observed width/ANC^2 of a level sharing its "
                    "J^pi group with other levels: per-level Thomas "
                    "approximation (Lane & Thomas, Rev. Mod. Phys., 1958, "
                    "Eqs. XII.3.3-3.6; Brune, Phys. Rev. C, 2002, "
                    "Eq. 16)\n")
        f.write(f"#\n# {'parameter':<16s} {'kind':>14s} {cdesc.split()[0]:>14s} "
                f"{'+95%':>13s} {'-95%':>13s} {'q2.5':>14s} {'q97.5':>14s}\n")
        for name, kind, level_pos, ap in zip(names, kinds,
                                             (mt[1] for mt in ch_meta),
                                             approx):
            flag = ("*" if level_pos in flagged_levels else "") \
                + ("~" if ap else "")
            if kind == "mixed":
                f.write(f"  {name + flag:<16s} {'mixed':>14s} {'--':>14s} "
                        f"{'--':>13s} {'--':>13s} {'--':>14s} {'--':>14s}\n")
                continue
            rows = ([(anc_both[f"{name}.{sfx}"], lab)
                     for sfx, lab in anc_rows] if kind == "anc2"
                    else [(samples[name], kind_label[kind])])
            for col, lab in rows:
                lo, hi = np.percentile(col, [2.5, 97.5])
                c = (_fit._marginal_modes(col[:, None])[0]
                     if central == "mode" else float(np.median(col)))
                f.write(f"  {name + flag:<16s} {lab:>14s} {c:14.6g} "
                        f"{hi - c:+13.6g} {-(c - lo):+13.6g} {lo:14.6g} "
                        f"{hi:14.6g}\n")

    # ---- full posterior samples (the PDFs) ------------------------------
    # central-estimate independent, so no _<central> suffix; the physical
    # resonance-energy samples ship alongside the widths (kind "er")
    ename = [nm for nm, _ in lev_meta]
    sfile = os.path.join(outdir, f"width_samples_{tag}.npz")
    np.savez(sfile, **{nm: er[:, lj] for lj, nm in enumerate(ename)},
             **samples, **anc_both,
             **{"_kinds": np.array(["er"] * nlev + kinds),
                "_names": np.array(ename + names),
                "_approx": np.array([False] * nlev + approx)})

    # ---- corner plot: resonance energies + summarizable channels --------
    # same column order as the sampled-parameter corner (each level's E,
    # then its channels), with the reduced widths swapped for the derived
    # Gamma/ANC^2 posteriors; fixed (zero-variance) columns are skipped
    tex = spec.tex_label_maps() if labels == "tex" else None
    ffile = None
    cols, clabels = [], []
    for lj, nm in enumerate(ename):
        if np.std(er[:, lj]) > 0:
            cols.append(er[:, lj])
            clabels.append(tex["width"].get(nm, nm) if tex else nm)
        for j, mt in enumerate(ch_meta):
            if mt[4] != lj or kinds[j] == "mixed" \
                    or np.std(samples[names[j]]) == 0:
                continue
            cols.append(samples[names[j]])
            key_map = ("width" if kinds[j] != "anc2"
                       else "anc2" if anc == "plain" else "anc2t")
            clabels.append(
                tex[key_map].get(names[j], names[j]) if tex else
                names[j] + (f" [{'C2' if anc == 'plain' else 'Ct2'}]"
                            if kinds[j] == "anc2" else ""))
    if cols:
        _, corner, plt = _fit._import_mcmc()
        data = np.column_stack(cols)
        fig = corner.corner(data, labels=clabels,
                            range=_fit._corner_ranges(data),
                            quantiles=_fit._CREDIBLE_QUANTILES, show_titles=True,
                            title_fmt=".3g", title_kwargs={"fontsize": 9},
                            label_kwargs={"fontsize": 10})
        fig.suptitle(f"{spec.name} derived width posteriors "
                     f"({n} samples)", fontsize=14)
        ffile = os.path.join(outdir, "figures", f"{tag}_widths{csuf}.png")
        fig.savefig(ffile, dpi=110, bbox_inches="tight")
        plt.close(fig)

    files = [p for p in (wfile, sfile, ffile) if p]
    print(f"  width posteriors ({n} samples x {len(names)} channels) in "
          f"{time.perf_counter() - t0:.0f} s (wrote "
          + ", ".join(files) + ")", flush=True)
    summary = {nm: dict(kind=k,
                        q2_5=float(np.percentile(samples[nm], 2.5)),
                        median=float(np.median(samples[nm])),
                        q97_5=float(np.percentile(samples[nm], 97.5)))
               for nm, k in zip(names, kinds) if k != "mixed"}
    return dict(names=names, kinds=kinds, summary=summary,
                n_samples=int(n), files=files)


def compute_widths(config, *, outdir, procs=None, central=None,
                   exact=False, labels=None, anc=None) -> dict:
    """Derive the partial-width (and bound-channel ANC^2) posterior PDFs
    from the chain saved in ``outdir``.

    Pushes every retained sample through
    :meth:`MRMModel.observed_widths` (see the module docstring for why
    that is the only correct procedure and how channels are classified).
    ``exact=True`` recomputes penetrability and shift derivative with the
    exact mpmath primitives per sample (slow; for final numbers).
    ``labels`` (``"plain"``/``"tex"``) overrides the config's
    ``fit.labels`` for the corner-plot axis labels; ``anc``
    (``"tilde"``/``"plain"``) overrides ``fit.anc``, the primary ANC^2
    convention (both are always tabulated).

    Writes ``widths_<tag>.dat`` (summary table),
    ``width_samples_<tag>.npz`` (the full posterior samples, including
    the physical resonance-energy samples per level) and
    ``figures/<tag>_widths.png`` (corner plot over the resonance
    energies and derived quantities, mirroring the sampled-parameter
    corner's column order); returns
    ``{names, kinds, summary, n_samples, files}``.
    """
    spec, key = _load_spec(config)
    opts = _fit._resolve_options(spec, dict(central=central, labels=labels,
                                            anc=anc))
    run = _fit._load_run(spec, outdir)
    os.makedirs(os.path.join(outdir, "figures"), exist_ok=True)
    with _fit._pool(procs) as pool:
        return _widths_impl(spec, key, outdir, pool, run["flat"],
                            central=opts["central"], exact=exact,
                            labels=opts["labels"], anc=opts["anc"])
