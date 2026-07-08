"""The fit specification: model + data + priors, ready for a sampler.

A :class:`FitSpec` bundles everything one reaction fit needs -- the built
:class:`~mrmpy.model.MRMModel`, the experimental data, the priors on the
free parameters, and the derived plumbing (``FREE``/``LO``/``HI``/
``INITIAL``/``MASK``, the log-prior and the log-probability) that the fit
driver (:mod:`mrmpy.fit`) and emcee consume.  It is usually built from a
YAML config by :func:`mrmpy.config.load_config`, but can be assembled
directly from Python for non-standard cases.
"""

from __future__ import annotations

import os

import numpy as np
from scipy import stats

#: fit-driver option names/defaults -- the single source of truth shared
#: by the YAML ``fit:`` schema (config.py), the pipeline defaults
#: (fit.py) and the CLI flag choices (cli.py); tests assert they stay in
#: sync, so extend them here, not in the consumers
FIT_DEFAULTS = dict(walkers=0, max_steps=5000, thin_by=10, moves="stretch",
                    init="initial", seed=42, central="median", widths=False,
                    labels="plain", yscale="linear", plot_frame="cm")
MOVE_NAMES = ("stretch", "de", "mix")
INIT_NAMES = ("initial", "trf", "de")
CENTRAL_NAMES = ("median", "mode")
LABEL_NAMES = ("plain", "tex")
YSCALE_NAMES = ("linear", "log")
PLOT_FRAME_NAMES = ("cm", "excitation")


def flat(lo, hi):
    """Uniform prior on ``(lo, hi)``."""
    if hi <= lo:
        raise ValueError(f"flat(lo={lo}, hi={hi}): require lo < hi")
    return stats.uniform(lo, hi - lo)


def energy_name(model, level) -> str:
    """Name of ``level``'s resonance-energy parameter."""
    return model.param_names[model.param_index(level, "E")]


def width_name(model, level, pair) -> str:
    """Name of ``level``'s reduced-width parameter in ``pair``'s channel.

    Assumes the level couples to ``pair`` through exactly one ``(pair,
    l[, s])`` width key.
    """
    key = next(k for k in level.widths if k[0] is pair)
    return model.param_names[model.param_index(level, key)]


def _support(p, q=1e-9):
    """Finite support of a prior (quantile-clipped when unbounded); used for
    the optimizer bounds and the walker-ball clipping."""
    a, b = p.support()
    if not np.isfinite(a):
        a = p.ppf(q)
    if not np.isfinite(b):
        b = p.ppf(1.0 - q)
    return float(a), float(b)


class FitSpec:
    """Everything the fit driver needs for one reaction case.

    Parameters
    ----------
    name : str
        Display name, e.g. ``"A(x,y)B"``.
    model : MRMModel
        The forward model, already built in the desired parametrization.
    data : (E, Y, DY)
        Experimental energies, yields and 1-sigma errors entering the chi2.
    priors : dict
        ``{param_name: frozen prior}`` for the free parameters; keys are
        entries of ``model.param_names``.  Any object exposing ``.logpdf(x)``
        and ``.support()`` works (e.g. a ``scipy.stats`` frozen distribution
        or :func:`flat`).  ``FREE`` is the iteration order of this dict.
    e_plot : array
        Energy grid for the posterior cross-section band.
    mask_overrides : dict, optional
        Per-parameter walker-ball 1-sigma scatter, overriding the defaults
        (0.001 for energy ``.E`` parameters, 0.01 otherwise).
    curve : callable, optional
        ``curve(theta_full, e_out) -> y``: the smeared, normalised model
        cross section.  Defaults to ``model(theta, e_out)``.
    config_path : str, optional
        The YAML file this spec was loaded from; lets multiprocessing
        workers rebuild the spec under a spawn start method.
    tag : str, optional
        Short identifier used in output filenames (defaults to the config
        file's basename, else a sanitised ``name``).
    fit_options : dict, optional
        Driver settings from the config's ``fit:`` section (walkers,
        max_steps, ...); :func:`mrmpy.fit.run_fit` uses them as defaults.
    anchor : dict, optional
        The config's ``normalization_anchor:`` section (``ref_levels``,
        ``window``), consumed by :func:`mrmpy.normalize.anchor_normalization`.
    tex_labels : dict, optional
        Publication labels per parameter name, as built by
        :func:`mrmpy.labels.tex_labels` (the config layer passes the
        YAML ``tex:`` overrides through).  ``None`` -> auto-generated
        on demand when ``labels="tex"`` plotting is requested.
    """

    def __init__(self, name, model, data, priors, e_plot,
                 mask_overrides=None, curve=None, config_path=None,
                 tag=None, fit_options=None, anchor=None, tex_labels=None):
        self.name = name
        self.model = model
        self.e_plot = np.asarray(e_plot, dtype=float)
        self.priors = dict(priors)
        self._curve = curve if curve is not None else (
            lambda theta, e: model(theta, e))
        self.config_path = (os.path.abspath(config_path)
                            if config_path is not None else None)
        if tag is None:
            if config_path is not None:
                tag = os.path.splitext(os.path.basename(config_path))[0]
            else:
                tag = "".join(c if c.isalnum() else "_" for c in name)
        self.tag = tag
        self.fit_options = dict(fit_options or {})
        self.anchor = dict(anchor) if anchor else None
        self._tex_overrides = dict(tex_labels or {})

        self.theta_full = model.theta0()
        names = model.param_names
        self.E, self.Y, self.DY = (np.asarray(a, dtype=float) for a in data)

        self.FREE = list(priors)
        self.FREE_IDX = np.array([names.index(n) for n in self.FREE])
        self.LO = np.array([_support(priors[n])[0] for n in self.FREE])
        self.HI = np.array([_support(priors[n])[1] for n in self.FREE])
        # flat priors are fully handled by the LO/HI support check; only the
        # shaped ones contribute a non-constant logpdf
        self._shaped = [(i, priors[n]) for i, n in enumerate(self.FREE)
                        if getattr(priors[n], "dist", None) is None
                        or priors[n].dist.name != "uniform"]

        # walker-ball 1-sigma scatter (p0 = INITIAL + MASK * randn)
        overrides = mask_overrides or {}
        self.MASK = np.array(
            [overrides.get(n, 0.001 if n.endswith(".E") else 0.01)
             for n in self.FREE])
        self.INITIAL = self.theta_full[self.FREE_IDX].copy()

    # ------------------------------------------------------------------
    def tex_label_maps(self):
        """Publication (mathtext) labels per parameter name.

        Returns the ``{"sampled", "width", "anc2"}`` dict of
        :func:`mrmpy.labels.tex_labels`, with the config's ``tex:``
        overrides applied.  Built on demand so the base import stays
        light.
        """
        from .labels import tex_labels
        o = self._tex_overrides
        return tex_labels(self.model, pair_tex=o.get("pair"),
                          level_tex=o.get("level"),
                          reaction_tex=o.get("reaction"))

    def curve(self, theta, e_out):
        """Smeared, normalised model cross section at ``e_out`` (full theta)."""
        return self._curve(theta, e_out)

    def full(self, theta_free):
        """Scatter a free-parameter vector into a full theta vector."""
        theta = self.theta_full.copy()
        theta[self.FREE_IDX] = theta_free
        return theta

    def log_prior(self, theta_free):
        if np.any(theta_free < self.LO) or np.any(theta_free > self.HI):
            return -np.inf
        return sum(p.logpdf(theta_free[i]) for i, p in self._shaped)

    def log_prob(self, theta_free):
        lp = self.log_prior(theta_free)
        if not np.isfinite(lp):
            return -np.inf
        y_model = self.curve(self.full(theta_free), self.E)
        return lp - 0.5 * np.sum(((self.Y - y_model) / self.DY) ** 2)
