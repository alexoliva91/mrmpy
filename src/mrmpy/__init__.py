"""mrmpy: modified R-matrix HOES cross sections for THM analyses."""

from .channels import (Channel, ChannelTables, Level, Pair, Reaction,
                       allowed_channels, channel_allowed, parse_jpi)
from .config import load_config
from .model import MRMModel
from .smear import smear_gaussian
from .spec import FitSpec, energy_name, flat, width_name

__all__ = ["Pair", "Channel", "Level", "Reaction", "MRMModel",
           "ChannelTables", "smear_gaussian", "channel_allowed",
           "allowed_channels", "parse_jpi", "FitSpec", "load_config",
           "flat", "energy_name", "width_name", "run_fit",
           "anchor_normalization", "replot", "compute_widths",
           "import_azure2_project", "update_config_from_azure2",
           "update_config_from_mcmc_chain"]
__version__ = "0.5.0"


def run_fit(config, *, outdir=None, procs=None, quick=False,
            plot_only=False, walkers=None, max_steps=None, thin_by=None,
            moves=None, init=None, seed=None, central=None,
            widths=None, labels=None):
    """Run the full fit pipeline on a YAML config path or a FitSpec.

    Thin lazy wrapper around :func:`mrmpy.fit.run_fit` (same signature,
    kept mirrored so ``help()``/autocomplete work) so that importing
    ``mrmpy`` does not require the optional ``[mcmc]`` dependencies.
    """
    from .fit import run_fit as _run_fit
    return _run_fit(config, outdir=outdir, procs=procs, quick=quick,
                    plot_only=plot_only, walkers=walkers,
                    max_steps=max_steps, thin_by=thin_by, moves=moves,
                    init=init, seed=seed, central=central,
                    widths=widths, labels=labels)


def anchor_normalization(config, ref_levels=None, window=None,
                         plot_path=None, verbose=True):
    """Anchor the data normalization to the reference resonance(s).

    Thin lazy wrapper around
    :func:`mrmpy.normalize.anchor_normalization` (same signature);
    accepts a YAML config path or a FitSpec.
    """
    from .normalize import anchor_normalization as _anchor
    return _anchor(config, ref_levels=ref_levels, window=window,
                   plot_path=plot_path, verbose=verbose)


def replot(config, *, outdir, procs=None, central=None, labels=None):
    """Regenerate plots/tables from a saved chain (lazy wrapper around
    :func:`mrmpy.postprocess.replot`, same signature)."""
    from .postprocess import replot as _replot
    return _replot(config, outdir=outdir, procs=procs, central=central,
                   labels=labels)


def compute_widths(config, *, outdir, procs=None, central=None,
                   exact=False, labels=None):
    """Partial-width / ANC^2 posterior PDFs from a saved chain (lazy
    wrapper around :func:`mrmpy.postprocess.compute_widths`, same
    signature)."""
    from .postprocess import compute_widths as _compute_widths
    return _compute_widths(config, outdir=outdir, procs=procs,
                           central=central, exact=exact, labels=labels)


def import_azure2_project(azr, out=None, overwrite=False):
    """Build/refresh a case YAML's pairs, levels and reaction
    entrance/exit from an AZURE2 project file (lazy wrapper around
    :func:`mrmpy.azure2.import_azure2_project`, same signature)."""
    from .azure2 import import_azure2_project as _imp
    return _imp(azr, out=out, overwrite=overwrite)


def update_config_from_azure2(parameters, config, *, out=None, tol=1e-3,
                              prior_frac=None, prior_floor=0.0,
                              energy_prior_sigma=None):
    """Transcribe an AZURE2 ``parameters.out`` into an existing case YAML
    (lazy wrapper around :func:`mrmpy.azure2.update_config_from_azure2`,
    same signature)."""
    from .azure2 import update_config_from_azure2 as _upd
    return _upd(parameters, config, out=out, tol=tol,
                prior_frac=prior_frac, prior_floor=prior_floor,
                energy_prior_sigma=energy_prior_sigma)


def update_config_from_mcmc_chain(chain, config, *, out=None, azr=None,
                                  parameters=None, labels=None,
                                  discard=0, thin=1):
    """Copy an AZURE2+emcee posterior chain's marginal mean/std into a
    case YAML's priors (lazy wrapper around
    :func:`mrmpy.azure2.update_config_from_mcmc_chain`, same
    signature)."""
    from .azure2 import update_config_from_mcmc_chain as _upd
    return _upd(chain, config, out=out, azr=azr, parameters=parameters,
                labels=labels, discard=discard, thin=thin)
