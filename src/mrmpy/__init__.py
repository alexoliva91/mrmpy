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
           "update_config_from_mcmc_chain", "run_calculate"]
__version__ = "0.8.0"

#: Public functions served lazily (name -> implementing submodule), so that
#: ``import mrmpy`` stays fast (emcee, corner and matplotlib load on first
#: use).  ``mrmpy.X`` is the submodule's own function.
_LAZY = {
    "run_fit": "fit",
    "anchor_normalization": "normalize",
    "replot": "postprocess",
    "compute_widths": "postprocess",
    "import_azure2_project": "azure2",
    "update_config_from_azure2": "azure2",
    "update_config_from_mcmc_chain": "azure2",
    "run_calculate": "calculate",
}
try:    # optional config-conversion tool (not in every distribution)
    from importlib.util import find_spec
    if find_spec(f"{__name__}.migrate"):
        _LAZY["migrate_config"] = "migrate"
        __all__.append("migrate_config")
    del find_spec
except ImportError:
    pass


def __getattr__(name):
    if name in _LAZY:
        from importlib import import_module
        return getattr(import_module(f".{_LAZY[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
