"""Compat shim — moved to :mod:`gpunet_engine_diffusion.backbones`.

This module is an alias: importing ``dpp_runtime.backbones`` returns the real
``gpunet_engine_diffusion.backbones`` module object, so every name (including private ones such as
``_NoOpModule``) resolves unchanged.  New code should import ``gpunet_engine_diffusion.backbones``.
"""

import sys as _sys
import importlib as _importlib

_real = _importlib.import_module("gpunet_engine_diffusion.backbones")
_sys.modules[__name__] = _real
