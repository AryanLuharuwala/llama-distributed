"""Compat shim — moved to :mod:`gpunet_engine_diffusion.worker`.

This module is an alias: importing ``dpp_runtime.worker`` returns the real
``gpunet_engine_diffusion.worker`` module object, so every name (including private ones such as
``_NoOpModule``) resolves unchanged.  New code should import ``gpunet_engine_diffusion.worker``.
"""

import sys as _sys
import importlib as _importlib

_real = _importlib.import_module("gpunet_engine_diffusion.worker")
_sys.modules[__name__] = _real
