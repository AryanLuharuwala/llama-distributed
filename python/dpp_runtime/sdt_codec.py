"""Compat shim — moved to :mod:`gpunet_runtime.codec`.

This module is an alias: importing ``dpp_runtime.sdt_codec`` returns the real
``gpunet_runtime.codec`` module object, so every name (including private ones such as
``_NoOpModule``) resolves unchanged.  New code should import ``gpunet_runtime.codec``.
"""

import sys as _sys
import importlib as _importlib

_real = _importlib.import_module("gpunet_runtime.codec")
_sys.modules[__name__] = _real
