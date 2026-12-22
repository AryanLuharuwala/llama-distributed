"""Compat shim — moved to :mod:`gpunet_runtime.wire`.

This module is an alias: importing ``dpp_runtime.wire`` returns the real
``gpunet_runtime.wire`` module object, so every name (including private ones such as
``_NoOpModule``) resolves unchanged.  New code should import ``gpunet_runtime.wire``.
"""

import sys as _sys
import importlib as _importlib

_real = _importlib.import_module("gpunet_runtime.wire")
_sys.modules[__name__] = _real
