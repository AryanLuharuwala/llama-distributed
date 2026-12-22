"""Compat shim — moved to :mod:`gpunet_runtime.step_payload`.

This module is an alias: importing ``dpp_runtime.unet_payload`` returns the real
``gpunet_runtime.step_payload`` module object, so every name (including private ones such as
``_NoOpModule``) resolves unchanged.  New code should import ``gpunet_runtime.step_payload``.
"""

import sys as _sys
import importlib as _importlib

_real = _importlib.import_module("gpunet_runtime.step_payload")
_sys.modules[__name__] = _real
