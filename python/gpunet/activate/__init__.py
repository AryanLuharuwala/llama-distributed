"""Importing this module routes HuggingFace generation to a GPUnet pool.

    import gpunet.activate
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
    print(m.generate(**tok("hello", return_tensors="pt")))   # ran on the pool

If no reachable pool is configured (see :func:`gpunet.client.discover_pool`),
this is a complete no-op — ``transformers`` is left untouched and everything
runs locally.  That transparent fallback is what makes the env-gated ``.pth``
auto-activator safe to leave installed.

Re-importing is idempotent; call :func:`deactivate` to restore originals.
"""

from __future__ import annotations

import logging

from gpunet.client import discover_pool
from gpunet.hf_transformers import RemoteCausalLM, RemoteTextGenerationPipeline

log = logging.getLogger("gpunet.activate")

_ORIG = {}        # saved originals, for deactivate()
_ACTIVE = False


def activate(force: bool = False) -> bool:
    """Patch transformers if a pool is reachable.  Returns True if patched."""
    global _ACTIVE
    if _ACTIVE:
        return True

    pool = discover_pool()
    if pool is None and not force:
        log.debug("no reachable GPUnet pool; leaving transformers unpatched")
        return False

    import transformers

    _ORIG["AutoModelForCausalLM.from_pretrained"] = (
        transformers.AutoModelForCausalLM.from_pretrained
    )
    _ORIG["pipeline"] = transformers.pipeline

    def _from_pretrained(model_id, *a, **k):
        p = discover_pool()
        if p is None:                                   # pool vanished → local
            return _ORIG["AutoModelForCausalLM.from_pretrained"](model_id, *a, **k)
        log.info("routing %s to GPUnet pool", model_id)
        return RemoteCausalLM(model_id, p)

    def _pipeline(task=None, *a, model=None, **k):
        p = discover_pool()
        if p is not None and task == "text-generation" and isinstance(model, str):
            log.info("routing text-generation pipeline (%s) to GPUnet pool", model)
            return RemoteTextGenerationPipeline(model, p)
        return _ORIG["pipeline"](task, *a, model=model, **k)

    # AutoModelForCausalLM.from_pretrained is a classmethod; rebind to a plain
    # staticmethod-style callable that ignores the implicit cls.
    transformers.AutoModelForCausalLM.from_pretrained = staticmethod(_from_pretrained)
    transformers.pipeline = _pipeline
    _ACTIVE = True
    log.info("GPUnet activation: transformers patched")
    return True


def deactivate() -> None:
    global _ACTIVE
    if not _ACTIVE:
        return
    import transformers
    transformers.AutoModelForCausalLM.from_pretrained = staticmethod(
        _ORIG["AutoModelForCausalLM.from_pretrained"]
    )
    transformers.pipeline = _ORIG["pipeline"]
    _ACTIVE = False


# Patch on import — the headline one-liner is just ``import gpunet.activate``.
activate()
