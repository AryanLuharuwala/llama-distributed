"""Transformers (HF causal-LM) pipeline-parallel engine.

Exposes the ``ENGINE`` object discovered by :mod:`gpunet_runtime.registry`.
Phase 1 runs the whole model in one stage; the worker partitions by decoder
layer range (block_lo..block_hi) in later phases.
"""

from __future__ import annotations

from typing import Any

from gpunet_engine_transformers.manifest import MANIFEST


class _TransformersEngine:
    manifest = MANIFEST

    def make_worker(
        self,
        role: str,
        model: str,
        *,
        device: str,
        dtype: str,
        cache: str,
        block_lo: int = -1,
        block_hi: int = -1,
        **opts: Any,
    ):
        from gpunet_engine_transformers.worker import TransformersStageWorker

        return TransformersStageWorker(
            role=role,
            model=model,
            block_lo=block_lo,
            block_hi=block_hi,
            device=device,
            dtype=dtype,
            cache=cache,
        )


ENGINE = _TransformersEngine()
