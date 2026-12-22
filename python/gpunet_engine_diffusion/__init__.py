"""Diffusion pipeline-parallel engine (SD/SDXL/SD3/Flux/PixArt + video DiTs).

The architecture-specific machinery lives in :mod:`gpunet_engine_diffusion.worker`
and :mod:`gpunet_engine_diffusion.backbones` (the ``BackboneAdapter`` registry).
This module exposes the ``ENGINE`` object the runtime discovers — see
:mod:`gpunet_runtime.registry`.
"""

from __future__ import annotations

import os
from typing import Any

from gpunet_engine_diffusion.manifest import MANIFEST


class _DiffusionEngine:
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
        # Imported lazily: constructing the engine (for --list-engines) must
        # not pull in the heavy diffusion Worker module graph.
        from gpunet_engine_diffusion.worker import Worker

        return Worker(
            role=role,
            model=model,
            block_lo=block_lo,
            block_hi=block_hi,
            device=device,
            dtype=dtype,
            cache=cache,
            pipeline_override=opts.get("pipeline_override", os.environ.get("DPP_PIPELINE", "")),
        )


ENGINE = _DiffusionEngine()
