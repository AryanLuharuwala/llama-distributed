"""Transformers (HF causal-LM) pipeline-parallel engine manifest.

Unlike diffusion (which splits a model across *role types* — text_encoder /
unet / vae), this engine uses a single role ("stage") and partitions one
decoder by a contiguous layer range (block_lo..block_hi).  Phase 1 runs the
whole model in one stage; Phases 2-3 add the layer split + resident KV cache.
"""

from __future__ import annotations

from gpunet_runtime.engine import EngineManifest

MANIFEST = EngineManifest(
    name="transformers",
    roles=["stage"],
    handshake_token="GPUNET_LISTEN ",
    probe_import="transformers",
    wire="tcp_length_prefix",
    env_prefix="GPUNET_TF",
    supports_block_split=True,            # split by decoder-layer range
    config_schema={
        "max_tokens":  {"type": "int",   "default": 64},
        "temperature": {"type": "float", "default": 0.0},   # 0 ⇒ greedy
        "top_p":       {"type": "float", "default": 1.0},
        "top_k":       {"type": "int",   "default": 0},
        "seed":        {"type": "int",   "default": 0},
        "stop_eos":    {"type": "bool",  "default": True},
    },
)
