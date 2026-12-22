"""Diffusion engine manifest.

Keeps the legacy ``DPP_LISTEN`` handshake token and ``DPP`` env prefix so the
existing C++ launch path and ``dpp_runtime_update`` packaging keep working
byte-for-byte during the migration.
"""

from __future__ import annotations

from gpunet_runtime.engine import EngineManifest

MANIFEST = EngineManifest(
    name="diffusion",
    roles=["text_encoder", "unet", "vae"],
    handshake_token="DPP_LISTEN ",        # legacy token the C++ node parses
    probe_import="gpunet_engine_diffusion.worker",
    wire="tcp_length_prefix",
    env_prefix="DPP",
    supports_block_split=True,            # UNet block-range split (CF12-W7)
    config_schema={
        "steps":      {"type": "int",   "default": 30},
        "cfg_scale":  {"type": "float", "default": 7.5},
        "width":      {"type": "int",   "default": 1024},
        "height":     {"type": "int",   "default": 1024},
        "frames":     {"type": "int",   "default": 0},
        "seed":       {"type": "int",   "default": 0},
        "strength":   {"type": "float", "default": 0.0},
        "init_image_url": {"type": "str", "default": ""},
    },
)
