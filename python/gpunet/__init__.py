"""GPUnet client SDK — route HuggingFace inference to a distributed pool.

Two activation styles (both ship; see [[plugin_engine_split]] plan):

  explicit  ``import gpunet.activate``  — opt this script in.
  zero-edit ``GPUNET_AUTO=1 python any.py`` — the installed ``gpunet.pth``
            auto-activates for every process, no code change.

The public surface:

  >>> from gpunet import PoolClient
  >>> PoolClient().generate("hello", model="Qwen/Qwen2.5-0.5B", max_tokens=32)
"""

from gpunet.client import PoolClient, discover_pool        # noqa: F401
from gpunet.hf_transformers import (                        # noqa: F401
    RemoteCausalLM,
    RemoteTextGenerationPipeline,
)

__all__ = ["PoolClient", "discover_pool", "RemoteCausalLM",
           "RemoteTextGenerationPipeline"]
