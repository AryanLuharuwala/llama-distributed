"""GPUnet runtime core — engine-agnostic transport for distributed inference.

This package owns everything that does NOT depend on a particular model
family: the ACTV wire codec (:mod:`gpunet_runtime.wire`), the C++-compatible
tensor codec (:mod:`gpunet_runtime.codec`), the partitioned-step payload
(:mod:`gpunet_runtime.step_payload`), the generic serve loop
(:mod:`gpunet_runtime.serve`), and the plugin contract
(:mod:`gpunet_runtime.engine`) + discovery (:mod:`gpunet_runtime.registry`).

An *engine* is a separately-shippable package (e.g. ``gpunet_engine_diffusion``,
``gpunet_engine_transformers``) that exposes an :class:`~gpunet_runtime.engine.Engine`
object via the ``gpunet.engines`` entry-point group (or, in the in-repo dev
flow, as a ``gpunet_engine_<name>`` package importable on ``PYTHONPATH``).

The node launches a worker with::

    python -m gpunet_runtime --engine <name> --role <role> --model <id> --port 0

and waits for the engine's handshake token on stdout.  No engine-specific
code lives here — that's the whole point of the split.
"""

__all__ = ["wire", "codec", "step_payload", "engine", "serve", "registry"]
