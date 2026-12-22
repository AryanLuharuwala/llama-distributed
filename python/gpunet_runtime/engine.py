"""The plugin contract — authored once, consumed by Python, Go, and C++.

An engine package exposes a module-level ``ENGINE`` object satisfying the
:class:`Engine` protocol.  Its :attr:`Engine.manifest` is a plain dataclass
that serialises to JSON (``python -m gpunet_runtime --list-engines``) so the
C++ node can launch workers and the Go control-plane can advertise
capabilities without importing any Python engine code.

The :class:`Worker` protocol is the existing ``handle(frame) -> frames``
contract that the diffusion runtime already implements; we just formalise it
here so a new engine has a typed target to hit.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, runtime_checkable

from gpunet_runtime.wire import ActvFrame


@dataclass
class EngineManifest:
    """Static, JSON-serialisable description of an engine.

    This is the contract surface the non-Python sides read.  Keep every field
    a plain JSON type (str / int / bool / list / dict) so :func:`to_dict`
    round-trips through ``json``.
    """

    # Stable identifier used on the wire (``--engine <name>``) and in the Go
    # control frame's ``"engine"`` field.
    name: str

    # Roles this engine's worker accepts via ``--role``.  Diffusion splits a
    # model across role types ("text_encoder","unet","vae"); the transformers
    # engine uses a single role ("stage") and partitions by layer range.
    roles: List[str]

    # Token the worker prints on stdout once its loopback socket is listening,
    # immediately followed by the port number, e.g. ``"GPUNET_LISTEN 47781"``.
    # Diffusion keeps the legacy ``"DPP_LISTEN "`` token for C++ compat.
    handshake_token: str = "GPUNET_LISTEN "

    # Dotted module path the node can ``python -c "import <probe_import>"`` to
    # cheaply verify the engine's heavy deps are importable, without loading a
    # model.
    probe_import: str = ""

    # Loopback framing.  Only "tcp_length_prefix" exists today (u32_be len ||
    # ACTV bytes); declared so a future engine can announce a different one.
    wire: str = "tcp_length_prefix"

    # Per-request generation knobs the engine understands, as a JSON-schema-ish
    # ``{name: {"type": ..., "default": ...}}`` map.  Informational: lets the
    # control-plane validate/forward request config without engine code.
    config_schema: Dict[str, Any] = field(default_factory=dict)

    # Environment-variable prefix the worker reads for defaults (e.g. "DPP" →
    # DPP_DEVICE/DPP_DTYPE/DPP_CACHE; "GPUNET_TF" for the transformers engine).
    env_prefix: str = "GPUNET"

    # True if the engine partitions one model across stages by a contiguous
    # block range (block_lo..block_hi). False for role-typed splits only.
    supports_block_split: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@runtime_checkable
class Worker(Protocol):
    """One worker process owns one (engine, role, model-slice) and serves
    frames over the loopback socket.

    ``handle`` is a synchronous generator: one inbound frame in, zero or more
    outbound frames out.  The serve loop (:mod:`gpunet_runtime.serve`) installs
    a ``progress`` callback before the first frame so the worker can emit
    sideband progress events; it may be ``None`` outside a connection.
    """

    progress: Optional[Callable[[dict], None]]

    def preload(self) -> None:
        """Load weights / build state once, before serving any frame."""
        ...

    def handle(self, frame: ActvFrame) -> Iterable[ActvFrame]:
        """Process one frame, yield response frames."""
        ...


@runtime_checkable
class Engine(Protocol):
    """The object an entry-point (or ``gpunet_engine_<name>.ENGINE``) resolves
    to.  Stateless: a factory for workers plus its static manifest."""

    manifest: EngineManifest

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
    ) -> Worker:
        """Construct (do not preload) a worker for the given role/model."""
        ...
