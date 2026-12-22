"""PoolClient — talk to a GPUnet pool over its HTTP gateway.

Discovery is environment-driven so a workstation opts in with config, not code:

    GPUNET_ENDPOINT   base URL, e.g. https://mypool.surds.co.in  (or .../v1)
    GPUNET_API_KEY    bearer token (optional, sent if present)
    GPUNET_POOL_ID    numeric pool id for the pipeline-parallel route

``available()`` pings ``GET /v1/models``; if it fails (or no endpoint is set),
callers fall back to local execution — see :mod:`gpunet.activate`.

Generation streams the existing ``POST /api/infer_pp`` SSE contract
(``data: {"token": "..."}`` … ``data: {"done": true}``); no new server
endpoint is required.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Iterator, Optional

_DEF_TIMEOUT = 300


class PoolClient:
    def __init__(self, endpoint: Optional[str] = None, api_key: Optional[str] = None,
                 pool_id: Optional[int] = None):
        ep = (endpoint or os.environ.get("GPUNET_ENDPOINT", "")).rstrip("/")
        # Accept either the bare host or the .../v1 gateway form.
        if ep.endswith("/v1"):
            ep = ep[: -len("/v1")]
        self.base = ep
        self.api_key = api_key or os.environ.get("GPUNET_API_KEY", "")
        pid = pool_id if pool_id is not None else os.environ.get("GPUNET_POOL_ID", "")
        self.pool_id = int(pid) if str(pid).strip() else 0

    # ── discovery ─────────────────────────────────────────────────────────────
    def configured(self) -> bool:
        return bool(self.base)

    def available(self, timeout: float = 5.0) -> bool:
        if not self.base:
            return False
        try:
            req = urllib.request.Request(self.base + "/v1/models", headers=self._headers())
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return 200 <= r.status < 300
        except Exception:
            return False

    # ── generation ────────────────────────────────────────────────────────────
    def stream(self, prompt: str, *, model: str = "", max_tokens: int = 128,
               temperature: float = 0.0, timeout: float = _DEF_TIMEOUT) -> Iterator[str]:
        """Yield incremental token text from /api/infer_pp until done."""
        body = json.dumps({
            "pool_id": self.pool_id,
            "prompt": prompt,
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }).encode("utf-8")
        req = urllib.request.Request(
            self.base + "/api/infer_pp", data=body, method="POST",
            headers={**self._headers(), "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                payload = line[len("data:"):].strip()
                try:
                    ev = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if ev.get("done"):
                    return
                if "error" in ev:
                    raise RuntimeError(f"pool error: {ev['error']}")
                tok = ev.get("token")
                if tok is not None:
                    yield tok

    def generate(self, prompt: str, **kw) -> str:
        return "".join(self.stream(prompt, **kw))

    # ── internals ─────────────────────────────────────────────────────────────
    def _headers(self) -> dict:
        h = {}
        if self.api_key:
            h["Authorization"] = "Bearer " + self.api_key
        return h


def discover_pool() -> Optional[PoolClient]:
    """Return a live PoolClient, or None if no reachable pool is configured."""
    c = PoolClient()
    if not c.configured():
        return None
    return c if c.available() else None
