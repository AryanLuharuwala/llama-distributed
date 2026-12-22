"""Engine discovery.

Two discovery paths, tried in order, results merged (entry-points win):

1. **Installed packages** — the ``gpunet.engines`` entry-point group
   (``importlib.metadata``).  This is the production path: ``pip install
   gpunet-engine-transformers`` makes it discoverable everywhere.

2. **PYTHONPATH dev fallback** — any importable top-level package named
   ``gpunet_engine_<name>`` exposing a module-level ``ENGINE``.  This keeps
   the in-repo flow working (the node sets ``PYTHONPATH=../python`` and never
   pip-installs), without which ``--list-engines`` would be empty in dev.

An engine is anything with a ``.manifest`` (an :class:`EngineManifest`) and a
``.make_worker(...)`` — see :mod:`gpunet_runtime.engine`.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from typing import Dict

log = logging.getLogger("gpunet_runtime.registry")

ENTRY_POINT_GROUP = "gpunet.engines"
_DEV_PREFIX = "gpunet_engine_"


def discover() -> Dict[str, object]:
    """Return ``{engine_name: Engine}`` for every discoverable engine."""
    engines: Dict[str, object] = {}

    # 2 first so 1 can override on name collision.
    for name, eng in _discover_dev_packages().items():
        engines[name] = eng
    for name, eng in _discover_entry_points().items():
        engines[name] = eng

    return engines


def load(name: str):
    """Return the :class:`Engine` for ``name`` or raise ``KeyError``."""
    engines = discover()
    if name not in engines:
        raise KeyError(
            f"unknown engine {name!r}; discovered: {sorted(engines)}"
        )
    return engines[name]


def _engine_obj(mod) -> object | None:
    eng = getattr(mod, "ENGINE", None)
    if eng is None:
        return None
    if not hasattr(eng, "manifest") or not hasattr(eng, "make_worker"):
        log.warning("%s.ENGINE is missing manifest/make_worker; skipping", mod.__name__)
        return None
    return eng


def _discover_entry_points() -> Dict[str, object]:
    out: Dict[str, object] = {}
    try:
        from importlib.metadata import entry_points
    except Exception:  # pragma: no cover — very old Python
        return out
    try:
        eps = entry_points()
        # Python 3.10+ select API vs legacy dict API.
        group = (
            eps.select(group=ENTRY_POINT_GROUP)
            if hasattr(eps, "select")
            else eps.get(ENTRY_POINT_GROUP, [])
        )
    except Exception as e:  # pragma: no cover
        log.debug("entry-point discovery failed: %s", e)
        return out
    for ep in group:
        try:
            eng = ep.load()
        except Exception as e:
            log.warning("failed to load engine entry-point %s: %s", ep.name, e)
            continue
        if not hasattr(eng, "manifest"):
            continue
        out[eng.manifest.name] = eng
    return out


def _discover_dev_packages() -> Dict[str, object]:
    out: Dict[str, object] = {}
    for mod_info in pkgutil.iter_modules():
        if not mod_info.name.startswith(_DEV_PREFIX):
            continue
        try:
            mod = importlib.import_module(mod_info.name)
        except Exception as e:
            log.warning("failed to import %s: %s", mod_info.name, e)
            continue
        eng = _engine_obj(mod)
        if eng is not None:
            out[eng.manifest.name] = eng
    return out
