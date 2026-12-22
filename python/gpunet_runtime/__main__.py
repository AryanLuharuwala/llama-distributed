"""Generic worker entry point.

    python -m gpunet_runtime --engine <name> --role <role> --model <id> --port 0
    python -m gpunet_runtime --list-engines        # JSON manifests, for the node
    python -m gpunet_runtime --probe <engine>      # import-check heavy deps

The node launches the first form per stage, reads the engine's handshake
token + port from stdout, and connects the loopback socket.  ``--list-engines``
lets the node enumerate installed engines and their manifests at probe time so
the launcher is fully data-driven.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

from gpunet_runtime import registry


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="gpunet_runtime")
    p.add_argument("--engine", default="", help="engine name (see --list-engines)")
    p.add_argument("--role", default="", help="engine-specific role")
    p.add_argument("--model", default="")
    p.add_argument("--port", type=int, default=0,
                   help="loopback port the agent connects to; 0 = auto-pick & print")
    p.add_argument("--block-lo", type=int, default=-1)
    p.add_argument("--block-hi", type=int, default=-1)
    p.add_argument("--device", default=os.environ.get("GPUNET_DEVICE", "cuda"))
    p.add_argument("--dtype", default=os.environ.get("GPUNET_DTYPE", "fp16"))
    p.add_argument("--cache", default=os.environ.get("GPUNET_CACHE", "/var/tmp/gpunet"))
    p.add_argument("--list-engines", action="store_true",
                   help="print discovered engine manifests as JSON and exit")
    p.add_argument("--probe", default="",
                   help="import-check the named engine's deps and exit 0/1")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s [%(levelname)s] %(message)s")

    if args.list_engines:
        return _cmd_list_engines()
    if args.probe:
        return _cmd_probe(args.probe)
    if not args.engine or not args.role:
        p.error("--engine and --role are required to serve")
    return _cmd_serve(args)


def _cmd_list_engines() -> int:
    out = []
    for name, eng in sorted(registry.discover().items()):
        out.append(eng.manifest.to_dict())
    json.dump({"engines": out}, sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")
    sys.stdout.flush()
    return 0


def _cmd_probe(name: str) -> int:
    try:
        eng = registry.load(name)
    except KeyError as e:
        json.dump({"ok": False, "error": str(e)}, sys.stdout)
        sys.stdout.write("\n")
        return 1
    imp = eng.manifest.probe_import
    if imp:
        import importlib
        try:
            importlib.import_module(imp)
        except Exception as e:  # noqa: BLE001
            json.dump({"ok": False, "engine": name, "error": repr(e)}, sys.stdout)
            sys.stdout.write("\n")
            return 1
    json.dump({"ok": True, "engine": name, "roles": eng.manifest.roles}, sys.stdout)
    sys.stdout.write("\n")
    return 0


def _cmd_serve(args) -> int:
    from gpunet_runtime.serve import serve_forever

    eng = registry.load(args.engine)
    if args.role not in eng.manifest.roles:
        raise SystemExit(
            f"engine {args.engine!r} does not support role {args.role!r}; "
            f"roles={eng.manifest.roles}"
        )
    worker = eng.make_worker(
        role=args.role,
        model=args.model,
        device=args.device,
        dtype=args.dtype,
        cache=args.cache,
        block_lo=args.block_lo,
        block_hi=args.block_hi,
    )
    worker.preload()
    serve_forever(worker, args.port, eng.manifest.handshake_token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
