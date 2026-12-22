"""``gpunet`` command-line entry point.

  gpunet doctor        — show the discovered pool + reachable engines
  gpunet enable-auto   — install the env-gated .pth so GPUNET_AUTO=1 routes any
                         python process to the pool with no code change
  gpunet disable-auto  — remove it

``enable-auto`` copies the shipped ``gpunet.pth`` into the active environment's
site-packages (where .pth files are honoured at interpreter start).  We do this
via a console script rather than wheel ``data_files`` because the latter does
not reliably land in purelib across pip versions.
"""

from __future__ import annotations

import argparse
import os
import sysconfig


def _pth_src() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpunet.pth")


def _pth_dst() -> str:
    return os.path.join(sysconfig.get_paths()["purelib"], "gpunet-auto.pth")


def _doctor() -> int:
    from gpunet.client import PoolClient
    from gpunet.activate import _ACTIVE  # noqa: F401

    c = PoolClient()
    print(f"endpoint : {c.base or '(unset GPUNET_ENDPOINT)'}")
    print(f"pool_id  : {c.pool_id or '(unset GPUNET_POOL_ID)'}")
    print(f"api_key  : {'set' if c.api_key else '(unset)'}")
    print(f"reachable: {c.available()}")
    try:
        from gpunet_runtime import registry
        print(f"engines  : {sorted(registry.discover())}")
    except Exception as e:  # noqa: BLE001
        print(f"engines  : <gpunet_runtime not importable: {e}>")
    print(f"auto .pth: {'installed' if os.path.exists(_pth_dst()) else 'not installed'}")
    return 0


def _enable() -> int:
    with open(_pth_src(), "r") as f:
        content = f.read()
    with open(_pth_dst(), "w") as f:
        f.write(content)
    print(f"installed {_pth_dst()}\nset GPUNET_AUTO=1 to route any python process to the pool")
    return 0


def _disable() -> int:
    dst = _pth_dst()
    if os.path.exists(dst):
        os.remove(dst)
        print(f"removed {dst}")
    else:
        print("auto .pth not installed")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="gpunet")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("doctor", help="show pool + engine discovery status")
    sub.add_parser("enable-auto", help="install the env-gated auto-activation .pth")
    sub.add_parser("disable-auto", help="remove the auto-activation .pth")
    args = p.parse_args(argv)

    if args.cmd == "enable-auto":
        return _enable()
    if args.cmd == "disable-auto":
        return _disable()
    return _doctor()      # default


if __name__ == "__main__":
    raise SystemExit(main())
