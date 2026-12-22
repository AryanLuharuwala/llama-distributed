"""Core regression tests — lock the wire format and engine discovery.

The ACTV byte layout is a cross-language contract (mirrored in
``server/activation.go`` and the C++ node).  The golden vector below must not
change without a coordinated wire-version bump.
"""

import binascii

from gpunet_runtime import registry
from gpunet_runtime.wire import (
    ActvFrame,
    DTYPE_F16,
    FLAG_KV_APPEND,
    TYPE_ACT,
)

# Frozen golden encoding of a known frame.  If this changes, the wire format
# changed — update only with a VER bump + Go/C++ counterparts.
_GOLDEN = (
    "4143545601010007000200000009010302"
    "000000000000020000004d000008000000"
    "0003010203"
)


def test_actv_golden_bytes():
    f = ActvFrame(
        type=TYPE_ACT, req_id=7, stage=2, tok_seq=9,
        dtype=DTYPE_F16, flags=FLAG_KV_APPEND,
        dims=[2, 77, 2048], payload=b"\x01\x02\x03",
    )
    assert binascii.hexlify(f.encode()).decode() == _GOLDEN


def test_actv_round_trip():
    f = ActvFrame(
        type=TYPE_ACT, req_id=65535, stage=3, tok_seq=123456,
        dtype=DTYPE_F16, flags=FLAG_KV_APPEND,
        dims=[1, 4, 64, 64], payload=b"hello world",
    )
    g = ActvFrame.decode(f.encode())
    assert (g.type, g.req_id, g.stage, g.tok_seq, g.dtype, g.flags, g.dims, g.payload) == (
        f.type, f.req_id, f.stage, f.tok_seq, f.dtype, f.flags, f.dims, f.payload
    )


def test_diffusion_engine_discovered():
    engines = registry.discover()
    assert "diffusion" in engines
    m = engines["diffusion"].manifest
    assert m.handshake_token == "DPP_LISTEN "      # legacy C++ compat
    assert set(["text_encoder", "unet", "vae"]).issubset(m.roles)
    # manifest must be pure-JSON serialisable
    import json
    json.dumps(m.to_dict())
