"""Client SDK tests — discovery/fallback + RemoteCausalLM round-trip.

No network or pool needed: the pool is faked, and the transparent-fallback
path is asserted to leave transformers untouched when no endpoint is set.
"""

import os

import pytest

from gpunet.client import PoolClient, discover_pool
from gpunet.hf_transformers import RemoteCausalLM


def test_no_endpoint_means_no_pool(monkeypatch):
    monkeypatch.delenv("GPUNET_ENDPOINT", raising=False)
    assert PoolClient().configured() is False
    assert discover_pool() is None


def test_activate_is_noop_without_pool(monkeypatch):
    monkeypatch.delenv("GPUNET_ENDPOINT", raising=False)
    transformers = pytest.importorskip("transformers")
    import gpunet.activate as act

    act.deactivate()                     # ensure clean state
    # Compare the underlying function: accessing a classmethod yields a fresh
    # bound-method wrapper each time, so `is` on the attribute itself is unreliable.
    before = transformers.AutoModelForCausalLM.from_pretrained.__func__
    assert act.activate() is False       # no pool → no patch
    assert transformers.AutoModelForCausalLM.from_pretrained.__func__ is before


def test_endpoint_v1_suffix_normalised(monkeypatch):
    monkeypatch.setenv("GPUNET_ENDPOINT", "https://p.example.com/v1")
    c = PoolClient()
    assert c.base == "https://p.example.com"


class _FakeTokenizer:
    """Reversible byte-level toy tokenizer: id == ord(char)."""
    def encode(self, text, add_special_tokens=True):
        return [ord(ch) for ch in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(int(i)) for i in ids)


class _FakeClient:
    def __init__(self):
        self.calls = []

    def generate(self, prompt, *, model="", max_tokens=128, temperature=0.0):
        self.calls.append((prompt, model, max_tokens, temperature))
        return "XYZ"                      # deterministic fake completion


def test_remote_generate_round_trip():
    torch = pytest.importorskip("torch")
    m = RemoteCausalLM("fake/model", _FakeClient())
    m._tokenizer = _FakeTokenizer()

    out = m.generate(inputs="AB", max_new_tokens=3)
    # prompt "AB" → [65,66]; completion "XYZ" → [88,89,90]
    assert out.tolist() == [[65, 66, 88, 89, 90]]
    assert m._client.calls == [("AB", "fake/model", 3, 0.0)]
    assert isinstance(out, torch.Tensor)


def test_remote_generate_from_input_ids():
    pytest.importorskip("torch")
    import torch
    m = RemoteCausalLM("fake/model", _FakeClient())
    m._tokenizer = _FakeTokenizer()
    out = m.generate(input_ids=torch.tensor([[72, 73]]), max_new_tokens=3)
    # detokenises [72,73]→"HI", sends "HI", completion "XYZ"→[88,89,90]
    assert out.tolist() == [[72, 73, 88, 89, 90]]
    assert m._client.calls[0][0] == "HI"
