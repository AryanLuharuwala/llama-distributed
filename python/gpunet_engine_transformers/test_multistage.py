"""Phases 2+3 — multi-stage pipeline (prefill + KV-cache decode), in-process.

Two stage workers (layers split in half) are wired by hand: stage0's hidden
output feeds stage1, whose token output loops back to stage0 as a decode step
(simulating the server's loopback).  The streamed token ids must exactly match
a single-stage greedy decode of the same model — proving the layer-split +
per-stage KV cache + cross-stage position bookkeeping are correct, with no
node/server/network involved.
"""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from gpunet_runtime.wire import (
    ActvFrame, DTYPE_BYTES, FLAG_DPP_CONFIG, FLAG_IS_PROMPT, FLAG_KV_APPEND,
    TYPE_ACT, TYPE_DONE, TYPE_TOKEN,
)
from gpunet_engine_transformers.worker import TransformersStageWorker, pack_ids, unpack_ids

PROMPT = [1, 5, 9, 13, 17]
MAX_NEW = 10


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=6, num_attention_heads=4,
                      num_key_value_heads=4, max_position_embeddings=128)
    d = tmp_path_factory.mktemp("ms6")
    LlamaForCausalLM(cfg).save_pretrained(d)
    return str(d)


def _single_stage_ids(model_dir):
    w = TransformersStageWorker(role="stage", model=model_dir, device="cpu", dtype="fp32")
    w.preload()
    assert not w.multi
    list(w.handle(ActvFrame(flags=FLAG_DPP_CONFIG, req_id=1,
                            payload=json.dumps({"max_tokens": MAX_NEW, "stop_eos": False,
                                                "input": "ids", "output": "ids"}).encode())))
    out = list(w.handle(ActvFrame(flags=FLAG_IS_PROMPT, req_id=1, dtype=DTYPE_BYTES,
                                  dims=[len(PROMPT)], payload=pack_ids(PROMPT))))
    return [unpack_ids(f.payload)[0] for f in out if f.type == TYPE_TOKEN]


def test_two_stage_pipeline_matches_single(model_dir):
    ref = _single_stage_ids(model_dir)
    assert len(ref) == MAX_NEW

    # Stage 0: layers [0,3); stage 1: layers [3,6) + norm/head.
    s0 = TransformersStageWorker(role="stage", model=model_dir, device="cpu", dtype="fp32",
                                 block_lo=0, block_hi=3)
    s1 = TransformersStageWorker(role="stage", model=model_dir, device="cpu", dtype="fp32",
                                 block_lo=3, block_hi=6)
    s0.preload(); s1.preload()
    assert s0.multi and s0.is_first and not s0.is_last
    assert s1.multi and s1.is_last and not s1.is_first

    cfg = json.dumps({"max_tokens": MAX_NEW, "stop_eos": False,
                      "input": "ids", "output": "ids"}).encode()
    for w in (s0, s1):
        list(w.handle(ActvFrame(flags=FLAG_DPP_CONFIG, req_id=2, payload=cfg)))

    def stage1_consume(hidden_frame):
        """Feed a hidden-state frame to s1, return (token_id or None, done)."""
        tok, done = None, False
        for of in s1.handle(hidden_frame):
            if of.type == TYPE_TOKEN:
                tok = unpack_ids(of.payload)[0]
            elif of.type == TYPE_DONE:
                done = True
        return tok, done

    toks = []
    # Prefill: prompt → s0 → hidden → s1 → first token
    hidden = None
    for of in s0.handle(ActvFrame(flags=FLAG_IS_PROMPT, req_id=2, dtype=DTYPE_BYTES,
                                  dims=[len(PROMPT)], payload=pack_ids(PROMPT))):
        if of.type == TYPE_ACT:
            hidden = of
    assert hidden is not None and hidden.dtype != DTYPE_BYTES
    tok, done = stage1_consume(hidden)
    toks.append(tok)

    # Decode loop: token → s0 (kv_append) → hidden → s1 → next token
    while not done and len(toks) < MAX_NEW:
        loop = ActvFrame(flags=FLAG_KV_APPEND, req_id=2, dtype=DTYPE_BYTES,
                         dims=[1], payload=pack_ids([toks[-1]]))
        h = None
        for of in s0.handle(loop):
            if of.type == TYPE_ACT:
                h = of
        tok, done = stage1_consume(h)
        if tok is not None:
            toks.append(tok)

    assert toks == ref, f"pipeline {toks} != single-stage {ref}"
