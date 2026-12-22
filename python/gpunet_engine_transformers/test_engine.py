"""Transformers engine validation.

Builds a tiny deterministic Llama (no download), then checks the worker's
generated token ids are *exactly* a reference greedy decode — both driven
in-process through ``handle()`` and over a real loopback socket via
``python -m gpunet_runtime --engine transformers`` (the launch path the node
uses).
"""

import json
import os
import socket
import struct
import subprocess
import sys
import time

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from gpunet_runtime.wire import (  # noqa: E402
    ActvFrame, DTYPE_BYTES, FLAG_DPP_CONFIG, FLAG_IS_PROMPT, PROGRESS_MAGIC,
    TYPE_DONE, TYPE_TOKEN, send_frame,
)


def _recv_actv(sock):
    """Read one frame, skipping PROG sideband frames (as the node's reader does)."""
    while True:
        hdr = _readn(sock, 4)
        (n,) = struct.unpack(">I", hdr)
        body = _readn(sock, n)
        if struct.unpack(">I", body[:4])[0] == PROGRESS_MAGIC:
            continue                      # progress sideband — node diverts these
        return ActvFrame.decode(body)


def _readn(sock, n):
    out = bytearray()
    while len(out) < n:
        chunk = sock.recv(n - len(out))
        if not chunk:
            raise ConnectionError("closed mid-frame")
        out.extend(chunk)
    return bytes(out)
from gpunet_engine_transformers.worker import (  # noqa: E402
    TransformersStageWorker, pack_ids, unpack_ids,
)

PROMPT = [1, 5, 9, 13, 17]
MAX_NEW = 12


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=128,
    )
    m = LlamaForCausalLM(cfg)
    d = tmp_path_factory.mktemp("tinyllama")
    m.save_pretrained(d)
    return str(d)


@pytest.fixture(scope="module")
def tiny_model_with_tokenizer(tmp_path_factory):
    """Tiny Llama + a reversible WordLevel tokenizer, built fully offline.

    Vocab is {"t0".."t63"} so every model output id decodes back to a word and
    text round-trips exactly — lets us validate the worker's text mode without
    downloading a real tokenizer.
    """
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab_size = 64
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=vocab_size, hidden_size=32, intermediate_size=64,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=128,
    )
    m = LlamaForCausalLM(cfg)
    d = tmp_path_factory.mktemp("tinyllama_tok")
    m.save_pretrained(d)

    vocab = {f"t{i}": i for i in range(vocab_size)}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="t0"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="t0")
    fast.save_pretrained(d)
    return str(d)


def test_text_mode_round_trip(tiny_model_with_tokenizer):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    d = tiny_model_with_tokenizer
    tok = AutoTokenizer.from_pretrained(d)
    m = AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.float32).eval()

    prompt = "t1 t5 t9"
    pids = tok.encode(prompt)
    ref_out = m.generate(torch.tensor([pids]), max_new_tokens=MAX_NEW, do_sample=False,
                         use_cache=True, eos_token_id=None, pad_token_id=0)
    ref_text = tok.decode(ref_out[0, len(pids):].tolist())

    w = TransformersStageWorker(role="stage", model=d, device="cpu", dtype="fp32")
    w.preload()
    list(w.handle(ActvFrame(flags=FLAG_DPP_CONFIG, req_id=3,
                            payload=json.dumps({"max_tokens": MAX_NEW, "stop_eos": False}).encode())))
    out = list(w.handle(ActvFrame(flags=FLAG_IS_PROMPT, req_id=3, dtype=DTYPE_BYTES,
                                  payload=prompt.encode("utf-8"))))
    # text mode streams incremental deltas; concatenate to the full completion
    full = "".join(f.payload.decode("utf-8") for f in out if f.type == TYPE_TOKEN)
    assert out[-1].type == TYPE_DONE
    assert full == ref_text, f"worker {full!r} != reference {ref_text!r}"


def _reference_ids(model_dir):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)
    m.eval()
    ids = torch.tensor([PROMPT], dtype=torch.long)
    # Greedy, EOS disabled so length is deterministic regardless of config eos.
    out = m.generate(ids, max_new_tokens=MAX_NEW, do_sample=False,
                     use_cache=True, eos_token_id=None,
                     pad_token_id=0)
    return out[0, len(PROMPT):].tolist()


def test_inprocess_token_exact(tiny_model):
    ref = _reference_ids(tiny_model)

    w = TransformersStageWorker(role="stage", model=tiny_model,
                                device="cpu", dtype="fp32")
    w.preload()

    cfg = ActvFrame(flags=FLAG_DPP_CONFIG, req_id=1,
                    payload=json.dumps({"max_tokens": MAX_NEW, "stop_eos": False, "input": "ids", "output": "ids"}).encode())
    assert list(w.handle(cfg)) == []          # config frame yields nothing

    prompt = ActvFrame(flags=FLAG_IS_PROMPT, req_id=1, dtype=DTYPE_BYTES,
                       dims=[len(PROMPT)], payload=pack_ids(PROMPT))
    out = list(w.handle(prompt))

    toks = [unpack_ids(f.payload)[0] for f in out if f.type == TYPE_TOKEN]
    assert out[-1].type == TYPE_DONE
    assert toks == ref, f"worker {toks} != reference {ref}"


def test_over_socket_token_exact(tiny_model):
    ref = _reference_ids(tiny_model)

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), env.get("PYTHONPATH", "")]
    )
    proc = subprocess.Popen(
        [sys.executable, "-m", "gpunet_runtime", "--engine", "transformers",
         "--role", "stage", "--model", tiny_model, "--port", "0",
         "--device", "cpu", "--dtype", "fp32"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True,
    )
    try:
        port = _await_listen(proc, "GPUNET_LISTEN ", timeout=120)
        s = socket.create_connection(("127.0.0.1", port), timeout=30)
        send_frame(s, ActvFrame(flags=FLAG_DPP_CONFIG, req_id=2,
                                payload=json.dumps({"max_tokens": MAX_NEW, "stop_eos": False, "input": "ids", "output": "ids"}).encode()))
        send_frame(s, ActvFrame(flags=FLAG_IS_PROMPT, req_id=2, dtype=DTYPE_BYTES,
                                dims=[len(PROMPT)], payload=pack_ids(PROMPT)))
        toks = []
        while True:
            f = _recv_actv(s)
            if f.type == TYPE_TOKEN:
                toks.append(unpack_ids(f.payload)[0])
            elif f.type == TYPE_DONE:
                break
        s.close()
        assert toks == ref, f"socket {toks} != reference {ref}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def _await_listen(proc, token, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                raise RuntimeError(f"worker exited early (code {proc.returncode})")
            continue
        if token in line:
            return int(line.split(token, 1)[1].strip())
    raise TimeoutError("worker never announced listen port")
