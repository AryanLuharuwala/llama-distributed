"""Transformers stage worker.

Phase 1: a single stage that owns the whole model and runs the full
autoregressive loop, emitting one ``TYPE_TOKEN`` frame per generated token.

Wire contract (single stage)::

  IN  config  : ActvFrame{flags=FLAG_DPP_CONFIG, payload=utf8 JSON}   (optional)
                {"max_tokens":64,"temperature":0.0,"top_p":1.0,"top_k":0,
                 "seed":0,"stop_eos":true}
  IN  prompt  : ActvFrame{flags=FLAG_IS_PROMPT, dtype=BYTES, dims=[T],
                          payload = T × int32-BE token ids}
  OUT token   : ActvFrame{type=TYPE_TOKEN, dims=[1], payload = int32-BE id,
                          tok_seq = generation index}     × N
  OUT done    : ActvFrame{type=TYPE_DONE}

The worker emits *token ids*, not text — the client holds the tokenizer and
detokenises.  This keeps the engine a pure token/tensor stage (tokenizer
optional) and preserves HF's ``generate(input_ids)`` contract end to end.
"""

from __future__ import annotations

import json
import logging
import struct
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional

from gpunet_runtime.wire import (
    ActvFrame,
    DTYPE_BYTES,
    DTYPE_F16,
    FLAG_DPP_CONFIG,
    FLAG_IS_PROMPT,
    FLAG_KV_APPEND,
    TYPE_ACT,
    TYPE_DONE,
    TYPE_ERROR,
    TYPE_TOKEN,
)
from gpunet_engine_transformers.adapter import TransformersAdapter

log = logging.getLogger("gpunet_engine_transformers.worker")

_DEFAULT_CFG = {
    "max_tokens": 64,
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 0,
    "seed": 0,
    "stop_eos": True,
    # Wire encoding of prompt / tokens.  "text" (default) tokenises in-worker
    # and emits incremental UTF-8 text — the contract the existing /api/infer_pp
    # Go path and OpenAI gateway speak.  "ids" carries raw int32-BE token ids
    # (client-side tokeniser, or the pure-engine path the unit tests drive).
    "input": "text",
    "output": "text",
}


def pack_ids(ids: List[int]) -> bytes:
    """int list → big-endian int32 array (matches dtype=BYTES, dims=[len])."""
    return struct.pack(">" + "i" * len(ids), *ids)


def unpack_ids(buf: bytes) -> List[int]:
    n = len(buf) // 4
    return list(struct.unpack(">" + "i" * n, buf[: n * 4]))


def pack_hidden(t):
    """hidden states tensor → (dims, fp16 little-endian bytes) for the wire."""
    import torch
    h = t.detach().to("cpu", torch.float16).contiguous()
    return list(h.shape), h.numpy().tobytes()


def unpack_hidden(buf: bytes, dims: List[int], device: str, dtype: str):
    import numpy as np
    import torch
    arr = np.frombuffer(buf, dtype=np.float16).reshape(dims)
    td = {"fp16": torch.float16, "f16": torch.float16, "bf16": torch.bfloat16,
          "fp32": torch.float32, "f32": torch.float32}[dtype]
    return torch.from_numpy(arr.copy()).to(device=device, dtype=td)


@dataclass
class TransformersStageWorker:
    role: str
    model: str
    block_lo: int = -1
    block_hi: int = -1
    device: str = "cuda"
    dtype: str = "fp16"
    cache: str = ""
    adapter: Optional[TransformersAdapter] = None
    progress: Optional[Callable[[dict], None]] = None
    _cfg: Dict[int, dict] = field(default_factory=dict)   # per-req config cache
    # Stage role, derived from the block range vs layer count in preload().
    is_first: bool = True
    is_last: bool = True
    multi: bool = False                                    # part of a >1-stage split
    _mstate: Dict[int, dict] = field(default_factory=dict)  # per-req: {past, pos, out_ids, decoder}

    # ── lifecycle ─────────────────────────────────────────────────────────────
    def preload(self) -> None:
        self.adapter = TransformersAdapter(
            self.model, device=self.device, dtype=self.dtype, cache=self.cache,
            block_lo=self.block_lo, block_hi=self.block_hi,
        )
        self.adapter.load()
        lo, hi = self.adapter._range()
        self.is_first = lo <= 0
        self.is_last = hi >= self.adapter.num_layers
        self.multi = not (self.is_first and self.is_last)
        log.info("transformers stage ready: %s layers[%d,%d) of %d  first=%s last=%s multi=%s",
                 self.model, lo, hi, self.adapter.num_layers,
                 self.is_first, self.is_last, self.multi)

    def _emit(self, ev: dict) -> None:
        if self.progress is not None:
            try:
                self.progress(ev)
            except Exception:  # noqa: BLE001 — progress must never break serving
                pass

    # ── frame dispatch ────────────────────────────────────────────────────────
    def handle(self, frame: ActvFrame) -> Iterable[ActvFrame]:
        if frame.flags & FLAG_DPP_CONFIG:
            try:
                cfg = dict(_DEFAULT_CFG)
                cfg.update(json.loads(bytes(frame.payload).decode("utf-8")))
                self._cfg[frame.req_id] = cfg
            except Exception as e:  # noqa: BLE001
                yield self._err(frame.req_id, f"bad config: {e}")
            return

        # Multi-stage (layer-range split): route to the pipeline handlers.
        if self.multi:
            try:
                yield from self._handle_multi(frame)
            except Exception as e:  # noqa: BLE001
                log.exception("multi-stage handling failed")
                yield self._err(frame.req_id, f"stage failed: {e}")
            return

        if frame.flags & FLAG_IS_PROMPT:
            cfg = self._cfg.pop(frame.req_id, dict(_DEFAULT_CFG))
            try:
                prompt_ids = self._decode_prompt(bytes(frame.payload), cfg)
                yield from self._generate(frame.req_id, prompt_ids, cfg)
            except Exception as e:  # noqa: BLE001
                log.exception("generation failed")
                yield self._err(frame.req_id, f"generation failed: {e}")
            return

        # Unknown frame for a single stage — ignore quietly.
        return

    # ── multi-stage pipeline (layer-range split) ───────────────────────────────
    #
    # Each stage owns layers [lo,hi) and its own KV cache.  Positions advance
    # identically across stages (all start at 0, advance by the frame's token
    # count), so position_ids stay consistent without extra coordination.
    # Prefill carries T prompt tokens; decode carries 1 token and the
    # FLAG_KV_APPEND bit, which is propagated downstream so every stage knows
    # the phase.  Hidden states ride the wire as fp16 [B,T,H] ACT frames; the
    # last stage applies norm+lm_head, samples, and emits a token frame (the
    # server loops it back to stage 0 to drive the next decode step).
    def _new_state(self, cfg: dict) -> dict:
        import torch
        gen = None
        if cfg.get("temperature") and cfg["temperature"] > 0:
            gen = torch.Generator(device=self.adapter.device).manual_seed(int(cfg["seed"]))
        return {
            "past": None, "pos": 0, "out_ids": [], "cfg": cfg, "gen": gen,
            "decoder": (self.adapter.new_decoder()
                        if self.is_last and cfg.get("output", "text") == "text" else None),
        }

    def _handle_multi(self, frame: ActvFrame) -> Iterable[ActvFrame]:
        import torch
        rid = frame.req_id
        is_decode = bool(frame.flags & FLAG_IS_PROMPT) is False and bool(frame.flags & FLAG_KV_APPEND)
        a = self.adapter

        if frame.flags & FLAG_IS_PROMPT:                       # first stage, prompt prefill
            cfg = self._cfg.pop(rid, dict(_DEFAULT_CFG))
            st = self._mstate.setdefault(rid, self._new_state(cfg))
            ids = self._decode_prompt(bytes(frame.payload), st["cfg"])
            hidden = a.embed(torch.tensor([ids], dtype=torch.long, device=a.device))
        elif self.is_first and (frame.flags & FLAG_KV_APPEND):  # first stage, decode step
            st = self._mstate.get(rid)
            if st is None:
                return
            ids = self._decode_prompt(bytes(frame.payload), st["cfg"])
            hidden = a.embed(torch.tensor([ids], dtype=torch.long, device=a.device))
        else:                                                   # hidden states from prev stage
            st = self._mstate.get(rid) or self._mstate.setdefault(
                rid, self._new_state(self._cfg.pop(rid, dict(_DEFAULT_CFG))))
            hidden = unpack_hidden(bytes(frame.payload), frame.dims, a.device, self.dtype)

        t = hidden.shape[1]
        pos = st["pos"]
        position_ids = torch.arange(pos, pos + t, device=a.device).unsqueeze(0)
        hidden, st["past"] = a.run_range(hidden, position_ids, st["past"])
        st["pos"] = pos + t
        log.debug("ms rid=%d in_stage=%d decode=%s t=%d pos->%d -> %s",
                  rid, frame.stage, is_decode, t, st["pos"],
                  "token" if self.is_last else "hidden")

        if self.is_last:
            yield from self._emit_token(rid, hidden, st)
        else:
            # Emit at our OWN stage; the server's ppPeer increments Stage by 1
            # when forwarding an activation to the next stage (pp_route.go).
            dims, payload = pack_hidden(hidden)
            flags = FLAG_KV_APPEND if is_decode else 0
            yield ActvFrame(type=TYPE_ACT, req_id=rid, stage=frame.stage,
                            dtype=DTYPE_F16, flags=flags, dims=dims, payload=payload)

    def _emit_token(self, rid: int, hidden, st: dict) -> Iterable[ActvFrame]:
        next_id = _sample(self.adapter.norm_head(hidden), st["cfg"], st["gen"])
        st["out_ids"].append(next_id)
        cfg = st["cfg"]
        if cfg.get("output", "text") == "text":
            payload = st["decoder"](st["out_ids"]).encode("utf-8")
        else:
            payload = pack_ids([next_id])
        yield ActvFrame(type=TYPE_TOKEN, req_id=rid, tok_seq=len(st["out_ids"]) - 1,
                        dtype=DTYPE_BYTES, dims=[1], payload=payload)
        eos = _eos_set(self.adapter.eos_token_id)
        if (cfg["stop_eos"] and next_id in eos) or len(st["out_ids"]) >= int(cfg["max_tokens"]):
            yield ActvFrame(type=TYPE_DONE, req_id=rid)
            self._mstate.pop(rid, None)

    # ── prompt decode ──────────────────────────────────────────────────────────
    def _decode_prompt(self, payload: bytes, cfg: dict) -> List[int]:
        if cfg.get("input", "text") == "ids":
            return unpack_ids(payload)
        if self.adapter.tokenizer is None:
            raise RuntimeError("text prompt requires a tokenizer (none loaded for this model)")
        text = payload.decode("utf-8")
        return list(self.adapter.tokenizer.encode(text))

    # ── generation loop ─────────────────────────────────────────────────────────
    def _generate(self, req_id: int, prompt_ids: List[int], cfg: dict) -> Iterable[ActvFrame]:
        import torch

        a = self.adapter
        if not prompt_ids:
            yield self._err(req_id, "empty prompt")
            return

        out_text = cfg.get("output", "text") == "text"
        decoder = a.new_decoder() if out_text else None
        all_ids: List[int] = []

        cur = torch.tensor([prompt_ids], dtype=torch.long, device=a.device)
        past = None
        eos = _eos_set(a.eos_token_id)
        gen = None
        if cfg["temperature"] and cfg["temperature"] > 0:
            gen = torch.Generator(device=a.device).manual_seed(int(cfg["seed"]))

        self._emit({"kind": "tf_progress", "req_id": req_id, "event": "enter",
                    "prompt_len": len(prompt_ids), "max_tokens": cfg["max_tokens"]})

        for step in range(int(cfg["max_tokens"])):
            logits, past = a.step(cur, past)
            next_id = _sample(logits, cfg, gen)
            if out_text:
                all_ids.append(next_id)
                payload = decoder(all_ids).encode("utf-8")
            else:
                payload = pack_ids([next_id])
            yield ActvFrame(type=TYPE_TOKEN, req_id=req_id, tok_seq=step,
                            dtype=DTYPE_BYTES, dims=[1], payload=payload)
            if step % 16 == 0:
                self._emit({"kind": "tf_progress", "req_id": req_id,
                            "event": "step", "step_idx": step})
            if cfg["stop_eos"] and next_id in eos:
                break
            cur = torch.tensor([[next_id]], dtype=torch.long, device=a.device)

        self._emit({"kind": "tf_progress", "req_id": req_id, "event": "exit"})
        yield ActvFrame(type=TYPE_DONE, req_id=req_id)

    def _err(self, req_id: int, msg: str) -> ActvFrame:
        return ActvFrame(type=TYPE_ERROR, req_id=req_id, dtype=DTYPE_BYTES,
                         payload=msg.encode("utf-8"))


def _eos_set(eos) -> set:
    if eos is None:
        return set()
    if isinstance(eos, (list, tuple, set)):
        return set(int(x) for x in eos)
    return {int(eos)}


def _sample(logits, cfg: dict, gen) -> int:
    """logits [B,V] → next token id (greedy when temperature<=0)."""
    import torch

    temp = float(cfg.get("temperature", 0.0) or 0.0)
    if temp <= 0.0:
        return int(torch.argmax(logits[0]).item())

    z = logits[0].float() / temp
    top_k = int(cfg.get("top_k", 0) or 0)
    if top_k > 0:
        kth = torch.topk(z, min(top_k, z.numel())).values[-1]
        z = torch.where(z < kth, torch.full_like(z, float("-inf")), z)
    probs = torch.softmax(z, dim=-1)
    top_p = float(cfg.get("top_p", 1.0) or 1.0)
    if 0.0 < top_p < 1.0:
        sp, idx = torch.sort(probs, descending=True)
        csum = torch.cumsum(sp, dim=-1)
        mask = csum - sp > top_p
        sp = torch.where(mask, torch.zeros_like(sp), sp)
        sp = sp / sp.sum()
        choice = torch.multinomial(sp, 1, generator=gen)
        return int(idx[choice].item())
    return int(torch.multinomial(probs, 1, generator=gen).item())
