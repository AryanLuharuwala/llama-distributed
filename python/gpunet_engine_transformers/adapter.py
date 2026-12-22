"""Model mechanics for the transformers engine.

Phase 1 loads the *whole* causal-LM on one rig.  The interface is deliberately
shaped so the layer-range split (Phase 2) and resident KV cache (Phase 3) slot
in without reworking the worker:

  - ``load()``                  — whole model (block_lo == -1) for now.
  - ``embed(input_ids)``        — token-ids → hidden states (first stage).
  - ``forward_range(h, past)``  — run this stage's decoder layers.
  - ``norm_head(h)``            — final norm + lm_head → logits (last stage).

In single-stage mode embed→forward_range→norm_head all run in one process, so
the worker just calls ``step()`` which chains them.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Tuple

log = logging.getLogger("gpunet_engine_transformers.adapter")


def _torch_dtype(s: str):
    import torch
    return {
        "fp16": torch.float16, "f16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32, "f32": torch.float32,
    }[s]


class TransformersAdapter:
    """Owns a loaded HF causal-LM (or, in Phase 2, a layer slice of one)."""

    def __init__(self, model_id: str, *, device: str, dtype: str, cache: str,
                 block_lo: int = -1, block_hi: int = -1):
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.cache = cache
        self.block_lo = block_lo
        self.block_hi = block_hi
        self.model = None
        self.tokenizer = None
        self.config = None

    # ── load ────────────────────────────────────────────────────────────────
    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        td = _torch_dtype(self.dtype)
        log.info("loading %s (device=%s dtype=%s)", self.model_id, self.device, self.dtype)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id, torch_dtype=td, cache_dir=self.cache or None,
        )
        self.model.to(self.device)
        self.model.eval()
        self.config = self.model.config
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, cache_dir=self.cache or None,
            )
        except Exception as e:  # noqa: BLE001 — some test models ship no tokenizer
            log.warning("no tokenizer for %s: %s (text decode disabled)", self.model_id, e)
            self.tokenizer = None

    @property
    def num_layers(self) -> int:
        return int(getattr(self.config, "num_hidden_layers", 0))

    @property
    def eos_token_id(self):
        return getattr(self.config, "eos_token_id", None)

    # ── forward (whole-model, single stage) ──────────────────────────────────
    def step(self, input_ids, past: Optional[Any]) -> Tuple[Any, Any]:
        """One forward over the *whole* model.

        ``input_ids`` is the full prompt on the first call (past=None) and a
        single new token thereafter.  Returns (last-token logits [B,V], past).
        """
        import torch
        with torch.no_grad():
            out = self.model(input_ids=input_ids, past_key_values=past, use_cache=True)
        return out.logits[:, -1, :], out.past_key_values

    # ── layer-range execution (pipeline-parallel, Phase 2) ────────────────────
    #
    # The stage that owns layers [block_lo, block_hi) runs only those decoder
    # layers.  The first stage also embeds tokens; the last stage also applies
    # the final norm + lm_head.  Hidden states [B, T, H] are shipped between
    # stages over the ACTV wire.  These methods replicate HF's internal forward
    # plumbing (rotary position embeddings + additive causal mask) for a slice.

    def _range(self):
        lo = 0 if self.block_lo < 0 else self.block_lo
        hi = self.num_layers if self.block_hi <= 0 else self.block_hi
        return lo, hi

    def embed(self, input_ids):
        """token ids [B,T] → hidden states [B,T,H] (first stage only)."""
        return self.model.model.embed_tokens(input_ids)

    def _causal_mask(self, hidden, t_q: int, t_kv: int):
        import torch
        min_val = torch.finfo(hidden.dtype).min
        m = torch.full((t_q, t_kv), min_val, dtype=hidden.dtype, device=hidden.device)
        # token at query i may attend keys ≤ i + (t_kv - t_q)  (offset handles decode)
        m = torch.triu(m, diagonal=1 + (t_kv - t_q))
        return m[None, None, :, :]

    def run_range(self, hidden, position_ids, past=None):
        """Run this stage's decoder layers over `hidden`.

        `past` is this stage's own KV cache (None on the prompt prefill, reused
        per-token on decode).  Returns (hidden_out, past).  The causal mask
        offset accounts for any cached prefix so decode steps attend the whole
        history.
        """
        import torch
        from transformers.cache_utils import DynamicCache

        lo, hi = self._range()
        mdl = self.model.model
        if past is None:
            past = DynamicCache()
        prev = past.get_seq_length()
        t_q = hidden.shape[1]
        pe = mdl.rotary_emb(hidden, position_ids)
        mask = self._causal_mask(hidden, t_q, prev + t_q)
        with torch.no_grad():
            for i in range(lo, hi):
                out = mdl.layers[i](hidden, attention_mask=mask, position_ids=position_ids,
                                    past_key_values=past, use_cache=True, position_embeddings=pe)
                hidden = out[0] if isinstance(out, tuple) else out
        return hidden, past

    # Back-compat alias for the prompt-only prefill (Phase 2 split test).
    def prefill_range(self, hidden, position_ids):
        return self.run_range(hidden, position_ids, None)

    def norm_head(self, hidden):
        """hidden [B,T,H] → logits for the last position [B,V] (last stage)."""
        import torch
        with torch.no_grad():
            h = self.model.model.norm(hidden)
            return self.model.lm_head(h[:, -1, :])

    # ── incremental detokenisation ────────────────────────────────────────────
    def new_decoder(self):
        """Return a stateful fn: ids_so_far(list[int]) -> incremental text.

        Decoding the whole suffix each step and diffing handles BPE merges that
        span token boundaries (decoding tokens individually would mangle them).
        """
        tok = self.tokenizer
        state = {"emitted": ""}

        def delta(all_new_ids) -> str:
            if tok is None:
                return ""
            full = tok.decode(all_new_ids, skip_special_tokens=False)
            d = full[len(state["emitted"]):]
            state["emitted"] = full
            return d

        return delta
