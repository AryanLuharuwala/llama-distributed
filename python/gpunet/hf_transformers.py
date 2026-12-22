"""Drop-in HuggingFace shims that route generation to a GPUnet pool.

``RemoteCausalLM`` mimics enough of ``PreTrainedModel`` for the common
inference path: ``.generate(...)`` returns a token-id tensor shaped like HF's
(prompt ids followed by generated ids).  The model weights never load locally —
only the tokenizer (for the ids⇄text round-trip the pool's text contract
needs) and the config.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional

from gpunet.client import PoolClient

log = logging.getLogger("gpunet.hf")


class RemoteCausalLM:
    """Proxy that runs ``.generate`` on the pool instead of locally."""

    def __init__(self, model_id: str, client: PoolClient):
        self.model_id = model_id
        self._client = client
        self._tokenizer = None
        self._config = None
        # Surface a plausible device so user code doing ``.to("cuda")`` etc.
        # doesn't blow up; it's a no-op for a remote model.
        self.device = "gpunet"

    # ── construction ────────────────────────────────────────────────────────
    @classmethod
    def from_pretrained(cls, model_id: str, *args: Any, **kwargs: Any) -> "RemoteCausalLM":
        return cls(model_id, PoolClient())

    # ── lazy locals ────────────────────────────────────────────────────────────
    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        return self._tokenizer

    @property
    def config(self):
        if self._config is None:
            from transformers import AutoConfig
            self._config = AutoConfig.from_pretrained(self.model_id)
        return self._config

    # ── HF-surface no-ops ──────────────────────────────────────────────────────
    def to(self, *a, **k):       # noqa: D401 — remote model: device is irrelevant
        return self

    def eval(self):
        return self

    def half(self):
        return self

    # ── generate ────────────────────────────────────────────────────────────────
    def generate(self, inputs=None, *, input_ids=None, attention_mask=None,
                 max_new_tokens=None, max_length=None, temperature=0.0,
                 do_sample=False, **kwargs):
        import torch

        prompt_ids = self._prompt_ids(inputs, input_ids)
        prompt_text = self.tokenizer.decode(prompt_ids, skip_special_tokens=False)

        if max_new_tokens is None:
            max_new_tokens = (max_length - len(prompt_ids)) if max_length else 128
        temp = float(temperature) if do_sample else 0.0

        text_out = self._client.generate(
            prompt_text, model=self.model_id,
            max_tokens=int(max_new_tokens), temperature=temp,
        )
        new_ids = self.tokenizer.encode(text_out, add_special_tokens=False)
        return torch.tensor([list(prompt_ids) + list(new_ids)], dtype=torch.long)

    def _prompt_ids(self, inputs, input_ids) -> List[int]:
        src = input_ids if input_ids is not None else inputs
        if src is None:
            raise ValueError("generate() needs `inputs` or `input_ids`")
        if isinstance(src, str):
            return list(self.tokenizer.encode(src))
        # tensor / list-of-lists / list-of-ids
        try:
            import torch
            if isinstance(src, torch.Tensor):
                return src[0].tolist() if src.dim() == 2 else src.tolist()
        except Exception:
            pass
        if src and isinstance(src[0], (list, tuple)):
            return list(src[0])
        return list(src)


class RemoteTextGenerationPipeline:
    """Minimal ``pipeline('text-generation')`` replacement backed by the pool."""

    def __init__(self, model_id: str, client: PoolClient):
        self.model = RemoteCausalLM(model_id, client)

    def __call__(self, prompt, *, max_new_tokens=128, temperature=0.0,
                 do_sample=False, return_full_text=True, **kwargs):
        single = isinstance(prompt, str)
        prompts = [prompt] if single else list(prompt)
        out = []
        for p in prompts:
            text = self.model._client.generate(
                p, model=self.model.model_id,
                max_tokens=int(max_new_tokens),
                temperature=float(temperature) if do_sample else 0.0,
            )
            gen = (p + text) if return_full_text else text
            out.append([{"generated_text": gen}])
        return out[0] if single else out
