"""Phase 2 — layer-range split correctness.

Splitting a model's decoder layers across stages must reproduce the monolithic
prefill logits (the math is the same loop, just partitioned).  Validates the
adapter's embed → prefill_range(lo,hi) → norm_head plumbing against a full
HF forward, mirroring the CF12-W7 diffusion split-validation approach.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from gpunet_engine_transformers.adapter import TransformersAdapter

PROMPT = [1, 5, 9, 13, 17, 21]


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=6, num_attention_heads=4,
                      num_key_value_heads=4, max_position_embeddings=128)
    d = tmp_path_factory.mktemp("split6")
    LlamaForCausalLM(cfg).save_pretrained(d)
    return str(d)


def _monolithic_logits(model_dir):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32).eval()
    with torch.no_grad():
        out = m(torch.tensor([PROMPT]))
    return out.logits[:, -1, :]


@pytest.mark.parametrize("split", [3, 2, 4])
def test_two_stage_prefill_matches_monolithic(model_dir, split):
    ref = _monolithic_logits(model_dir)

    # Stage A owns layers [0, split); stage B owns [split, L) + norm + head.
    a = TransformersAdapter(model_dir, device="cpu", dtype="fp32", cache="", block_lo=0, block_hi=split)
    a.load()
    b = TransformersAdapter(model_dir, device="cpu", dtype="fp32", cache="", block_lo=split, block_hi=a.num_layers)
    b.load()

    ids = torch.tensor([PROMPT], dtype=torch.long)
    pos = torch.arange(len(PROMPT)).unsqueeze(0)

    hidden = a.embed(ids)
    hidden, _ = a.prefill_range(hidden, pos)      # stage A
    hidden, _ = b.prefill_range(hidden, pos)      # stage B (hidden shipped over wire in prod)
    logits = b.norm_head(hidden)

    rel = (logits - ref).abs().max() / ref.abs().max()
    assert rel < 1e-4, f"split@{split}: rel-error {rel:.2e} too high"
