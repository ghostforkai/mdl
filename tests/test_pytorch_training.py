"""
The generated PyTorch module must be trainable, not just match HF at inference:
gradients, reduced precision, dropout train/eval behaviour, and attention masking.
"""
import math

import pytest
import torch
import torch.nn.functional as F

from mdl.ir.graph import GraphBuilder
from mdl.models.llama import build_llama_for_causal_lm
from mdl.models.smollm2 import _cfg_from_hf, _weight_mapping
from mdl.runtime import compile as mdl_compile, load_weights
from mdl.backends.pytorch import emit

transformers = pytest.importorskip("transformers")

VOCAB, B, S = 256, 3, 24


def _pair(attention_dropout: float = 0.0, seed: int = 0):
    """A tiny HF Llama and our compiled model holding the same weights."""
    torch.manual_seed(seed)
    hf_cfg = transformers.LlamaConfig(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False,
        attention_dropout=attention_dropout, attn_implementation="eager",
    )
    hf = transformers.LlamaForCausalLM(hf_cfg).float()
    cfg = _cfg_from_hf(hf_cfg)
    cfg.attention_dropout = attention_dropout
    ours = mdl_compile(build_llama_for_causal_lm(cfg), "Model")()
    load_weights(ours, hf.state_dict(), _weight_mapping(cfg), strict=True)
    return hf, ours, cfg


def _batch():
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, VOCAB, (B, S), generator=g)
    pos = torch.arange(S).expand(B, S)
    return ids, pos


def _lm_loss(logits, ids):
    return F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB).float(), ids[:, 1:].reshape(-1))


def test_gradients_match_hf():
    hf, ours, cfg = _pair()
    hf.train(); ours.train()
    ids, pos = _batch()

    hf_loss = hf(ids, labels=ids).loss
    our_loss = _lm_loss(ours(ids, pos), ids)
    hf_loss.backward(); our_loss.backward()

    assert our_loss.item() == pytest.approx(hf_loss.item(), rel=1e-5)
    to_ours = {v: k for k, v in _weight_mapping(cfg).items()}
    ours_params = dict(ours.named_parameters())
    for hf_name, p in hf.named_parameters():
        q = ours_params[to_ours[hf_name]]
        assert q.grad is not None, hf_name
        rel = ((p.grad - q.grad).norm() / p.grad.norm()).item()
        assert rel < 1e-4, f"{hf_name}: relative grad error {rel:.2e}"


def test_training_reduces_loss():
    _, ours, _ = _pair()
    ids, pos = _batch()
    opt = torch.optim.AdamW(ours.parameters(), lr=3e-3)
    losses = []
    for _ in range(30):
        loss = _lm_loss(ours(ids, pos), ids)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_reduced_precision_forward_backward(dtype):
    _, ours, _ = _pair()
    ids, pos = _batch()
    with torch.no_grad():
        ref = ours(ids, pos)

    ours = ours.to(dtype)
    logits = ours(ids, pos)
    assert logits.dtype == dtype
    # RoPE runs in fp32 internally but must hand attention its input dtype back
    assert (logits.float() - ref).abs().max() < 0.1 * ref.abs().max()

    _lm_loss(logits, ids).backward()
    for name, p in ours.named_parameters():
        assert p.grad is not None and p.grad.dtype == dtype, name
        assert torch.isfinite(p.grad).all(), name


def test_attention_dropout_only_in_training():
    _, ours, cfg = _pair(attention_dropout=0.5)
    _, ours_nodrop, _ = _pair(attention_dropout=0.0)
    ids, pos = _batch()

    ours.train()
    torch.manual_seed(0); a = ours(ids, pos)
    torch.manual_seed(1); b = ours(ids, pos)
    assert not torch.allclose(a, b), "dropout should make training forwards differ"
    _lm_loss(a, ids).backward()

    ours.eval(); ours_nodrop.eval()
    with torch.no_grad():
        assert torch.equal(ours(ids, pos), ours(ids, pos))
        torch.testing.assert_close(ours(ids, pos), ours_nodrop(ids, pos))


def test_causal_mask_is_not_passed_with_is_causal():
    _, _, cfg = _pair()
    src = emit(build_llama_for_causal_lm(cfg), class_name="M")
    sdpa = [l for l in src.splitlines() if "scaled_dot_product_attention(" in l]
    assert sdpa
    for line in sdpa:
        assert "is_causal=True" in line and "attn_mask" not in line


def _single_attention_graph(*, is_causal: bool, use_causal_mask_op: bool):
    """x → q/k/v projections → GQA attention, with the mask given as a graph input
    (e.g. a padding mask) or produced by CausalMask."""
    b = GraphBuilder("attn")
    x = b.input("x")
    mask = b.causal_mask(x, name="cmask") if use_causal_mask_op else b.input("mask")
    q, k, v = b.separate_qkv_project(x, hidden_size=32, num_heads=4, num_kv_heads=2,
                                     head_dim=8, name="qkv")
    q = b.transpose(q, dim0=1, dim1=2, name="qt")
    k = b.transpose(k, dim0=1, dim1=2, name="kt")
    v = b.transpose(v, dim0=1, dim1=2, name="vt")
    out = b.gqa_attention(q, k, v, mask, num_heads=4, num_kv_heads=2, head_dim=8,
                          is_causal=is_causal, name="attn")
    b.output(out)
    return b.build()


def test_external_mask_is_merged_with_causal():
    torch.manual_seed(0)
    causal_model = mdl_compile(_single_attention_graph(is_causal=True, use_causal_mask_op=True), "A")()
    masked_model = mdl_compile(_single_attention_graph(is_causal=True, use_causal_mask_op=False), "A")()
    masked_model.load_state_dict(causal_model.state_dict())
    x = torch.randn(2, 6, 32)

    # an all-zero additive mask plus causality must equal plain causal attention
    zero = torch.zeros(2, 1, 6, 6)
    torch.testing.assert_close(masked_model(x, zero), causal_model(x))

    # masking out key 0 for every query must change the result (mask is honoured)
    pad = zero.clone(); pad[..., 1:, 0] = -math.inf
    assert not torch.allclose(masked_model(x, pad), causal_model(x))

    # boolean masks work too (True = attend)
    keep = torch.ones(2, 1, 6, 6, dtype=torch.bool)
    torch.testing.assert_close(masked_model(x, keep), causal_model(x))


def test_non_causal_attention_uses_mask_as_given():
    model = mdl_compile(_single_attention_graph(is_causal=False, use_causal_mask_op=False), "A")()
    x = torch.randn(1, 5, 32)
    full = model(x, torch.zeros(1, 1, 5, 5))
    # with no mask, the first position sees future tokens, so its output depends on x[:, 1:]
    x2 = x.clone(); x2[:, 1:] += 1.0
    assert not torch.allclose(full[:, 0], model(x2, torch.zeros(1, 1, 5, 5))[:, 0])
