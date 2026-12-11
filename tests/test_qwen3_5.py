"""
Qwen3.5 and Qwen3.5-MoE (text) against Hugging Face transformers, with shared random weights.
"""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mdl.ir.shape import infer_shapes
from mdl.ir.types import TensorType, DType
from mdl.models.qwen3_5 import (
    Qwen35Config, build_qwen3_5_for_causal_lm, causal_lm_loss, cfg_from_hf, weight_mapping,
)
from mdl.runtime import compile as mdl_compile, load_weights

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3_5ForCausalLM"):
    pytest.skip("transformers has no Qwen3.5", allow_module_level=True)

INPUTS = {"input_ids": TensorType(("B", "S"), DType.I64), "position_ids": TensorType(("B", "S"), DType.I64)}
MASKED_INPUTS = {**INPUTS, "attention_mask": TensorType(("B", "S"), DType.I64)}
VOCAB = 200


def hf_tiny(moe=False, **overrides):
    kw = dict(vocab_size=VOCAB, hidden_size=64, num_hidden_layers=4,
              num_attention_heads=4, num_key_value_heads=2, head_dim=32,
              linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
              linear_value_head_dim=8, linear_conv_kernel_dim=4, attn_implementation="eager")
    if moe:
        kw.update(num_experts=8, num_experts_per_tok=3, moe_intermediate_size=24,
                  shared_expert_intermediate_size=40, output_router_logits=True,
                  router_aux_loss_coef=0.05)
    else:
        kw.update(intermediate_size=96)
    kw.update(overrides)
    return (transformers.Qwen3_5MoeTextConfig if moe else transformers.Qwen3_5TextConfig)(**kw)


def pair(seed=0, moe=False, attention_mask=False, **overrides):
    """A tiny HF Qwen3.5 with non-trivial weights and our compiled model with the same weights."""
    torch.manual_seed(seed)
    hf_cfg = hf_tiny(moe, **overrides)
    hf = (transformers.Qwen3_5MoeForCausalLM if moe else transformers.Qwen3_5ForCausalLM)(hf_cfg).float().eval()
    with torch.no_grad():
        # HF initialises the (1 + w) norms to zero and the gated norm to one; perturb
        # every parameter so a wrong mapping or formula can't hide behind the defaults
        for p in hf.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    cfg = cfg_from_hf(hf_cfg)
    ours = mdl_compile(build_qwen3_5_for_causal_lm(cfg, attention_mask=attention_mask), "Qwen35")().eval()
    load_weights(ours, hf.state_dict(), weight_mapping(cfg), strict=True)
    return hf, ours, cfg


def batch(S=21, B=2):
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, VOCAB, (B, S), generator=g), torch.arange(S).expand(B, S).contiguous()


def test_config_from_hf():
    cfg = cfg_from_hf(hf_tiny())
    assert cfg.layer_types == ["linear_attention"] * 3 + ["full_attention"]
    assert cfg.rotary_dim == 8 and cfg.head_dim == 32
    assert Qwen35Config(num_hidden_layers=8).layer_types == (["linear_attention"] * 3 + ["full_attention"]) * 2


def test_shapes():
    cfg = cfg_from_hf(hf_tiny())
    shapes = infer_shapes(build_qwen3_5_for_causal_lm(cfg), INPUTS)
    assert shapes["lm_head"].shape == ("B", "S", VOCAB)
    assert shapes["layer0_delta"].shape == ("B", "S", 4, 8)


def test_weight_mapping_covers_every_parameter():
    hf, ours, cfg = pair()
    mapping = weight_mapping(cfg)
    assert set(mapping) == set(dict(ours.named_parameters()))
    assert set(mapping.values()) == set(dict(hf.named_parameters()))


@pytest.mark.parametrize("S", [1, 21, 70])   # 70 > chunk size 64: crosses a chunk boundary
def test_logits_match_hf(S):
    hf, ours, _ = pair()
    ids, pos = batch(S)
    with torch.no_grad():
        expected = hf(ids).logits
        got = ours(ids, pos)
    torch.testing.assert_close(got, expected, atol=2e-4, rtol=1e-4)


def test_gradients_match_hf():
    hf, ours, cfg = pair()
    hf.train(); ours.train()
    ids, pos = batch()
    hf(ids, labels=ids).loss.backward()
    F.cross_entropy(ours(ids, pos)[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1)).backward()
    ours_params = dict(ours.named_parameters())
    for ours_name, hf_name in weight_mapping(cfg).items():
        a, b = dict(hf.named_parameters())[hf_name].grad, ours_params[ours_name].grad
        rel = ((a - b).norm() / a.norm().clamp_min(1e-12)).item()
        assert rel < 1e-3, f"{ours_name}: relative grad error {rel:.2e}"


def test_bf16_runs():
    _, ours, _ = pair()
    ids, pos = batch()
    with torch.no_grad():
        ref = ours(ids, pos)
        out = ours.to(torch.bfloat16)(ids, pos)
    assert out.dtype == torch.bfloat16
    assert (out.float() - ref).abs().max() < 0.05 * ref.abs().max()


# head_dim 32 → 8 rotary dims: too narrow for contrib GroupQueryAttention, so standard
# RotaryEmbedding + Attention; head_dim 64 → 16 rotary dims: the fused contrib kernel
# (the real models' 64 of 256 also take that path)
@pytest.mark.parametrize("head_dim,attention_op", [(32, "Attention"), (64, "GroupQueryAttention")])
@pytest.mark.parametrize("S", [1, 21, 70])
def test_onnx_matches_hf(S, head_dim, attention_op):
    import onnx
    import onnxruntime as ort
    from mdl.backends.onnx import emit, load_weights as load_onnx_weights

    hf, ours, cfg = pair(head_dim=head_dim)
    proto = emit(build_qwen3_5_for_causal_lm(cfg), INPUTS)
    onnx.checker.check_model(proto, full_check=True)
    op_types = {n.op_type for n in proto.graph.node}
    assert attention_op in op_types and "LinearAttention" in op_types
    load_onnx_weights(proto, ours.state_dict())
    sess = ort.InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"])
    ids, pos = batch(S)
    got = sess.run(None, {"input_ids": ids.numpy(), "position_ids": pos.numpy()})[0]
    with torch.no_grad():
        expected = hf(ids).logits.numpy()
    np.testing.assert_allclose(got, expected, atol=2e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# Padding (attention_mask input)
# ---------------------------------------------------------------------------

def padded_batch(side, S=21):
    """Row 0 full, row 1 padded on the given side; HF-style position ids."""
    ids, _ = batch(S)
    mask = torch.ones(2, S, dtype=torch.long)
    if side == "right":
        mask[1, 15:] = 0
    else:
        mask[1, :6] = 0
    pos = (mask.cumsum(-1) - 1).clamp_min(0)
    return ids, pos, mask


@pytest.mark.parametrize("moe", [False, True])
@pytest.mark.parametrize("side", ["right", "left"])
def test_padding_matches_hf(side, moe):
    hf, ours, _ = pair(moe=moe, attention_mask=True)
    ids, pos, mask = padded_batch(side)
    with torch.no_grad():
        expected = hf(ids, attention_mask=mask, position_ids=pos)
        got = ours(ids, pos, mask)
    logits = got[0] if moe else got
    real = mask.bool()
    # logits at padding positions are meaningless (in HF they even differ between eager and sdpa)
    torch.testing.assert_close(logits[real], expected.logits[real], atol=2e-4, rtol=1e-4)
    if moe:
        torch.testing.assert_close(got[1], expected.aux_loss, atol=1e-5, rtol=1e-5)


def test_causal_lm_loss_skips_predictions_from_padding():
    logits = torch.randn(1, 5, VOCAB)
    labels = torch.randint(0, VOCAB, (1, 5))
    mask = torch.tensor([[0, 0, 1, 1, 1]])
    # left padding: position 1 (padding) would predict label 2 (the first real token)
    expected = F.cross_entropy(logits[0, 2:4], labels[0, 3:5])
    torch.testing.assert_close(causal_lm_loss(logits, labels.masked_fill(mask == 0, -100),
                                              attention_mask=mask), expected)


# ---------------------------------------------------------------------------
# Mixture of experts
# ---------------------------------------------------------------------------

def test_moe_config_and_mapping():
    hf, ours, cfg = pair(moe=True)
    assert cfg.num_experts == 8 and cfg.num_experts_per_tok == 3 and cfg.output_router_logits
    mapping = weight_mapping(cfg)
    assert set(mapping) == set(dict(ours.named_parameters()))
    assert set(mapping.values()) == set(dict(hf.named_parameters()))


@pytest.mark.parametrize("S", [1, 21, 70])
def test_moe_logits_match_hf(S):
    hf, ours, _ = pair(moe=True)
    ids, pos = batch(S)
    with torch.no_grad():
        expected = hf(ids)
        logits, aux = ours(ids, pos)
    torch.testing.assert_close(logits, expected.logits, atol=2e-4, rtol=1e-4)
    torch.testing.assert_close(aux, expected.aux_loss, atol=1e-5, rtol=1e-5)


def test_moe_training_loss_and_gradients_match_hf():
    """Cross-entropy + router_aux_loss_coef * load-balancing loss on a right-padded batch:
    same loss and the same gradient for every parameter (router included)."""
    hf, ours, cfg = pair(moe=True, attention_mask=True)
    hf.train(); ours.train()
    ids, pos, mask = padded_batch("right")
    labels = ids.masked_fill(mask == 0, -100)

    hf_loss = hf(ids, attention_mask=mask, position_ids=pos, labels=labels).loss
    logits, aux = ours(ids, pos, mask)
    loss = causal_lm_loss(logits, labels, aux, attention_mask=mask,
                          router_aux_loss_coef=cfg.router_aux_loss_coef)
    torch.testing.assert_close(loss, hf_loss, atol=1e-5, rtol=1e-5)

    hf_loss.backward(); loss.backward()
    hf_params, ours_params = dict(hf.named_parameters()), dict(ours.named_parameters())
    for ours_name, hf_name in weight_mapping(cfg).items():
        a, b = hf_params[hf_name].grad, ours_params[ours_name].grad
        assert b is not None, ours_name
        rel = ((a - b).norm() / a.norm().clamp_min(1e-12)).item()
        assert rel < 1e-3, f"{ours_name}: relative grad error {rel:.2e}"


def test_moe_aux_loss_trains_the_router():
    """The load-balancing loss alone must reach the router weights."""
    _, ours, _ = pair(moe=True)
    ids, pos = batch()
    _, aux = ours(ids, pos)
    aux.backward()
    grads = {n: p.grad for n, p in ours.named_parameters() if n.endswith("router_weight")}
    assert grads and all(g is not None and g.abs().sum() > 0 for g in grads.values())


def test_moe_trains_from_scratch():
    """Our own initialisation (no HF weights): a few AdamW steps on a fixed batch."""
    torch.manual_seed(0)
    cfg = cfg_from_hf(hf_tiny(moe=True))
    model = mdl_compile(build_qwen3_5_for_causal_lm(cfg, attention_mask=True), "Qwen35")().train()
    experts = [p for n, p in model.named_parameters() if n.endswith(("gate_up_proj", "down_proj", "router_weight"))]
    assert experts and all(abs(p.std().item() - cfg.initializer_range) < 0.005 for p in experts)

    ids, pos, mask = padded_batch("right")
    labels = ids.masked_fill(mask == 0, -100)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(30):
        logits, aux = model(ids, pos, mask)
        loss = causal_lm_loss(logits, labels, aux, attention_mask=mask,
                              router_aux_loss_coef=cfg.router_aux_loss_coef)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert all(np.isfinite(losses))
    assert losses[-1] < 0.5 * losses[0], losses


def test_moe_bf16_backward():
    _, ours, cfg = pair(moe=True, attention_mask=True)
    ours = ours.to(torch.bfloat16).train()
    ids, pos, mask = padded_batch("left")
    logits, aux = ours(ids, pos, mask)
    assert logits.dtype == torch.bfloat16
    causal_lm_loss(logits, ids.masked_fill(mask == 0, -100), aux, attention_mask=mask).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in ours.parameters())


# ---------------------------------------------------------------------------
# MoE and padding in ONNX
# ---------------------------------------------------------------------------

def _ort_session(graph, types, state_dict):
    import onnx
    import onnxruntime as ort
    from mdl.backends.onnx import emit, load_weights as load_onnx_weights
    proto = emit(graph, types)
    onnx.checker.check_model(proto, full_check=True)
    load_onnx_weights(proto, state_dict)
    return proto, ort.InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"])


@pytest.mark.parametrize("S", [1, 21, 70])
def test_moe_onnx_matches_hf(S):
    hf, ours, cfg = pair(moe=True)
    proto, sess = _ort_session(build_qwen3_5_for_causal_lm(cfg), INPUTS, ours.state_dict())
    assert "MoE" in {n.op_type for n in proto.graph.node}
    ids, pos = batch(S)
    logits, aux = sess.run(None, {"input_ids": ids.numpy(), "position_ids": pos.numpy()})
    with torch.no_grad():
        expected = hf(ids)
    np.testing.assert_allclose(logits, expected.logits.numpy(), atol=2e-4, rtol=1e-4)
    np.testing.assert_allclose(aux, expected.aux_loss.numpy(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("moe", [False, True])
@pytest.mark.parametrize("side", ["right", "left"])
def test_onnx_padding_matches_hf(side, moe):
    hf, ours, cfg = pair(moe=moe, attention_mask=True)
    _, sess = _ort_session(build_qwen3_5_for_causal_lm(cfg, attention_mask=True), MASKED_INPUTS,
                           ours.state_dict())
    ids, pos, mask = padded_batch(side)
    outs = sess.run(None, {"input_ids": ids.numpy(), "position_ids": pos.numpy(), "attention_mask": mask.numpy()})
    with torch.no_grad():
        expected = hf(ids, attention_mask=mask, position_ids=pos)
    real = mask.bool().numpy()
    np.testing.assert_allclose(outs[0][real], expected.logits.numpy()[real], atol=2e-4, rtol=1e-4)
    if moe:
        np.testing.assert_allclose(outs[1], expected.aux_loss.numpy(), atol=1e-5, rtol=1e-5)
