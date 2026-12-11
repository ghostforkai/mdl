"""
Qwen3.5 (dense, text-only) against Hugging Face transformers, with shared random weights.
"""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mdl.ir.shape import infer_shapes
from mdl.ir.types import TensorType, DType
from mdl.models.qwen3_5 import Qwen35Config, build_qwen3_5_for_causal_lm, cfg_from_hf, weight_mapping
from mdl.runtime import compile as mdl_compile, load_weights

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3_5ForCausalLM"):
    pytest.skip("transformers has no Qwen3.5", allow_module_level=True)

INPUTS = {"input_ids": TensorType(("B", "S"), DType.I64), "position_ids": TensorType(("B", "S"), DType.I64)}
VOCAB = 200


def hf_tiny(**overrides):
    kw = dict(vocab_size=VOCAB, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
              num_attention_heads=4, num_key_value_heads=2, head_dim=32,
              linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
              linear_value_head_dim=8, linear_conv_kernel_dim=4, attn_implementation="eager")
    kw.update(overrides)
    return transformers.Qwen3_5TextConfig(**kw)


def pair(seed=0, **overrides):
    """A tiny HF Qwen3.5 with non-trivial weights and our compiled model with the same weights."""
    torch.manual_seed(seed)
    hf_cfg = hf_tiny(**overrides)
    hf = transformers.Qwen3_5ForCausalLM(hf_cfg).float().eval()
    with torch.no_grad():
        # HF initialises the (1 + w) norms to zero and the gated norm to one; perturb
        # every parameter so a wrong mapping or formula can't hide behind the defaults
        for p in hf.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    cfg = cfg_from_hf(hf_cfg)
    ours = mdl_compile(build_qwen3_5_for_causal_lm(cfg), "Qwen35")().eval()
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
