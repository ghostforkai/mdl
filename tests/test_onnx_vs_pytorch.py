"""
The ONNX and PyTorch backends must compute the same function: compile one graph
to both, give them identical random weights, compare outputs in onnxruntime.
"""
import numpy as np
import onnxruntime as ort
import pytest
import torch

from mdl.backends.onnx import emit as emit_onnx, load_weights as load_onnx_weights
from mdl.ir.types import TensorType, DType
from mdl.runtime import compile as mdl_compile

B, S = 2, 11


def _ids_and_positions(vocab):
    g = torch.Generator().manual_seed(0)
    return torch.randint(0, vocab, (B, S), generator=g), torch.arange(S).expand(B, S).contiguous()


def compare(graph, input_types, feeds: dict, *, atol=1e-4):
    """Compile graph to both backends with the same random weights; return max abs diff."""
    torch.manual_seed(0)
    model = mdl_compile(graph, "M")().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.2)
        expected = model(*[feeds[n] for n in graph.inputs]).numpy()

    proto = emit_onnx(graph, input_types)
    load_onnx_weights(proto, model.state_dict())
    sess = ort.InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"])
    got = sess.run(None, {n: feeds[n].numpy() for n in graph.inputs})[0]
    assert got.shape == expected.shape
    diff = float(np.abs(got - expected).max())
    assert diff < atol, f"ONNX vs PyTorch max diff {diff:.2e}"
    return diff


def test_llama():
    from mdl.models.llama import LlamaConfig, build_llama_for_causal_lm
    cfg = LlamaConfig(num_hidden_layers=2, hidden_size=64, intermediate_size=128,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=200)
    ids, pos = _ids_and_positions(cfg.vocab_size)
    types = {"input_ids": TensorType(("B", "S"), DType.I64), "position_ids": TensorType(("B", "S"), DType.I64)}
    compare(build_llama_for_causal_lm(cfg), types, {"input_ids": ids, "position_ids": pos})


def test_modernbert():
    from mdl.models.modernbert import ModernBertConfig, build_modernbert_for_masked_lm
    cfg = ModernBertConfig(num_hidden_layers=3, hidden_size=64, intermediate_size=128,
                           num_attention_heads=4, vocab_size=200, pad_token_id=0, local_attention=8)
    ids, pos = _ids_and_positions(cfg.vocab_size)
    # a real sliding-window band (±4) so the sliding layers differ from the global ones
    i = torch.arange(S)
    band = torch.where((i[:, None] - i[None, :]).abs() <= cfg.sliding_window, 0.0, float("-inf"))
    feeds = {"input_ids": ids, "position_ids": pos,
             "full_attention_mask": torch.zeros(B, 1, S, S),
             "sliding_attention_mask": band.expand(B, 1, S, S).contiguous()}
    m4 = TensorType(("B", 1, "S", "S"))
    types = {"input_ids": TensorType(("B", "S"), DType.I64), "position_ids": TensorType(("B", "S"), DType.I64),
             "full_attention_mask": m4, "sliding_attention_mask": m4}
    compare(build_modernbert_for_masked_lm(cfg), types, feeds)


def test_load_weights_rejects_mismatches():
    from mdl.models.llama import LlamaConfig, build_llama_for_causal_lm
    cfg = LlamaConfig(num_hidden_layers=1, hidden_size=32, intermediate_size=64,
                      num_attention_heads=2, num_key_value_heads=1, vocab_size=50)
    proto = emit_onnx(build_llama_for_causal_lm(cfg), {"input_ids": TensorType(("B", "S"), DType.I64),
                                                       "position_ids": TensorType(("B", "S"), DType.I64)})
    with pytest.raises(ValueError, match="no initializer named 'nope.weight'"):
        load_onnx_weights(proto, {"nope.weight": np.zeros(3)})
    with pytest.raises(ValueError, match="shape"):
        load_onnx_weights(proto, {"lm_head.weight": np.zeros((3, 3))})


@pytest.mark.parametrize("external", [False, True])
def test_save_and_run_from_file(tmp_path, external):
    import onnx
    from mdl.backends.onnx import save
    from mdl.models.llama import LlamaConfig, build_llama_for_causal_lm
    cfg = LlamaConfig(num_hidden_layers=1, hidden_size=32, intermediate_size=64,
                      num_attention_heads=2, num_key_value_heads=1, vocab_size=50)
    graph = build_llama_for_causal_lm(cfg)
    torch.manual_seed(0)
    model = mdl_compile(graph, "M")().eval()
    ids, pos = torch.randint(0, 50, (1, 7)), torch.arange(7)[None]
    with torch.no_grad():
        expected = model(ids, pos).numpy()
    types = {"input_ids": TensorType(("B", "S"), DType.I64), "position_ids": TensorType(("B", "S"), DType.I64)}
    proto = emit_onnx(graph, types)
    load_onnx_weights(proto, model.state_dict())
    written = save(proto, tmp_path / "m.onnx", external_data=external)
    assert len(written) == (2 if external else 1)
    onnx.checker.check_model(str(tmp_path / "m.onnx"), full_check=True)
    sess = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input_ids": ids.numpy(), "position_ids": pos.numpy()})[0]
    np.testing.assert_allclose(got, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# Ops no built-in model uses yet
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dim", [0, 1, -1])
def test_gather_selects_along_dim(dim):
    from mdl.ir.graph import GraphBuilder
    from mdl.ir.shape import infer_shapes
    b = GraphBuilder("G")
    b.output(b.gather(b.input("x"), b.input("index"), dim=dim, name="picked"))
    graph = b.build()
    x = torch.randn(4, 5, 6)
    index = torch.tensor([3, 0, 0, 2])
    types = {"x": TensorType((4, 5, 6)), "index": TensorType((4,), DType.I64)}
    expected = x.index_select(dim, index)
    assert infer_shapes(graph, types)["picked"].shape == tuple(expected.shape)
    torch.testing.assert_close(mdl_compile(graph, "G")()(x, index), expected)
    compare(graph, types, {"x": x, "index": index})


def test_softmax():
    from mdl.ir.graph import GraphBuilder
    b = GraphBuilder("Sm")
    b.output(b.softmax(b.input("x"), dim=1))
    graph = b.build()
    x = torch.randn(3, 7, 2)
    torch.testing.assert_close(mdl_compile(graph, "Sm")()(x), x.softmax(1))
    compare(graph, {"x": TensorType((3, 7, 2))}, {"x": x})


def test_mse_and_bce_losses():
    import torch.nn.functional as F
    from mdl.ir.graph import GraphBuilder
    b = GraphBuilder("L")
    pred, target = b.input("pred"), b.input("target")
    b.output(b.mse_loss(pred, target))
    b.output(b.bce_with_logits_loss(pred, target))
    pred_t, target_t = torch.randn(4, 3, requires_grad=True), torch.rand(4, 3)
    mse, bce = mdl_compile(b.build(), "L")()(pred_t, target_t)
    torch.testing.assert_close(mse, F.mse_loss(pred_t, target_t))
    torch.testing.assert_close(bce, F.binary_cross_entropy_with_logits(pred_t, target_t))
    (mse + bce).backward()
    assert pred_t.grad is not None
