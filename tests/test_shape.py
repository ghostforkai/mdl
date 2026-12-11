"""
Tests for the shape inference pass.
"""
import pytest
from mdl.ir.graph import GraphBuilder
from mdl.ir.types import TensorType, DType
from mdl.ir.shape import infer_shapes, ShapeError
from mdl.models.modernbert import build_modernbert_base, build_modernbert_for_masked_lm, ModernBertConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def tiny_cfg(**kwargs) -> ModernBertConfig:
    defaults = dict(num_hidden_layers=2, hidden_size=64, intermediate_size=128,
                    num_attention_heads=4, vocab_size=1000)
    defaults.update(kwargs)
    return ModernBertConfig(**defaults)


MODERNBERT_INPUTS = {
    "input_ids":    TensorType(("B", "S"), DType.I64),
    "position_ids": TensorType(("B", "S"), DType.I64),
}


# ---------------------------------------------------------------------------
# Primitive op shape rules
# ---------------------------------------------------------------------------

class TestPrimitiveShapes:
    def test_embedding(self):
        b = GraphBuilder("t")
        b.input("ids", TensorType(("B", "S"), DType.I64))
        out = b.embedding("ids", vocab_size=100, embedding_dim=32)
        shapes = infer_shapes(b.build(), {"ids": TensorType(("B", "S"), DType.I64)})
        assert shapes[out].shape == ("B", "S", 32)
        assert shapes[out].dtype == DType.F32

    def test_linear_preserves_batch_dims(self):
        b = GraphBuilder("t")
        b.input("x")
        out = b.linear("x", in_features=64, out_features=128)
        shapes = infer_shapes(b.build(), {"x": TensorType(("B", "S", 64), DType.F32)})
        assert shapes[out].shape == ("B", "S", 128)

    def test_linear_wrong_in_features_raises(self):
        b = GraphBuilder("t")
        b.input("x")
        b.linear("x", in_features=32, out_features=64)
        with pytest.raises(ShapeError, match="in_features mismatch"):
            infer_shapes(b.build(), {"x": TensorType(("B", 64), DType.F32)})

    def test_layer_norm_passthrough(self):
        b = GraphBuilder("t")
        b.input("x")
        out = b.layer_norm("x", normalized_dim=64)
        shapes = infer_shapes(b.build(), {"x": TensorType(("B", "S", 64), DType.F32)})
        assert shapes[out].shape == ("B", "S", 64)

    def test_layer_norm_wrong_dim_raises(self):
        b = GraphBuilder("t")
        b.input("x")
        b.layer_norm("x", normalized_dim=32)
        with pytest.raises(ShapeError):
            infer_shapes(b.build(), {"x": TensorType(("B", 64), DType.F32)})

    def test_add_shape_match(self):
        b = GraphBuilder("t")
        b.input("a")
        b.input("b")
        out = b.add("a", "b")
        shapes = infer_shapes(b.build(), {
            "a": TensorType(("B", "S", 64), DType.F32),
            "b": TensorType(("B", "S", 64), DType.F32),
        })
        assert shapes[out].shape == ("B", "S", 64)

    def test_add_shape_mismatch_raises(self):
        b = GraphBuilder("t")
        b.input("a")
        b.input("b")
        b.add("a", "b")
        with pytest.raises(ShapeError, match="shape mismatch"):
            infer_shapes(b.build(), {
                "a": TensorType(("B", "S", 64), DType.F32),
                "b": TensorType(("B", "S", 32), DType.F32),
            })

    def test_transpose(self):
        b = GraphBuilder("t")
        b.input("x")
        out = b.transpose("x", dim0=1, dim1=2)
        shapes = infer_shapes(b.build(), {"x": TensorType(("B", "S", 12, 64), DType.F32)})
        assert shapes[out].shape == ("B", 12, "S", 64)

    def test_chunk(self):
        b = GraphBuilder("t")
        b.input("x")
        parts = b.chunk("x", chunks=2, dim=-1)
        shapes = infer_shapes(b.build(), {"x": TensorType(("B", "S", 128), DType.F32)})
        for p in parts:
            assert shapes[p].shape == ("B", "S", 64)

    def test_chunk_indivisible_raises(self):
        b = GraphBuilder("t")
        b.input("x")
        b.chunk("x", chunks=3, dim=-1)
        with pytest.raises(ShapeError, match="not divisible"):
            infer_shapes(b.build(), {"x": TensorType(("B", 64), DType.F32)})

    def test_glu_linear(self):
        b = GraphBuilder("t")
        b.input("x")
        out = b.glu_linear("x", in_features=64, out_features=128)
        shapes = infer_shapes(b.build(), {"x": TensorType(("B", "S", 64), DType.F32)})
        assert shapes[out].shape == ("B", "S", 128)

    def test_qkv_project(self):
        b = GraphBuilder("t")
        b.input("x")
        q, k, v = b.qkv_project("x", hidden_size=64, num_heads=4, head_dim=16)
        shapes = infer_shapes(b.build(), {"x": TensorType(("B", "S", 64), DType.F32)})
        for val in (q, k, v):
            assert shapes[val].shape == ("B", "S", 4, 16)

    def test_full_attention_output_shape(self):
        b = GraphBuilder("t")
        for v in ("q", "k", "v", "mask"):
            b.input(v)
        out = b.full_attention("q", "k", "v", "mask", num_heads=4, head_dim=16)
        shapes = infer_shapes(b.build(), {
            "q":    TensorType(("B", 4, "S", 16), DType.F32),
            "k":    TensorType(("B", 4, "S", 16), DType.F32),
            "v":    TensorType(("B", 4, "S", 16), DType.F32),
            "mask": TensorType(("B", "S", "S"), DType.F32),
        })
        assert shapes[out].shape == ("B", "S", 64)

    def test_loss_produces_scalar(self):
        b = GraphBuilder("t")
        b.input("logits")
        b.input("labels")
        out = b.cross_entropy_loss("logits", "labels")
        shapes = infer_shapes(b.build(), {
            "logits": TensorType(("B", 1000), DType.F32),
            "labels": TensorType(("B",), DType.I64),
        })
        assert shapes[out].shape == ()


# ---------------------------------------------------------------------------
# Full ModernBERT shape pass
# ---------------------------------------------------------------------------

class TestModernBertShapes:
    def test_base_model_no_error(self):
        cfg = tiny_cfg()
        g = build_modernbert_base(cfg)
        shapes = infer_shapes(g, MODERNBERT_INPUTS)
        assert shapes is not None

    def test_output_shape(self):
        cfg = tiny_cfg()
        g = build_modernbert_base(cfg)
        shapes = infer_shapes(g, MODERNBERT_INPUTS)
        out = g.outputs[0]
        assert shapes[out].shape == ("B", "S", cfg.hidden_size)

    def test_mlm_output_shape(self):
        cfg = tiny_cfg()
        g = build_modernbert_for_masked_lm(cfg)
        shapes = infer_shapes(g, MODERNBERT_INPUTS)
        out = g.outputs[0]
        assert shapes[out].shape == ("B", "S", cfg.vocab_size)

    def test_all_values_have_shapes(self):
        cfg = tiny_cfg()
        g = build_modernbert_base(cfg)
        shapes = infer_shapes(g, MODERNBERT_INPUTS)
        for op in g.ops:
            for out in op.outputs:
                assert out in shapes, f"missing shape for '{out}'"

    def test_attention_output_is_hidden_size(self):
        cfg = tiny_cfg()
        g = build_modernbert_base(cfg)
        shapes = infer_shapes(g, MODERNBERT_INPUTS)
        for op in g.ops:
            if op.op_type() in ("FullAttention", "SlidingWindowAttention"):
                s = shapes[op.outputs[0]]
                assert s.shape[-1] == cfg.hidden_size

    def test_residuals_have_consistent_shape(self):
        from mdl.ir.ops import Add
        cfg = tiny_cfg()
        g = build_modernbert_base(cfg)
        shapes = infer_shapes(g, MODERNBERT_INPUTS)
        for op in g.ops:
            if isinstance(op, Add):
                a, b_ = shapes[op.inputs[0]], shapes[op.inputs[1]]
                assert a.shape == b_.shape, f"residual shape mismatch at {op.name}: {a.shape} vs {b_.shape}"

    def test_concrete_batch_and_seq(self):
        cfg = tiny_cfg()
        g = build_modernbert_base(cfg)
        shapes = infer_shapes(g, {
            "input_ids":    TensorType((2, 128), DType.I64),
            "position_ids": TensorType((2, 128), DType.I64),
        })
        out = g.outputs[0]
        assert shapes[out].shape == (2, 128, cfg.hidden_size)
