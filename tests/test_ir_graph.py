"""
Tests for the IR graph — structure, op ordering, value connectivity.
Run with:  uv run pytest -v
"""
import pytest
from mdl.ir.graph import GraphBuilder, Graph
from mdl.ir.ops import (
    Embedding, Linear, LayerNorm, QKVProject, RoPEEmbedding, ApplyRoPE,
    FullAttention, SlidingWindowAttention, GLULinear, Add, Dropout,
)
from mdl.models.modernbert import (
    ModernBertConfig, build_modernbert_base, build_modernbert_for_masked_lm,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ops_of_type(graph: Graph, op_class) -> list:
    return [op for op in graph.ops if isinstance(op, op_class)]


def op_named(graph: Graph, name: str):
    for op in graph.ops:
        if op.name == name:
            return op
    return None


def tiny_cfg(**kwargs) -> ModernBertConfig:
    defaults = dict(num_hidden_layers=2, hidden_size=64, intermediate_size=128,
                    num_attention_heads=4, vocab_size=1000)
    defaults.update(kwargs)
    return ModernBertConfig(**defaults)


# ---------------------------------------------------------------------------
# GraphBuilder primitive tests
# ---------------------------------------------------------------------------

class TestGraphBuilder:
    def test_input_registered(self):
        b = GraphBuilder("test")
        b.input("x")
        assert "x" in b.graph.values
        assert "x" in b.graph.inputs

    def test_output_registered(self):
        b = GraphBuilder("test")
        b.input("x")
        emb = b.embedding("x", vocab_size=100, embedding_dim=32)
        b.output(emb)
        assert emb in b.graph.outputs

    def test_duplicate_value_raises(self):
        b = GraphBuilder("test")
        b.input("x")
        with pytest.raises(ValueError, match="already exists"):
            b.input("x")

    def test_embedding_op(self):
        b = GraphBuilder("test")
        b.input("ids")
        out = b.embedding("ids", vocab_size=100, embedding_dim=32)
        g = b.build()
        emb_ops = ops_of_type(g, Embedding)
        assert len(emb_ops) == 1
        assert emb_ops[0].vocab_size == 100
        assert emb_ops[0].embedding_dim == 32
        assert out in g.values

    def test_linear_op(self):
        b = GraphBuilder("test")
        b.input("x")
        b.linear("x", in_features=64, out_features=128, bias=False)
        g = b.build()
        lin = ops_of_type(g, Linear)[0]
        assert lin.in_features == 64
        assert lin.out_features == 128
        assert lin.bias is False

    def test_chunk_produces_multiple_outputs(self):
        b = GraphBuilder("test")
        b.input("x")
        parts = b.chunk("x", chunks=2, dim=-1)
        assert len(parts) == 2
        g = b.build()
        for p in parts:
            assert p in g.values

    def test_qkv_project_produces_three_outputs(self):
        b = GraphBuilder("test")
        b.input("x")
        q, k, v = b.qkv_project("x", hidden_size=64, num_heads=4, head_dim=16)
        g = b.build()
        for val in (q, k, v):
            assert val in g.values

    def test_rope_produces_cos_sin(self):
        b = GraphBuilder("test")
        b.input("x")
        b.input("pos")
        cos, sin = b.rope_embedding("x", "pos", head_dim=16)
        g = b.build()
        assert cos in g.values
        assert sin in g.values

    def test_apply_rope_produces_two_outputs(self):
        b = GraphBuilder("test")
        for v in ("q", "k", "cos", "sin"):
            b.input(v)
        q2, k2 = b.apply_rope("q", "k", "cos", "sin")
        g = b.build()
        assert q2 in g.values
        assert k2 in g.values

    def test_op_ordering_preserved(self):
        b = GraphBuilder("test")
        b.input("x")
        a = b.embedding("x", vocab_size=100, embedding_dim=32)
        c = b.linear(a, in_features=32, out_features=64)
        g = b.build()
        assert g.ops[0].op_type() == "Embedding"
        assert g.ops[1].op_type() == "Linear"

    def test_producer_linked(self):
        b = GraphBuilder("test")
        b.input("x")
        out = b.embedding("x", vocab_size=100, embedding_dim=32)
        g = b.build()
        assert g.values[out].producer is not None
        assert isinstance(g.values[out].producer, Embedding)

    def test_input_has_no_producer(self):
        b = GraphBuilder("test")
        b.input("x")
        g = b.build()
        assert g.values["x"].producer is None


# ---------------------------------------------------------------------------
# ModernBERT base model structure
# ---------------------------------------------------------------------------

class TestModernBertBaseGraph:
    def setup_method(self):
        self.cfg = tiny_cfg()
        self.g = build_modernbert_base(self.cfg)

    def test_graph_has_inputs(self):
        assert "input_ids" in self.g.inputs
        assert "position_ids" in self.g.inputs

    def test_graph_has_output(self):
        assert len(self.g.outputs) == 1
        assert self.g.outputs[0] == "final_norm"

    def test_starts_with_embedding(self):
        assert isinstance(self.g.ops[0], Embedding)
        assert self.g.ops[0].vocab_size == self.cfg.vocab_size

    def test_ends_with_layer_norm(self):
        assert isinstance(self.g.ops[-1], LayerNorm)
        assert self.g.ops[-1].name == "final_norm"

    def test_correct_number_of_attention_layers(self):
        full = ops_of_type(self.g, FullAttention)
        sliding = ops_of_type(self.g, SlidingWindowAttention)
        assert len(full) + len(sliding) == self.cfg.num_hidden_layers

    def test_layer0_is_full_attention(self):
        # layer 0 is always full_attention (index % 3 == 0)
        assert self.cfg.layer_types[0] == "full_attention"
        assert op_named(self.g, "layer0_attn") is not None
        assert isinstance(op_named(self.g, "layer0_attn"), FullAttention)

    def test_layer1_is_sliding_attention(self):
        assert self.cfg.layer_types[1] == "sliding_attention"
        assert isinstance(op_named(self.g, "layer1_attn"), SlidingWindowAttention)

    def test_sliding_window_size(self):
        sliding = ops_of_type(self.g, SlidingWindowAttention)
        for op in sliding:
            assert op.window_size == self.cfg.sliding_window

    def test_residual_connections_exist(self):
        adds = ops_of_type(self.g, Add)
        # each layer has 2 residuals
        assert len(adds) == self.cfg.num_hidden_layers * 2

    def test_qkv_head_dim(self):
        qkvs = ops_of_type(self.g, QKVProject)
        for qkv in qkvs:
            assert qkv.head_dim == self.cfg.head_dim

    def test_glu_linear_intermediate_size(self):
        glus = ops_of_type(self.g, GLULinear)
        for glu in glus:
            assert glu.out_features == self.cfg.intermediate_size

    def test_no_dropout_when_zero(self):
        # default dropout is 0.0 — no Dropout ops should be emitted
        drops = ops_of_type(self.g, Dropout)
        assert len(drops) == 0

    def test_dropout_emitted_when_nonzero(self):
        cfg = tiny_cfg(embedding_dropout=0.1, mlp_dropout=0.1)
        g = build_modernbert_base(cfg)
        drops = ops_of_type(g, Dropout)
        assert len(drops) > 0

    def test_rope_theta_per_layer_type(self):
        ropes = ops_of_type(self.g, RoPEEmbedding)
        for rope in ropes:
            if rope.layer_type == "full_attention":
                assert rope.rope_theta == self.cfg.global_rope_theta
            else:
                assert rope.rope_theta == self.cfg.local_rope_theta

    def test_all_op_outputs_registered_as_values(self):
        for op in self.g.ops:
            for out in op.outputs:
                assert out in self.g.values, f"Output '{out}' of op '{op.name}' not in values"

    def test_all_op_inputs_exist_as_values(self):
        for op in self.g.ops:
            for inp in op.inputs:
                assert inp in self.g.values, f"Input '{inp}' of op '{op.name}' not in values"

    def test_graph_repr_contains_op_types(self):
        r = repr(self.g)
        assert "Embedding" in r
        assert "QKVProject" in r
        assert "FullAttention" in r
        assert "SlidingWindowAttention" in r
        assert "GLULinear" in r


# ---------------------------------------------------------------------------
# ModernBERT MLM model structure
# ---------------------------------------------------------------------------

class TestModernBertMLMGraph:
    def setup_method(self):
        self.cfg = tiny_cfg()
        self.g = build_modernbert_for_masked_lm(self.cfg)

    def test_output_is_lm_head(self):
        assert self.g.outputs[0] == "lm_head"

    def test_lm_head_output_size(self):
        lm_head = op_named(self.g, "lm_head")
        assert lm_head is not None
        assert isinstance(lm_head, Linear)
        assert lm_head.out_features == self.cfg.vocab_size

    def test_prediction_head_exists(self):
        assert op_named(self.g, "pred_dense") is not None
        assert op_named(self.g, "pred_norm") is not None
        assert op_named(self.g, "pred_act") is not None


# ---------------------------------------------------------------------------
# Config variations
# ---------------------------------------------------------------------------

class TestModernBertConfigs:
    def test_all_global_attention(self):
        cfg = tiny_cfg(global_attn_every_n_layers=1)
        g = build_modernbert_base(cfg)
        assert len(ops_of_type(g, FullAttention)) == cfg.num_hidden_layers
        assert len(ops_of_type(g, SlidingWindowAttention)) == 0

    def test_all_sliding_attention(self):
        # force all layers to sliding by setting a large n
        cfg = tiny_cfg(global_attn_every_n_layers=100)
        g = build_modernbert_base(cfg)
        # layer 0 is still full (0 % 100 == 0)
        assert ops_of_type(g, FullAttention)[0].name == "layer0_attn"

    def test_deeper_model(self):
        cfg = tiny_cfg(num_hidden_layers=6)
        g = build_modernbert_base(cfg)
        adds = ops_of_type(g, Add)
        assert len(adds) == 6 * 2

    def test_graph_name(self):
        g = build_modernbert_base(tiny_cfg())
        assert g.name == "ModernBERT"
        g2 = build_modernbert_for_masked_lm(tiny_cfg())
        assert g2.name == "ModernBERT-MLM"
