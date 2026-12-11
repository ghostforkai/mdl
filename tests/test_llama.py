"""
Tests for LLaMA IR graph + PyTorch emitter.
"""
import ast
import pytest
from mdl.ir.ops import (
    SeparateQKVProject, GQAAttention, CausalMask,
    RMSNorm, Embedding, Linear, Add, SiLU, Mul,
)
from mdl.ir.graph import Graph
from mdl.ir.types import TensorType, DType
from mdl.ir.shape import infer_shapes
from mdl.models.llama import LlamaConfig, build_llama, build_llama_for_causal_lm
from mdl.backends.pytorch import emit


def tiny_cfg(**kwargs) -> LlamaConfig:
    defaults = dict(
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,   # GQA: 2 KV heads for 4 Q heads
        vocab_size=1000,
    )
    defaults.update(kwargs)
    return LlamaConfig(**defaults)


LLAMA_INPUTS = {
    "input_ids":    TensorType(("B", "S"), DType.I64),
    "position_ids": TensorType(("B", "S"), DType.I64),
}


def ops_of_type(graph: Graph, cls):
    return [op for op in graph.ops if isinstance(op, cls)]


def op_named(graph: Graph, name: str):
    return next((op for op in graph.ops if op.name == name), None)


# ---------------------------------------------------------------------------
# Graph structure
# ---------------------------------------------------------------------------

class TestLlamaGraph:
    def setup_method(self):
        self.cfg = tiny_cfg()
        self.g = build_llama(self.cfg)

    def test_graph_name(self):
        assert self.g.name == "LLaMA"

    def test_graph_inputs(self):
        assert "input_ids" in self.g.inputs
        assert "position_ids" in self.g.inputs

    def test_starts_with_embedding(self):
        assert isinstance(self.g.ops[0], Embedding)

    def test_has_causal_mask(self):
        assert len(ops_of_type(self.g, CausalMask)) == 1

    def test_ends_with_rms_norm(self):
        assert isinstance(self.g.ops[-1], RMSNorm)
        assert self.g.ops[-1].name == "final_norm"

    def test_correct_num_gqa_layers(self):
        gqas = ops_of_type(self.g, GQAAttention)
        assert len(gqas) == self.cfg.num_hidden_layers

    def test_gqa_head_counts(self):
        for op in ops_of_type(self.g, GQAAttention):
            assert op.num_heads == self.cfg.num_attention_heads
            assert op.num_kv_heads == self.cfg.num_key_value_heads

    def test_gqa_is_causal(self):
        for op in ops_of_type(self.g, GQAAttention):
            assert op.is_causal is True

    def test_separate_qkv_projections(self):
        sqkvs = ops_of_type(self.g, SeparateQKVProject)
        assert len(sqkvs) == self.cfg.num_hidden_layers
        for op in sqkvs:
            assert op.num_heads == self.cfg.num_attention_heads
            assert op.num_kv_heads == self.cfg.num_key_value_heads

    def test_uses_rms_norm_not_layer_norm(self):
        from mdl.ir.ops import LayerNorm
        assert len(ops_of_type(self.g, LayerNorm)) == 0
        assert len(ops_of_type(self.g, RMSNorm)) > 0

    def test_swiglu_mlp_structure(self):
        # each layer: gate_proj(Linear) → silu → up_proj(Linear) → mul → down_proj(Linear)
        silus = ops_of_type(self.g, SiLU)
        muls  = ops_of_type(self.g, Mul)
        assert len(silus) == self.cfg.num_hidden_layers
        assert len(muls)  == self.cfg.num_hidden_layers

    def test_residual_connections(self):
        adds = ops_of_type(self.g, Add)
        # 2 per layer (post-attn + post-mlp)
        assert len(adds) == self.cfg.num_hidden_layers * 2

    def test_all_values_connected(self):
        for op in self.g.ops:
            for inp in op.inputs:
                assert inp in self.g.values, f"input '{inp}' of '{op.name}' not in values"
            for out in op.outputs:
                assert out in self.g.values, f"output '{out}' of '{op.name}' not in values"


# ---------------------------------------------------------------------------
# Causal LM model
# ---------------------------------------------------------------------------

class TestLlamaCausalLM:
    def test_has_lm_head(self):
        g = build_llama_for_causal_lm(tiny_cfg())
        lm = op_named(g, "lm_head")
        assert lm is not None
        assert isinstance(lm, Linear)

    def test_lm_head_vocab_size(self):
        cfg = tiny_cfg(vocab_size=999)
        g = build_llama_for_causal_lm(cfg)
        lm = op_named(g, "lm_head")
        assert lm.out_features == 999

    def test_lm_head_no_bias(self):
        g = build_llama_for_causal_lm(tiny_cfg())
        lm = op_named(g, "lm_head")
        assert lm.bias is False


# ---------------------------------------------------------------------------
# Shape inference
# ---------------------------------------------------------------------------

class TestLlamaShapes:
    def test_no_shape_error(self):
        g = build_llama(tiny_cfg())
        shapes = infer_shapes(g, LLAMA_INPUTS)
        assert shapes is not None

    def test_output_shape(self):
        cfg = tiny_cfg()
        g = build_llama(cfg)
        shapes = infer_shapes(g, LLAMA_INPUTS)
        out = g.outputs[0]
        assert shapes[out].shape == ("B", "S", cfg.hidden_size)

    def test_causal_lm_output_shape(self):
        cfg = tiny_cfg()
        g = build_llama_for_causal_lm(cfg)
        shapes = infer_shapes(g, LLAMA_INPUTS)
        out = g.outputs[0]
        assert shapes[out].shape == ("B", "S", cfg.vocab_size)

    def test_causal_mask_shape(self):
        g = build_llama(tiny_cfg())
        shapes = infer_shapes(g, LLAMA_INPUTS)
        assert shapes["causal_mask"].shape == ("B", 1, "S", "S")

    def test_gqa_output_is_hidden_size(self):
        cfg = tiny_cfg()
        g = build_llama(cfg)
        shapes = infer_shapes(g, LLAMA_INPUTS)
        for op in ops_of_type(g, GQAAttention):
            assert shapes[op.outputs[0]].shape[-1] == cfg.hidden_size

    def test_separate_qkv_shapes(self):
        cfg = tiny_cfg()
        g = build_llama(cfg)
        shapes = infer_shapes(g, LLAMA_INPUTS)
        for op in ops_of_type(g, SeparateQKVProject):
            q_shape = shapes[op.outputs[0]].shape
            k_shape = shapes[op.outputs[1]].shape
            # Q: [..., num_heads, head_dim]
            assert q_shape[-2] == cfg.num_attention_heads
            assert q_shape[-1] == cfg.head_dim
            # K: [..., num_kv_heads, head_dim]
            assert k_shape[-2] == cfg.num_key_value_heads
            assert k_shape[-1] == cfg.head_dim

    def test_residuals_consistent(self):
        cfg = tiny_cfg()
        g = build_llama(cfg)
        shapes = infer_shapes(g, LLAMA_INPUTS)
        for op in ops_of_type(g, Add):
            a = shapes[op.inputs[0]]
            b = shapes[op.inputs[1]]
            assert a.shape == b.shape, f"residual mismatch at {op.name}: {a.shape} vs {b.shape}"

    def test_concrete_shapes(self):
        cfg = tiny_cfg()
        g = build_llama(cfg)
        shapes = infer_shapes(g, {
            "input_ids":    TensorType((2, 16), DType.I64),
            "position_ids": TensorType((2, 16), DType.I64),
        })
        assert shapes[g.outputs[0]].shape == (2, 16, cfg.hidden_size)


# ---------------------------------------------------------------------------
# PyTorch emitter
# ---------------------------------------------------------------------------

class TestLlamaEmitter:
    def setup_method(self):
        self.cfg = tiny_cfg()
        self.g = build_llama(self.cfg)
        self.src = emit(self.g, class_name="LLaMA")

    def test_valid_syntax(self):
        ast.parse(self.src)

    def test_has_class(self):
        assert "class LLaMA(nn.Module):" in self.src

    def test_has_separate_qkv_modules(self):
        # SeparateQKVProject emits three modules per layer
        assert "layer0_qkv_q" in self.src
        assert "layer0_qkv_k" in self.src
        assert "layer0_qkv_v" in self.src

    def test_has_rms_norm(self):
        assert "nn.RMSNorm(" in self.src

    def test_has_repeat_interleave(self):
        # GQA with n_rep > 1 must repeat KV heads
        assert "repeat_interleave" in self.src

    def test_has_causal_mask(self):
        assert "torch.triu(" in self.src

    def test_has_unflatten(self):
        assert ".unflatten(" in self.src

    def test_has_sdpa(self):
        assert "scaled_dot_product_attention" in self.src

    def test_swiglu_uses_silu(self):
        assert "F_silu" in self.src

    def test_causal_lm_valid_syntax(self):
        g = build_llama_for_causal_lm(self.cfg)
        src = emit(g, class_name="LLaMAForCausalLM")
        ast.parse(src)
        assert "lm_head" in src
