"""
Tests for the PyTorch emitter — validates generated source is syntactically
correct and contains the expected structure.
"""
import ast
import pytest
from mdl.ir.graph import GraphBuilder
from mdl.ir.types import TensorType, DType
from mdl.models.modernbert import build_modernbert_base, build_modernbert_for_masked_lm, ModernBertConfig
from mdl.backends.pytorch import emit


def tiny_cfg(**kwargs) -> ModernBertConfig:
    defaults = dict(num_hidden_layers=2, hidden_size=64, intermediate_size=128,
                    num_attention_heads=4, vocab_size=1000)
    defaults.update(kwargs)
    return ModernBertConfig(**defaults)


def parse_source(src: str) -> ast.Module:
    return ast.parse(src)


# ---------------------------------------------------------------------------
# Basic emitter output
# ---------------------------------------------------------------------------

class TestEmitterOutput:
    def test_emits_string(self):
        g = build_modernbert_base(tiny_cfg())
        src = emit(g)
        assert isinstance(src, str)
        assert len(src) > 0

    def test_valid_python_syntax(self):
        g = build_modernbert_base(tiny_cfg())
        src = emit(g)
        # will raise SyntaxError if invalid
        tree = ast.parse(src)
        assert tree is not None

    def test_contains_imports(self):
        g = build_modernbert_base(tiny_cfg())
        src = emit(g)
        assert "import torch" in src
        assert "import torch.nn as nn" in src
        assert "import torch.nn.functional as F" in src

    def test_contains_class(self):
        g = build_modernbert_base(tiny_cfg())
        src = emit(g, class_name="ModernBERT")
        assert "class ModernBERT(nn.Module):" in src

    def test_custom_class_name(self):
        g = build_modernbert_base(tiny_cfg())
        src = emit(g, class_name="MyModel")
        assert "class MyModel(nn.Module):" in src

    def test_contains_init(self):
        g = build_modernbert_base(tiny_cfg())
        src = emit(g)
        assert "def __init__(self):" in src

    def test_contains_forward(self):
        g = build_modernbert_base(tiny_cfg())
        src = emit(g)
        assert "def forward(self" in src

    def test_forward_has_graph_inputs(self):
        g = build_modernbert_base(tiny_cfg())
        src = emit(g)
        assert "input_ids" in src
        assert "position_ids" in src

    def test_forward_has_return(self):
        g = build_modernbert_base(tiny_cfg())
        src = emit(g)
        assert "return " in src


# ---------------------------------------------------------------------------
# __init__ contains expected nn modules
# ---------------------------------------------------------------------------

class TestInitModules:
    def setup_method(self):
        self.src = emit(build_modernbert_base(tiny_cfg()))

    def test_has_embedding(self):
        assert "nn.Embedding(" in self.src

    def test_has_linear(self):
        assert "nn.Linear(" in self.src

    def test_has_layer_norm(self):
        assert "nn.LayerNorm(" in self.src

    def test_embedding_vocab_size(self):
        cfg = tiny_cfg(vocab_size=999)
        src = emit(build_modernbert_base(cfg))
        assert "nn.Embedding(999," in src

    def test_linear_dimensions(self):
        cfg = tiny_cfg(hidden_size=64)
        src = emit(build_modernbert_base(cfg))
        assert "nn.Linear(64, 64" in src

    def test_layer_norm_eps(self):
        cfg = tiny_cfg()
        src = emit(build_modernbert_base(cfg))
        assert f"eps={cfg.norm_eps}" in src


# ---------------------------------------------------------------------------
# Forward body contains expected ops
# ---------------------------------------------------------------------------

class TestForwardBody:
    def setup_method(self):
        self.src = emit(build_modernbert_base(tiny_cfg()))

    def test_has_rope_embed_call(self):
        assert "_rope_embed(" in self.src

    def test_has_apply_rope_call(self):
        assert "_apply_rope(" in self.src

    def test_has_sdpa(self):
        assert "scaled_dot_product_attention" in self.src

    def test_has_unbind_for_qkv(self):
        assert ".unbind(" in self.src

    def test_has_glu_chunk(self):
        assert ".chunk(2" in self.src

    def test_has_transpose(self):
        assert ".transpose(" in self.src

    def test_has_residual_add(self):
        # residual connections are + operations
        assert " + " in self.src


# ---------------------------------------------------------------------------
# MLM model
# ---------------------------------------------------------------------------

class TestMLMEmitter:
    def test_mlm_valid_syntax(self):
        g = build_modernbert_for_masked_lm(tiny_cfg())
        src = emit(g, class_name="ModernBERTMLM")
        ast.parse(src)

    def test_mlm_has_lm_head(self):
        g = build_modernbert_for_masked_lm(tiny_cfg())
        src = emit(g)
        assert "lm_head" in src


# ---------------------------------------------------------------------------
# Control flow
# ---------------------------------------------------------------------------

class TestControlFlowEmit:
    def test_if_emits_python_if(self):
        b = GraphBuilder("t")
        b.input("cond")
        b.input("x")
        outs = b.if_("cond", "x",
            true_fn=lambda b: b.output(b.gelu("x", name="y")),
            false_fn=lambda b: b.output(b.silu("x", name="y")),
            outputs=["y"],
        )
        b.output(outs[0])
        src = emit(b.build(), class_name="CondModel")
        ast.parse(src)
        assert "if cond:" in src

    def test_for_emits_python_for(self):
        b = GraphBuilder("t")
        b.input("start")
        b.input("stop")
        b.input("step")
        b.input("x")
        outs = b.for_loop("start", "stop", "step", ["x"],
            lambda bb, i: bb.output(bb.linear("x", in_features=64,
                                               out_features=64, name="x_out")))
        b.output(outs[0])
        src = emit(b.build(), class_name="ForModel")
        ast.parse(src)
        assert "for " in src
        assert "range(" in src

    def test_while_emits_python_while(self):
        b = GraphBuilder("t")
        b.input("init_cond")
        b.input("x")

        def cond(cb):
            cb.output("x")

        def body(bb):
            out = bb.linear("x", in_features=64, out_features=64, name="x_out")
            bb.output(out)

        outs = b.while_loop("init_cond", ["x"], cond, body)
        b.output(outs[0])
        src = emit(b.build(), class_name="WhileModel")
        ast.parse(src)
        assert "while " in src


# ---------------------------------------------------------------------------
# Rope helpers present
# ---------------------------------------------------------------------------

class TestRopeHelpers:
    def test_rope_helper_in_source(self):
        g = build_modernbert_base(tiny_cfg())
        src = emit(g)
        assert "def _rope_embed(" in src
        assert "def _apply_rope(" in src
