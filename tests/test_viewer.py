"""
Tests for op source locations and the HTML viewer (mdl.viewer).
"""
import json
import linecache
from pathlib import Path

import pytest

from mdl.ir.graph import GraphBuilder
from mdl.ir.types import TensorType, DType
from mdl.models.llama import LlamaConfig, build_llama_for_causal_lm
from mdl.viewer import render_html, save_html, available_backends

LLAMA_INPUTS = {
    "input_ids":    TensorType(("B", "S"), DType.I64),
    "position_ids": TensorType(("B", "S"), DType.I64),
}


def tiny_llama():
    return build_llama_for_causal_lm(LlamaConfig(
        num_hidden_layers=2, hidden_size=64, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=1000,
    ))


def mlp(in_features_of_down=64):
    b = GraphBuilder("MLP")
    x = b.input("x")
    h = b.linear(x, in_features=16, out_features=64, name="up")
    h = b.silu(h, name="act")
    y = b.linear(h, in_features=in_features_of_down, out_features=16, name="down")
    b.output(y)
    return b.build()


MLP_INPUTS = {"x": TensorType(("B", 16))}


def page_data(html: str) -> dict:
    start = html.index("const D = ") + len("const D = ")
    end = html.index(";\nconst $ =", start)
    return json.loads(html[start:end].replace("<\\/", "</"))


# ---------------------------------------------------------------------------
# Source locations recorded by Graph.add_op
# ---------------------------------------------------------------------------

def test_locations_point_at_the_model_code():
    g = tiny_llama()
    assert set(g.locations) == {op.name for op in g.ops}
    for op in g.ops:
        path, line = g.locations[op.name]
        assert Path(path).name == "llama.py"
        assert "b." in linecache.getline(path, line), (op.name, line)


def test_layers_built_in_a_loop_share_source_lines():
    g = tiny_llama()
    assert g.locations["layer0_qkv"] == g.locations["layer1_qkv"]
    assert g.locations["layer0_qkv"] != g.locations["layer0_o_proj"]


def test_locations_for_user_code():
    g = mlp()
    path, line = g.locations["down"]
    assert path == __file__
    assert 'name="down"' in linecache.getline(path, line)


def test_locations_do_not_affect_graph_equality():
    assert mlp() == mlp()


# ---------------------------------------------------------------------------
# Viewer
# ---------------------------------------------------------------------------

def test_available_backends_include_the_core_ones():
    assert {"pytorch", "onnx"} <= set(available_backends())


def test_page_contains_every_stage():
    g = tiny_llama()
    d = page_data(render_html(g, LLAMA_INPUTS, backends=("pytorch", "onnx"), subtitle="tiny"))
    assert d["title"] == g.name and d["subtitle"] == "tiny"
    assert [o["name"] for o in d["graph"]["ops"]] == [op.name for op in g.ops]
    assert d["shapes"]["lm_head"] == "[B, S, 1000] f32"
    assert d["shapes_error"] is None
    assert set(d["backends"]) == {"pytorch", "onnx"}

    torch_lines = d["backends"]["pytorch"]["lines"]
    assert "layer0_attn" in torch_lines and "lm_head" in torch_lines

    onnx_ops = {n["ir_op"] for n in d["backends"]["onnx"]["nodes"]}
    assert "layer0_input_norm" in onnx_ops

    (src,) = d["dsl"]
    assert src["path"].endswith("llama.py")
    linked = {op for ops in src["lines"] for op in ops}
    assert linked == {op.name for op in g.ops}


def test_shape_error_is_shown_not_raised(tmp_path):
    path = save_html(mlp(in_features_of_down=32), MLP_INPUTS, tmp_path / "bad.html")
    d = page_data(path.read_text())
    assert d["shapes_error_op"] == "down"
    assert "in_features mismatch" in d["shapes_error"]


def test_backend_failure_is_shown_not_raised(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("emitter exploded")
    monkeypatch.setattr("mdl.backends.pytorch.emit", boom)
    d = page_data(render_html(mlp(), MLP_INPUTS, backends=("pytorch", "onnx")))
    assert "emitter exploded" in d["backends"]["pytorch"]["error"]
    assert "nodes" in d["backends"]["onnx"]


def test_notes_are_attached_to_backends():
    d = page_data(render_html(mlp(), MLP_INPUTS, backends=("pytorch",),
                              notes={"pytorch": "ran fine", "onnx": "not requested"}))
    assert d["backends"]["pytorch"]["note"] == "ran fine"
    assert "onnx" not in d["backends"]


def test_markup_in_names_cannot_break_out_of_the_page():
    b = GraphBuilder("evil</script><script>alert(1)</script>")
    x = b.input("x")
    b.output(b.silu(x, name="act"))
    html = render_html(b.build(), {"x": TensorType(("B", 4))}, backends=("pytorch",))
    assert html.count("</script>") == 1
    assert page_data(html)["title"].startswith("evil</script>")


def test_save_html_creates_parent_dirs(tmp_path):
    path = save_html(mlp(), MLP_INPUTS, tmp_path / "a" / "b" / "mlp.html", backends=("pytorch",))
    assert path.exists() and path.read_text().startswith("<!DOCTYPE html>")


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="unknown backend"):
        render_html(mlp(), MLP_INPUTS, backends=("tvm",))
