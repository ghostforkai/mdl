"""
Tests for the ONNX backend.
"""
import pytest
import numpy as np
import onnx
import onnxruntime as ort

from mdl.ir.types import TensorType, DType
from mdl.ir.graph import GraphBuilder
from mdl.models.llama import LlamaConfig, build_llama_for_causal_lm
from mdl.backends.onnx import emit


LLAMA_INPUTS = {
    "input_ids":    TensorType(("B", "S"), DType.I64),
    "position_ids": TensorType(("B", "S"), DType.I64),
}


def tiny_cfg(**kwargs) -> LlamaConfig:
    defaults = dict(
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
    )
    defaults.update(kwargs)
    return LlamaConfig(**defaults)


def run_ort(proto: onnx.ModelProto, feeds: dict) -> list[np.ndarray]:
    """Run a model proto through ORT and return outputs."""
    import io
    buf = proto.SerializeToString()
    sess = ort.InferenceSession(buf, providers=["CPUExecutionProvider"])
    return sess.run(None, feeds)


# ---------------------------------------------------------------------------
# Structural tests — does emit() produce valid ONNX?
# ---------------------------------------------------------------------------

class TestONNXStructure:
    def setup_method(self):
        self.cfg   = tiny_cfg()
        self.graph = build_llama_for_causal_lm(self.cfg)
        self.proto = emit(self.graph, LLAMA_INPUTS)

    def test_valid_onnx(self):
        onnx.checker.check_model(self.proto)

    def test_graph_name(self):
        assert self.proto.graph.name == "LLaMA-CausalLM"

    def test_inputs(self):
        names = [i.name for i in self.proto.graph.input]
        assert "input_ids"    in names
        assert "position_ids" in names

    def test_output_shape(self):
        out  = self.proto.graph.output[0]
        dims = out.type.tensor_type.shape.dim
        # last dim should be vocab_size (concrete); first two are symbolic B, S
        assert dims[-1].dim_value == self.cfg.vocab_size

    def test_has_initializers(self):
        # Should have weight tensors for every Linear
        assert len(self.proto.graph.initializer) > 0

    def test_opset(self):
        from mdl.backends.onnx import OPSET
        opsets = {o.domain: o.version for o in self.proto.opset_import}
        assert opsets[""] == OPSET == 27

    def test_full_check(self):
        # full_check also runs ONNX shape inference against every node's schema
        onnx.checker.check_model(self.proto, full_check=True)


# ---------------------------------------------------------------------------
# Runtime tests — does ORT actually execute the graph?
# ---------------------------------------------------------------------------

class TestONNXRuntime:
    def setup_method(self):
        self.cfg   = tiny_cfg()
        self.graph = build_llama_for_causal_lm(self.cfg)
        self.proto = emit(self.graph, LLAMA_INPUTS)

    def test_ort_runs(self):
        feeds = {
            "input_ids":    np.zeros((2, 8), dtype=np.int64),
            "position_ids": np.arange(8, dtype=np.int64)[None].repeat(2, axis=0),
        }
        outputs = run_ort(self.proto, feeds)
        assert len(outputs) == 1

    def test_output_shape(self):
        feeds = {
            "input_ids":    np.zeros((2, 8), dtype=np.int64),
            "position_ids": np.arange(8, dtype=np.int64)[None].repeat(2, axis=0),
        }
        logits = run_ort(self.proto, feeds)[0]
        assert logits.shape == (2, 8, self.cfg.vocab_size)

    def test_no_nans(self):
        feeds = {
            "input_ids":    np.ones((2, 8), dtype=np.int64),
            "position_ids": np.arange(8, dtype=np.int64)[None].repeat(2, axis=0),
        }
        logits = run_ort(self.proto, feeds)[0]
        assert not np.isnan(logits).any()

    def test_different_batch_sizes(self):
        # Export with batch=2 but symbolic dims allow any batch
        for B in [1, 4]:
            feeds = {
                "input_ids":    np.zeros((B, 8), dtype=np.int64),
                "position_ids": np.arange(8, dtype=np.int64)[None].repeat(B, axis=0),
            }
            logits = run_ort(self.proto, feeds)[0]
            assert logits.shape == (B, 8, self.cfg.vocab_size)


# ---------------------------------------------------------------------------
# Weight loading — does ORT use weights from a real model?
# ---------------------------------------------------------------------------

class TestONNXWeights:
    def test_weights_change_output(self):
        """Randomizing weights should produce non-zero, different outputs."""
        cfg   = tiny_cfg()
        graph = build_llama_for_causal_lm(cfg)
        p1    = emit(graph, LLAMA_INPUTS)
        p2    = emit(graph, LLAMA_INPUTS)

        rng = np.random.default_rng(0)
        # Give p1 and p2 different random weights — only touch float32 weight matrices
        for proto in (p1, p2):
            for init in proto.graph.initializer:
                arr = onnx.numpy_helper.to_array(init)
                if arr.dtype != np.float32 or arr.ndim < 2:
                    continue  # skip shape tensors, scalars, int constants
                new_arr = rng.standard_normal(arr.shape).astype(np.float32) * 0.02
                new = onnx.numpy_helper.from_array(new_arr, name=init.name)
                init.CopyFrom(new)

        feeds = {
            "input_ids":    np.ones((1, 4), dtype=np.int64),
            "position_ids": np.arange(4, dtype=np.int64)[None],
        }
        o1 = run_ort(p1, feeds)[0]
        o2 = run_ort(p2, feeds)[0]
        assert not np.allclose(o1, o2)
        assert not np.isnan(o1).any()
