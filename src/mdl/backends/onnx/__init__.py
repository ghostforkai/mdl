"""
ONNX backend — emits a self-contained ONNX ModelProto from an mdl IR graph.

Stateless export (no KV cache), opset 27. Attention uses onnxruntime's fused
com.microsoft kernels (GroupQueryAttention, MultiHeadAttention, RotaryEmbedding)
where they apply, and the standard RotaryEmbedding / Attention ops otherwise.
Gated DeltaNet layers use the standard LinearAttention op.

Usage:
    from mdl.backends.onnx import emit
    model_proto = emit(graph, input_shapes)
    onnx.save(model_proto, "model.onnx")

Each op family has a module here that registers its lowering (see registry.py).
"""
from . import core, tensor, attention, linear_attention, moe, padding, vision, control_flow, loss  # noqa: F401
from .emit import OPSET, emit, initializer_bytes, load_weights, save

__all__ = ["OPSET", "emit", "initializer_bytes", "load_weights", "save"]
