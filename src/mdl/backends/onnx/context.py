"""Emitter state for the ONNX backend: nodes, initializers and what lowerings tell each other."""
from __future__ import annotations

from typing import Optional

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from ...ir.types import DType, TensorType


# ---------------------------------------------------------------------------
# dtype helpers
# ---------------------------------------------------------------------------

_DTYPE_TO_TP = {
    DType.F32:  TensorProto.FLOAT,
    DType.F16:  TensorProto.FLOAT16,
    DType.BF16: TensorProto.BFLOAT16,
    DType.I32:  TensorProto.INT32,
    DType.I64:  TensorProto.INT64,
    DType.BOOL: TensorProto.BOOL,
}

_NP_DTYPE = {
    DType.F32:  np.float32,
    DType.F16:  np.float16,
    DType.I32:  np.int32,
    DType.I64:  np.int64,
    DType.BOOL: bool,
}


def _tp(dtype: DType) -> int:
    return _DTYPE_TO_TP[dtype]


def _shape(t: TensorType) -> list:
    return list(t.shape)


# ---------------------------------------------------------------------------
# Emitter state
# ---------------------------------------------------------------------------


class Ctx:
    """Mutable state threaded through the emitter."""

    def __init__(self, shapes: dict[str, TensorType]):
        self.shapes        = shapes          # value name → TensorType
        self.nodes:   list = []
        self.inits:   list = []              # initializers (weight tensors)
        self._counter: dict[str, int] = {}
        # Maps transposed value name → its pre-transpose source name.
        # Used by GQA to recover flat [B, S, n*D] Q/K/V without emitting
        # the transpose nodes that GQA doesn't need.
        self.pre_transpose: dict[str, str] = {}
        # Maps RoPEEmbedding op name → (cos_cache_init, sin_cache_init).
        # cos/sin caches are [max_seq, head_dim/2] float32 initializers.
        self.rope_caches: dict[str, tuple[str, str]] = {}
        # Maps ApplyRoPE output names back to their pre-rope inputs (q, k).
        # GQA reads these to get the pre-rope flat tensors.
        self.pre_rope: dict[str, str] = {}
        # Deduplication registry for rope caches: (theta, head_dim, max_seq) → (cos_name, sin_name)
        self._rope_cache_registry: dict[tuple, tuple[str, str]] = {}
        # Set of ApplyRoPE output value names that feed into a GQAAttention op.
        # When an ApplyRoPE output is in this set it becomes a no-op (RoPE is
        # fused into GroupQueryAttention). Otherwise RotaryEmbedding handles it.
        self.gqa_rope_outputs: set[str] = set()
        # Maps ApplyRoPE output name → (cos_cache, sin_cache, num_heads, head_dim)
        # so FullAttention/SlidingWindowAttention can emit com.microsoft.RotaryEmbedding.
        self.mha_rope_info: dict[str, tuple] = {}
        # GQAAttention ops that the contrib GroupQueryAttention kernel can't take
        # (partial rotary it doesn't support): they lower to the standard
        # RotaryEmbedding + Attention ops instead, on [B, H, S, D] tensors.
        self.std_attention: set[str] = set()
        self.std_rope_outputs: set[str] = set()
        # values produced by CausalMask ops
        self.causal_masks: set[str] = set()
        # cos/sin outputs of per-token RoPE tables (MRoPE, vision RoPE) → their
        # half-width tables [B, S, R/2] and rotated width R, for RotaryEmbedding
        self.rope_tables: dict[str, tuple[str, str, int]] = {}

    def fresh(self, prefix: str) -> str:
        n = self._counter.get(prefix, 0)
        self._counter[prefix] = n + 1
        return f"_{prefix}_{n}"

    def dtype_of(self, name: str) -> DType:
        return self.shapes[name].dtype

    def shape_of(self, name: str) -> list:
        return list(self.shapes[name].shape)

    def tp_of(self, name: str) -> int:
        return _tp(self.dtype_of(name))

    def node(self, op: str, inputs: list[str], outputs: list[str],
             name: str = "", **attrs) -> onnx.NodeProto:
        n = helper.make_node(op, inputs=inputs, outputs=outputs,
                             name=name, **attrs)
        self.nodes.append(n)
        return n

    def const_tensor(self, name: str, arr: np.ndarray) -> str:
        init = numpy_helper.from_array(arr, name=name)
        self.inits.append(init)
        return name

    def const_scalar(self, prefix: str, value, dtype: np.dtype) -> str:
        name = self.fresh(prefix)
        arr  = np.array(value, dtype=dtype)
        return self.const_tensor(name, arr)

    def const_1d(self, prefix: str, values, dtype: np.dtype) -> str:
        name = self.fresh(prefix)
        arr  = np.array(values, dtype=dtype)
        return self.const_tensor(name, arr)

    def linear(self, x: str, out_name: str, op_name: str,
               in_features: int, out_features: int, bias: bool,
               param_name: Optional[str] = None) -> None:
        """Emit a Linear projection using MatMul + optional Add.
        Works for any input rank (2D, 3D, ...).
        Weight initializer is named {param_name or op_name}.weight (matching PyTorch state_dict).
        """
        param_name = param_name or op_name
        w  = f"{param_name}.weight"
        wt = self.fresh(f"{op_name}_wt")
        self.const_tensor(w, np.zeros((out_features, in_features), dtype=np.float32))
        self.node("Transpose", [w], [wt], name=f"{op_name}_wt", perm=[1, 0])
        if bias:
            mm = self.fresh(f"{op_name}_mm")
            b  = f"{param_name}.bias"
            self.const_tensor(b, np.zeros((out_features,), dtype=np.float32))
            self.node("MatMul", [x, wt], [mm], name=f"{op_name}_mm")
            self.node("Add",    [mm, b], [out_name], name=op_name)
        else:
            self.node("MatMul", [x, wt], [out_name], name=op_name)
