"""Attention: rotary embeddings, Q/K/V projections, attention kernels and the causal mask."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..types import Bindings, DType, ShapeError, TensorType
from .base import Op


@dataclass
class RoPEEmbedding(Op):
    """Compute (cos, sin) position tables for a given layer type."""
    head_dim: int = 0
    max_seq_len: int = 8192
    rope_theta: float = 10000.0
    rope_type: str = "default"           # "default" | "llama3" | etc.
    layer_type: str = "full_attention"   # "full_attention" | "sliding_attention"

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        # inputs: [hidden, position_ids] — we only need position_ids shape for seq_len
        # outputs: cos [S, head_dim], sin [S, head_dim]
        pos = input_types[1]   # [B, S] or [S]
        seq_dim = pos.shape[-1]
        rope_type = TensorType((seq_dim, self.head_dim), DType.F32)
        return [rope_type, rope_type]


@dataclass
class MRoPEEmbedding(Op):
    """Multimodal RoPE tables from 3D (temporal, height, width) positions, with the
    frequencies interleaved across the axes as in Qwen3-VL / Qwen3.5: frequency j uses
    the height position when j % 3 == 1 and j < 3 * mrope_section[1], the width
    position when j % 3 == 2 and j < 3 * mrope_section[2], otherwise the temporal one.

    inputs: position_ids [3, B, S]
    outputs: cos, sin [B, S, head_dim] (head_dim = rotated width; halves repeated)
    """
    head_dim: int = 0
    rope_theta: float = 10000.0
    mrope_section: tuple[int, ...] = (11, 11, 10)

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        pos = input_types[0]
        if len(pos.shape) != 3 or bindings.unify(pos.shape[0], 3, self.name) != 3:
            raise ShapeError(self.name, f"position_ids must be [3, B, S], got {pos.shape}")
        if sum(self.mrope_section) != self.head_dim // 2:
            raise ShapeError(self.name, f"mrope_section {self.mrope_section} must sum to head_dim/2 = {self.head_dim // 2}")
        table = TensorType((pos.shape[1], pos.shape[2], self.head_dim), DType.F32)
        return [table, table]


@dataclass
class VisionRoPEEmbedding(Op):
    """2D RoPE tables for image patches: the first half of the rotated frequencies
    follow the row, the second half the column (Qwen2-VL family vision encoders).

    inputs: position_ids [N, 2] (row, col)
    outputs: cos, sin [1, N, head_dim] (halves repeated)
    """
    head_dim: int = 0
    rope_theta: float = 10000.0

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        pos = input_types[0]
        if len(pos.shape) != 2 or bindings.unify(pos.shape[1], 2, self.name) != 2:
            raise ShapeError(self.name, f"position_ids must be [N, 2], got {pos.shape}")
        if self.head_dim % 4:
            raise ShapeError(self.name, f"head_dim {self.head_dim} must be a multiple of 4")
        table = TensorType((1, pos.shape[0], self.head_dim), DType.F32)
        return [table, table]


@dataclass
class ApplyRoPE(Op):
    """Rotate Q and K tensors by precomputed (cos, sin)."""
    unsqueeze_dim: int = 1

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 4)
        q, k = input_types[0], input_types[1]
        return [q, k]


@dataclass
class QKVProject(Op):
    """Fused Linear that projects hidden → Q, K, V and splits them."""
    hidden_size: int = 0
    num_heads: int = 0
    head_dim: int = 0
    bias: bool = False

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        x = input_types[0]   # [B, S, hidden] → each of Q,K,V is [B, S, H, D]
        head_shape = (*x.shape[:-1], self.num_heads, self.head_dim)
        qkv_type = TensorType(head_shape, x.dtype)
        return [qkv_type, qkv_type, qkv_type]


@dataclass
class SeparateQKVProject(Op):
    """Three separate Linear projections for Q, K, V — used by GQA models.

    Q is projected to num_heads * head_dim.
    K and V are projected to num_kv_heads * head_dim (smaller for GQA).

    outputs: [q, k, v]
    """
    hidden_size: int = 0
    num_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    bias: bool = False

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        x = input_types[0]   # [B, S, hidden]
        q_shape  = (*x.shape[:-1], self.num_heads,    self.head_dim)
        kv_shape = (*x.shape[:-1], self.num_kv_heads, self.head_dim)
        return [TensorType(q_shape, x.dtype), TensorType(kv_shape, x.dtype), TensorType(kv_shape, x.dtype)]


def _infer_attention(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
    # inputs: q [B, H, S, D], k [B, H, S, D], v [B, H, S, D], mask
    # output: [B, S, H*D] — attention reshapes heads back into hidden dim
    q = input_types[0]
    batch, h, s, d = q.shape
    if isinstance(h, int) and isinstance(d, int):
        out_shape = (batch, s, h * d)
    else:
        out_shape = (batch, s, "hidden")
    return [TensorType(out_shape, q.dtype)]


@dataclass
class FullAttention(Op):
    num_heads: int = 0
    head_dim: int = 0
    dropout: float = 0.0
    is_causal: bool = False
    scale: Optional[float] = None

    infer = _infer_attention


@dataclass
class SlidingWindowAttention(Op):
    num_heads: int = 0
    head_dim: int = 0
    window_size: int = 64
    dropout: float = 0.0
    scale: Optional[float] = None

    infer = _infer_attention


@dataclass
class GQAAttention(Op):
    """Grouped Query Attention — K/V heads are repeated to match Q heads.

    inputs: [q, k, v, mask]
    q shape: [B, num_heads, S, head_dim]
    k shape: [B, num_kv_heads, S, head_dim]
    v shape: [B, num_kv_heads, S, head_dim]
    output:  [B, S, num_heads * head_dim]
    """
    num_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    dropout: float = 0.0
    is_causal: bool = True
    scale: Optional[float] = None

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        # q: [B, num_heads, S, D]  output: [B, S, num_heads*D]
        q = input_types[0]
        batch, h, s, d = q.shape
        if isinstance(h, int) and isinstance(d, int):
            out_shape = (batch, s, h * d)
        else:
            out_shape = (batch, s, "hidden")
        return [TensorType(out_shape, q.dtype)]


@dataclass
class CausalMask(Op):
    """Generate a causal attention mask for decoder self-attention.

    inputs: [hidden_states]  — used only to read [B, S] shape and device
    output: additive mask [B, 1, S, S] with -inf above diagonal, 0 on/below
    """
    pass

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        x = input_types[0]   # [B, S, hidden]
        b, s = x.shape[0], x.shape[1]
        return [TensorType((b, 1, s, s), DType.F32)]
