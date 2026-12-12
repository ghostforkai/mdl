"""Linear attention (Gated DeltaNet, as in Qwen3-Next / Qwen3.5)."""
from __future__ import annotations

from dataclasses import dataclass

from ..types import Bindings, DType, ShapeError, TensorType
from .base import Op


@dataclass
class CausalConv1d(Op):
    """Depthwise causal 1D convolution over the sequence, no bias.

    input/output: [B, S, channels]; weight: [channels, 1, kernel_size]
    """
    channels: int = 0
    kernel_size: int = 4

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        x = input_types[0]
        c = bindings.resolve(x.shape[-1])
        if isinstance(c, int) and c != self.channels:
            raise ShapeError(self.name, f"channels mismatch: tensor {c} != {self.channels}")
        return [x]


@dataclass
class DeltaGates(Op):
    """Per-head decay and write strength for the gated delta rule.

    inputs:  a, b  [B, S, num_heads]
    outputs: g    = -exp(A_log) * softplus(a + dt_bias)   (log-space decay, float32)
             beta = sigmoid(b)
    parameters: A_log [num_heads], dt_bias [num_heads]
    """
    num_heads: int = 0

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 2)
        a, b = input_types
        for name, x in (("a", a), ("b", b)):
            h = bindings.resolve(x.shape[-1])
            if isinstance(h, int) and h != self.num_heads:
                raise ShapeError(self.name, f"{name} last dim {h} != num_heads {self.num_heads}")
        return [TensorType(a.shape, DType.F32), b]


@dataclass
class GatedDeltaRule(Op):
    """The gated delta rule recurrence over the sequence (no state in or out).

    inputs: q, k [B, S, num_k_heads, k_head_dim]  (L2-normalised by the caller)
            v    [B, S, num_v_heads, v_head_dim]
            g, beta [B, S, num_v_heads]
    output: [B, S, num_v_heads, v_head_dim]

    Q/K head i serves value heads i*r .. i*r + r - 1, with r = num_v_heads / num_k_heads.
    Queries are scaled by 1/sqrt(k_head_dim).
    """
    num_k_heads: int = 0
    num_v_heads: int = 0
    k_head_dim: int = 0
    v_head_dim: int = 0

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 5)
        q, k, v, g, beta = input_types
        if self.num_k_heads <= 0 or self.num_v_heads % self.num_k_heads:
            raise ShapeError(self.name, f"num_v_heads {self.num_v_heads} must be a multiple of num_k_heads {self.num_k_heads}")
        for name, x, heads, dim in (("q", q, self.num_k_heads, self.k_head_dim),
                                    ("k", k, self.num_k_heads, self.k_head_dim),
                                    ("v", v, self.num_v_heads, self.v_head_dim)):
            if len(x.shape) != 4:
                raise ShapeError(self.name, f"{name} must be [B, S, heads, dim], got rank {len(x.shape)}")
            got = tuple(bindings.resolve(d) for d in x.shape[2:])
            if all(isinstance(d, int) for d in got) and got != (heads, dim):
                raise ShapeError(self.name, f"{name} heads/dim {got} != {(heads, dim)}")
        return [TensorType((*v.shape[:2], self.num_v_heads, self.v_head_dim), v.dtype)]


@dataclass
class GatedRMSNorm(Op):
    """RMSNorm(x) * weight * silu(z), normalising over the last dim.

    inputs: x, z with the same shape; parameter: weight [normalized_dim]
    """
    normalized_dim: int = 0
    eps: float = 1e-6

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 2)
        x, z = input_types
        last = bindings.resolve(x.shape[-1])
        if isinstance(last, int) and last != self.normalized_dim:
            raise ShapeError(self.name, f"normalized_dim mismatch: tensor {last} != {self.normalized_dim}")
        if x.shape != z.shape:
            raise ShapeError(self.name, f"x and z shapes differ: {x.shape} vs {z.shape}")
        return [x]
