"""Core tensor ops: embeddings, projections, norms, elementwise math and activations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..types import Bindings, DType, ShapeError, TensorType
from .base import Op


@dataclass
class Embedding(Op):
    vocab_size: int = 0
    embedding_dim: int = 0
    padding_idx: Optional[int] = None

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        ids = input_types[0]  # [B, S] int
        return [TensorType((*ids.shape, self.embedding_dim), DType.F32)]


@dataclass
class Linear(Op):
    in_features: int = 0
    out_features: int = 0
    bias: bool = True

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        x = input_types[0]
        if isinstance(x.shape[-1], int) and x.shape[-1] != self.in_features:
            raise ShapeError(self.name, f"in_features mismatch: tensor last dim {x.shape[-1]} != {self.in_features}")
        return [TensorType((*x.shape[:-1], self.out_features), x.dtype)]


def _infer_norm(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
    self._check_inputs(input_types, 1)
    x = input_types[0]
    last = bindings.resolve(x.shape[-1])
    if isinstance(last, int) and last != self.normalized_dim:
        raise ShapeError(self.name, f"normalized_dim mismatch: tensor {last} != {self.normalized_dim}")
    return [x]


@dataclass
class LayerNorm(Op):
    normalized_dim: int = 0
    eps: float = 1e-5
    bias: bool = True

    infer = _infer_norm


@dataclass
class RMSNorm(Op):
    normalized_dim: int = 0
    eps: float = 1e-5
    # Qwen3-Next/3.5 style: scale by (1 + weight), weight initialised to zero,
    # normalisation computed in float32.
    unit_offset: bool = False

    infer = _infer_norm


@dataclass
class Dropout(Op):
    p: float = 0.0

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        return [input_types[0]]


def _infer_broadcast(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
    # numpy-style broadcasting; a symbolic dim only matches itself or 1
    self._check_inputs(input_types, 2)
    a, b = input_types
    if a.shape == b.shape:
        return [a]
    n = max(len(a.shape), len(b.shape))
    pa = (1,) * (n - len(a.shape)) + tuple(a.shape)
    pb = (1,) * (n - len(b.shape)) + tuple(b.shape)
    out = []
    for da, db in zip(pa, pb):
        ra, rb = bindings.resolve(da), bindings.resolve(db)
        if ra == rb or rb == 1:
            out.append(da)
        elif ra == 1:
            out.append(db)
        else:
            raise ShapeError(self.name, f"shape mismatch: {a.shape} vs {b.shape}")
    return [TensorType(tuple(out), a.dtype)]


@dataclass
class Add(Op):
    infer = _infer_broadcast


@dataclass
class Mul(Op):
    infer = _infer_broadcast


def _infer_same_as_input(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
    self._check_inputs(input_types, 1)
    return [input_types[0]]


@dataclass
class GELU(Op):
    approximate: bool = False

    infer = _infer_same_as_input


@dataclass
class SiLU(Op):
    infer = _infer_same_as_input


@dataclass
class Softmax(Op):
    dim: int = -1

    infer = _infer_same_as_input


@dataclass
class Sigmoid(Op):
    infer = _infer_same_as_input


@dataclass
class L2Norm(Op):
    """x * rsqrt(sum(x^2, dim=-1) + eps)."""
    eps: float = 1e-6

    infer = _infer_same_as_input


@dataclass
class GLULinear(Op):
    """Linear → chunk(2, dim=-1) → act(left) * right  (GeGLU / SwiGLU)."""
    in_features: int = 0
    out_features: int = 0   # size of each half after chunk
    bias: bool = False
    activation: str = "gelu"  # "gelu" | "silu"

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        x = input_types[0]
        return [TensorType((*x.shape[:-1], self.out_features), x.dtype)]
