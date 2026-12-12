"""Shape, indexing and pooling ops."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..types import Bindings, Dim, ShapeError, TensorType
from .base import Op


@dataclass
class Reshape(Op):
    # target shape: an int, -1 (inferred from the other dims), or a symbolic name,
    # which keeps the input's size at the same position
    shape: tuple[Dim, ...] = field(default_factory=tuple)

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        x = input_types[0]
        if sum(1 for d in self.shape if d == -1) > 1:
            raise ShapeError(self.name, f"at most one -1 allowed in {self.shape}")
        if -1 not in self.shape:
            return [TensorType(self.shape, x.dtype)]
        # name the inferred dim: exact when the input's symbolic part is a single dim
        dims = [bindings.resolve(d) for d in x.shape]
        syms = [d for d in dims if not isinstance(d, int)]
        known_in = 1
        for d in dims:
            if isinstance(d, int):
                known_in *= d
        known_out = 1
        for d in self.shape:
            if isinstance(d, int) and d != -1:
                known_out *= d
        if not syms:
            if known_in % known_out:
                raise ShapeError(self.name, f"cannot reshape {x.shape} to {self.shape}")
            inferred: Dim = known_in // known_out
        elif len(syms) == 1 and known_in == known_out:
            inferred = syms[0]
        elif len(syms) == 1 and known_in % known_out == 0:
            inferred = f"{syms[0]}*{known_in // known_out}"
        elif len(syms) == 1 and known_out % known_in == 0:
            inferred = f"{syms[0]}/{known_out // known_in}"
        else:
            inferred = f"{self.name}_dim"
        return [TensorType(tuple(inferred if d == -1 else d for d in self.shape), x.dtype)]


@dataclass
class Transpose(Op):
    dim0: int = 0
    dim1: int = 1

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        x = input_types[0]
        shape = list(x.shape)
        shape[self.dim0], shape[self.dim1] = shape[self.dim1], shape[self.dim0]
        return [TensorType(tuple(shape), x.dtype)]


@dataclass
class Chunk(Op):
    chunks: int = 2
    dim: int = -1

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        x = input_types[0]
        dim = self.dim if self.dim >= 0 else len(x.shape) + self.dim
        d = x.shape[dim]
        if isinstance(d, int):
            if d % self.chunks != 0:
                raise ShapeError(self.name, f"dim {d} not divisible by chunks {self.chunks}")
            chunk_size = d // self.chunks
        else:
            chunk_size = f"{d}_chunk"
        out_shape = (*x.shape[:dim], chunk_size, *x.shape[dim+1:])
        return [TensorType(out_shape, x.dtype)] * self.chunks


@dataclass
class Unbind(Op):
    dim: int = 0

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        x = input_types[0]
        dim = self.dim if self.dim >= 0 else len(x.shape) + self.dim
        out_shape = (*x.shape[:dim], *x.shape[dim+1:])
        count = len(self.outputs)
        return [TensorType(out_shape, x.dtype)] * count


@dataclass
class Split(Op):
    """Split into consecutive pieces of the given sizes along dim."""
    sizes: tuple[int, ...] = field(default_factory=tuple)
    dim: int = -1

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        x = input_types[0]
        dim = self.dim if self.dim >= 0 else len(x.shape) + self.dim
        d = bindings.resolve(x.shape[dim])
        if isinstance(d, int) and d != sum(self.sizes):
            raise ShapeError(self.name, f"split sizes {self.sizes} sum to {sum(self.sizes)}, dim {dim} has {d}")
        return [TensorType((*x.shape[:dim], n, *x.shape[dim + 1:]), x.dtype) for n in self.sizes]


@dataclass
class Gather(Op):
    """Index select along `dim` (torch.index_select / ONNX Gather), e.g. picking the
    masked positions for sparse MLM prediction.

    inputs: x, index [K] int
    output: x with dim `dim` replaced by K
    """
    dim: int = 0

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 2)
        x, idx = input_types
        if len(idx.shape) != 1:
            raise ShapeError(self.name, f"index must be 1-D, got {idx.shape}")
        dim = self.dim if self.dim >= 0 else len(x.shape) + self.dim
        return [TensorType((*x.shape[:dim], idx.shape[0], *x.shape[dim + 1:]), x.dtype)]


@dataclass
class CLSPool(Op):
    """Extract the [CLS] token: output[:, 0]."""
    pass

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        x = input_types[0]   # [B, S, H]
        return [TensorType((x.shape[0], x.shape[2]), x.dtype)]


@dataclass
class MaskedMean(Op):
    """Mean pooling over sequence dim with attention mask."""
    seq_dim: int = 1

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 2)
        x = input_types[0]   # [B, S, H]
        return [TensorType((x.shape[0], x.shape[2]), x.dtype)]
