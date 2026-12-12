from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Union


class DType(Enum):
    F32 = "f32"
    F16 = "f16"
    BF16 = "bf16"
    I32 = "i32"
    I64 = "i64"
    BOOL = "bool"


# A dimension is either a known integer or a symbolic name like "B", "S", "H"
Dim = Union[int, str]


@dataclass(frozen=True)
class TensorType:
    shape: tuple[Dim, ...]
    dtype: DType = DType.F32

    def __repr__(self):
        shape_str = ", ".join(str(d) for d in self.shape)
        return f"Tensor[{shape_str}; {self.dtype.value}]"

    def rank(self) -> int:
        return len(self.shape)

    def with_dtype(self, dtype: DType) -> TensorType:
        return TensorType(self.shape, dtype)

    def with_shape(self, shape: tuple[Dim, ...]) -> TensorType:
        return TensorType(shape, self.dtype)


@dataclass
class ShapeError(Exception):
    op_name: str
    message: str

    def __str__(self):
        return f"[{self.op_name}] {self.message}"


# ---------------------------------------------------------------------------
# Symbolic dim unification
# A "binding" maps symbolic names like "B", "S" to concrete ints.
# During inference we accumulate bindings and check for contradictions.
# ---------------------------------------------------------------------------

class Bindings:
    def __init__(self):
        self._map: dict[str, int] = {}

    def resolve(self, dim: Dim) -> Dim:
        if isinstance(dim, int):
            return dim
        return self._map.get(dim, dim)

    def unify(self, a: Dim, b: Dim, op_name: str) -> Dim:
        a, b = self.resolve(a), self.resolve(b)
        if isinstance(a, int) and isinstance(b, int):
            if a != b:
                raise ShapeError(op_name, f"dimension mismatch: {a} != {b}")
            return a
        if isinstance(a, int):
            if isinstance(b, str):
                self._map[b] = a
            return a
        if isinstance(b, int):
            if isinstance(a, str):
                self._map[a] = b
            return b
        # both symbolic — treat as equal (same name or compatible unknowns)
        return a

    def resolve_shape(self, shape: tuple[Dim, ...]) -> tuple[Dim, ...]:
        return tuple(self.resolve(d) for d in shape)
