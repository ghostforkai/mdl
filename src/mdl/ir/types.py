from __future__ import annotations
from dataclasses import dataclass, field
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
