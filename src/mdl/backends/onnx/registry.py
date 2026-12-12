"""Registry for the ONNX backend: `@lowering("Linear")` registers how an op type
becomes ONNX nodes (a function of op and Ctx)."""
from __future__ import annotations

from typing import Callable

LOWER: dict[str, Callable] = {}


def lowering(*op_types: str):
    def register(fn):
        for t in op_types:
            assert t not in LOWER, f"duplicate ONNX lowering for {t}"
            LOWER[t] = fn
        return fn
    return register


def lower_op(op, ctx) -> None:
    fn = LOWER.get(type(op).__name__)
    if fn is None:
        raise NotImplementedError(f"No ONNX lowering for op type '{type(op).__name__}'")
    fn(op, ctx)
