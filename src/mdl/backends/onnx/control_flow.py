"""Control flow is not part of the stateless ONNX export."""
from __future__ import annotations


from .context import Ctx
from .registry import lowering


@lowering("If", "ForLoop", "WhileLoop")
def _control_flow(op, ctx: Ctx) -> None:
    t = op.op_type()
    raise NotImplementedError(
        f"Control flow op '{t}' is not supported in the stateless ONNX export. "
        "Use the PyTorch backend for models with dynamic control flow."
    )
