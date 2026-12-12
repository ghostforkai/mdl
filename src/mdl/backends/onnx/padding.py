"""ONNX lowering of padding ops."""
from __future__ import annotations

import numpy as np
from onnx import TensorProto

from .context import Ctx
from .registry import lowering


@lowering("PaddingMask")
def _padding_mask(op, ctx: Ctx) -> None:
    # additive float mask [B, 1, 1, S]: 0 for tokens, float32 min for padding
    # (finite, so a query that can see only padding still gets finite scores)
    m_f, inv, add = (ctx.fresh(f"{op.name}_{s}") for s in ("mf", "inv", "add"))
    ctx.node("Cast", [op.inputs[0]], [m_f], name=f"{op.name}_cast", to=TensorProto.FLOAT)
    ctx.node("Sub", [ctx.const_scalar(f"{op.name}_one", 1.0, np.float32), m_f], [inv], name=f"{op.name}_inv")
    ctx.node("Mul", [inv, ctx.const_scalar(f"{op.name}_min", np.finfo(np.float32).min, np.float32)], [add],
             name=f"{op.name}_scale")
    ctx.node("Unsqueeze", [add, ctx.const_1d(f"{op.name}_axes", [1, 2], np.int64)], op.outputs, name=op.name)
    return


@lowering("MaskPadding")
def _mask_padding(op, ctx: Ctx) -> None:
    m_f, m3 = ctx.fresh(f"{op.name}_mf"), ctx.fresh(f"{op.name}_m3")
    ctx.node("Cast", [op.inputs[1]], [m_f], name=f"{op.name}_cast", to=TensorProto.FLOAT)
    ctx.node("Unsqueeze", [m_f, ctx.const_1d(f"{op.name}_axes", [-1], np.int64)], [m3], name=f"{op.name}_unsq")
    ctx.node("Mul", [op.inputs[0], m3], op.outputs, name=op.name)
    return
