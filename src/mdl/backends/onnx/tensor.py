"""ONNX lowering of shape, indexing and pooling ops."""
from __future__ import annotations

import numpy as np

from .context import Ctx
from .registry import lowering


@lowering("Split")
def _split(op, ctx: Ctx) -> None:
    sizes = ctx.const_1d(f"{op.name}_sizes", list(op.sizes), np.int64)
    ctx.node("Split", [op.inputs[0], sizes], op.outputs, name=op.name, axis=op.dim)
    return


@lowering("Reshape")
def _reshape(op, ctx: Ctx) -> None:
    shape_vals = [d if isinstance(d, int) else 0 for d in op.shape]
    shape_t = ctx.const_1d(f"{op.name}_shape", shape_vals, np.int64)
    ctx.node("Reshape", [op.inputs[0], shape_t], op.outputs, name=op.name)
    return


@lowering("Transpose")
def _transpose(op, ctx: Ctx) -> None:
    ndim = len(ctx.shapes[op.inputs[0]].shape)
    perm = list(range(ndim))
    perm[op.dim0], perm[op.dim1] = perm[op.dim1], perm[op.dim0]
    ctx.node("Transpose", [op.inputs[0]], op.outputs, name=op.name, perm=perm)
    # Record so GQA can recover the pre-transpose flat tensor
    ctx.pre_transpose[op.outputs[0]] = op.inputs[0]
    return


@lowering("Unbind")
def _unbind(op, ctx: Ctx) -> None:
    # Split along dim into N tensors of size 1, then Squeeze
    n      = len(op.outputs)
    split_sizes = ctx.const_1d(f"{op.name}_sizes", [1] * n, np.int64)
    raw_outs = [ctx.fresh(f"{op.name}_s{i}") for i in range(n)]
    ctx.node("Split", [op.inputs[0], split_sizes], raw_outs, name=f"{op.name}_split", axis=op.dim)
    for raw, out in zip(raw_outs, op.outputs):
        sq_axes = ctx.const_1d(f"{op.name}_sq_axes", [op.dim], np.int64)
        ctx.node("Squeeze", [raw, sq_axes], [out], name=f"{op.name}_sq_{out}")
    return


@lowering("Chunk")
def _chunk(op, ctx: Ctx) -> None:
    n     = op.chunks
    ctx.node("Split", [op.inputs[0]], op.outputs, name=op.name, axis=op.dim, num_outputs=n)
    return


@lowering("CLSPool")
def _cls_pool(op, ctx: Ctx) -> None:
    # x[:, 0, :] — use Gather on axis 1
    idx = ctx.const_scalar(f"{op.name}_idx", 0, np.int64)
    ctx.node("Gather", [op.inputs[0], idx], op.outputs, name=op.name, axis=1)
    return


@lowering("MaskedMean")
def _masked_mean(op, ctx: Ctx) -> None:
    x, mask = op.inputs
    # unsqueeze mask to [..., 1] then mul, sum, div
    mask_u  = ctx.fresh(f"{op.name}_mask_u")
    axes_t  = ctx.const_1d(f"{op.name}_axes", [-1], np.int64)
    ctx.node("Unsqueeze", [mask, axes_t], [mask_u], name=f"{op.name}_unsq")
    weighted = ctx.fresh(f"{op.name}_w")
    ctx.node("Mul", [x, mask_u], [weighted], name=f"{op.name}_mul")
    summed   = ctx.fresh(f"{op.name}_sum")
    sum_ax   = ctx.const_1d(f"{op.name}_sum_ax", [op.seq_dim], np.int64)
    ctx.node("ReduceSum", [weighted, sum_ax], [summed], name=f"{op.name}_sum", keepdims=0)
    cnt      = ctx.fresh(f"{op.name}_cnt")
    ctx.node("ReduceSum", [mask, sum_ax], [cnt], name=f"{op.name}_cnt", keepdims=1)
    ctx.node("Div", [summed, cnt], op.outputs, name=op.name)
    return


@lowering("Gather")
def _gather(op, ctx: Ctx) -> None:
    ctx.node("Gather", op.inputs, op.outputs, name=op.name, axis=op.dim)
    return
