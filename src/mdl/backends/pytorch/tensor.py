"""PyTorch lowering of shape, indexing and pooling ops."""
from __future__ import annotations

import ast

from ._ast import _assign, _attr, _call, _const, _name
from .registry import assign, forward


@forward("Split")
def _split(op, ctx: dict):
    return assign(op, _call(_attr("torch", "split"), _name(op.inputs[0]),
                        ast.List(elts=[_const(n) for n in op.sizes], ctx=ast.Load()),
                        dim=_const(op.dim)))


@forward("Reshape")
def _reshape(op, ctx: dict):
    # A symbolic dim keeps the input's size at the same position (ONNX Reshape's 0).
    dims = [_const(d) if isinstance(d, int) else _call(_attr(op.inputs[0], "size"), _const(i))
            for i, d in enumerate(op.shape)]
    return assign(op, _call(_attr(op.inputs[0], "reshape"), *dims))


@forward("Transpose")
def _transpose(op, ctx: dict):
    return assign(op, _call(_attr(op.inputs[0], "transpose"), _const(op.dim0), _const(op.dim1)))


@forward("Chunk")
def _chunk(op, ctx: dict):
    return assign(op, _call(_attr(op.inputs[0], "chunk"), _const(op.chunks), dim=_const(op.dim)))


@forward("Unbind")
def _unbind(op, ctx: dict):
    return assign(op, _call(_attr(op.inputs[0], "unbind"), dim=_const(op.dim)))


@forward("Gather")
def _gather(op, ctx: dict):
    return assign(op, _call(_attr("torch", "index_select"), _name(op.inputs[0]), _const(op.dim), _name(op.inputs[1])))


@forward("CLSPool")
def _cls_pool(op, ctx: dict):
    return assign(op, ast.Subscript(
        value=_name(op.inputs[0]),
        slice=ast.Tuple(elts=[
            ast.Slice(), _const(0)
        ], ctx=ast.Load()),
        ctx=ast.Load(),
    ))


@forward("MaskedMean")
def _masked_mean(op, ctx: dict):
    x, mask = op.inputs[0], op.inputs[1]
    weighted = f"_{op.name}_w"
    return [
        _assign([weighted], ast.BinOp(
            left=_name(x),
            op=ast.Mult(),
            right=_call(ast.Attribute(value=_name(mask), attr="unsqueeze", ctx=ast.Load()), _const(-1)),
        )),
        _assign(op.outputs, ast.BinOp(
            left=_call(ast.Attribute(value=_name(weighted), attr="sum", ctx=ast.Load()), dim=_const(op.seq_dim)),
            op=ast.Div(),
            right=_call(ast.Attribute(value=_name(mask), attr="sum", ctx=ast.Load()), dim=_const(op.seq_dim), keepdim=_const(True)),
        )),
    ]
