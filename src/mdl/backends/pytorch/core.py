"""PyTorch lowering of core ops: embeddings, projections, norms, elementwise math."""
from __future__ import annotations

import ast

from ._ast import _assign, _attr, _bool, _call, _const, _name, _self_assign, _self_attr
from .registry import assign, forward, module_init, _nn


@module_init("Embedding")
def _embedding_init(op):
    return _self_assign(op.name, _nn("Embedding",
        _const(op.vocab_size), _const(op.embedding_dim),
        **({} if op.padding_idx is None else {"padding_idx": _const(op.padding_idx)}),
    ))


@module_init("Linear")
def _linear_init(op):
    return _self_assign(op.name, _nn("Linear",
        _const(op.in_features), _const(op.out_features),
        bias=_bool(op.bias),
    ))


@module_init("LayerNorm")
def _layer_norm_init(op):
    return _self_assign(op.name, _nn("LayerNorm",
        _const(op.normalized_dim),
        eps=_const(op.eps),
        elementwise_affine=_bool(True),
        bias=_bool(op.bias),
    ))


@module_init("RMSNorm")
def _rms_norm_init(op):
    if getattr(op, "unit_offset", False):
        return _self_assign(op.name, _call(
            _name("_RMSNormUnitOffset"), _const(op.normalized_dim), eps=_const(op.eps)))
    return _self_assign(op.name, _call(
        _attr("nn", "RMSNorm"),
        _const(op.normalized_dim),
        eps=_const(op.eps),
    ))


@module_init("GLULinear")
def _glu_linear_init(op):
    # up-proj: Linear(in, out*2) — chunk+act handled in forward
    return _self_assign(op.name, _nn("Linear",
        _const(op.in_features),
        _const(op.out_features * 2),
        bias=_bool(op.bias),
    ))


@forward("Embedding", "Linear", "LayerNorm", "RMSNorm")
def _call_module(op, ctx: dict):
    return assign(op, _call(_self_attr(op.name), _name(op.inputs[0])))


@forward("GLULinear")
def _glu_linear(op, ctx: dict):
    raw  = f"_{op.name}_raw"
    gate = f"_{op.name}_gate"
    inp  = f"_{op.name}_inp"
    act  = "F.gelu" if op.activation == "gelu" else "F.silu"
    return [
        _assign([raw],  _call(_self_attr(op.name), _name(op.inputs[0]))),
        _assign([inp, gate], _call(_attr(raw, "chunk"), _const(2), dim=_const(-1))),
        _assign(op.outputs, ast.BinOp(
            left=_call(_name(act.replace(".", "_")), _name(inp)),
            op=ast.Mult(),
            right=_name(gate),
        )),
    ]


@forward("Add")
def _add(op, ctx: dict):
    return assign(op, ast.BinOp(left=_name(op.inputs[0]), op=ast.Add(), right=_name(op.inputs[1])))


@forward("Mul")
def _mul(op, ctx: dict):
    return assign(op, ast.BinOp(left=_name(op.inputs[0]), op=ast.Mult(), right=_name(op.inputs[1])))


@forward("GELU")
def _gelu(op, ctx: dict):
    kw = {"approximate": _const("tanh")} if op.approximate else {}
    return assign(op, _call(_name("F_gelu"), _name(op.inputs[0]), **kw))


@forward("SiLU")
def _silu(op, ctx: dict):
    return assign(op, _call(_name("F_silu"), _name(op.inputs[0])))


@forward("Softmax")
def _softmax(op, ctx: dict):
    return assign(op, _call(_name("F_softmax"), _name(op.inputs[0]), dim=_const(op.dim)))


@forward("Sigmoid")
def _sigmoid(op, ctx: dict):
    return assign(op, _call(_attr("torch", "sigmoid"), _name(op.inputs[0])))


@forward("L2Norm")
def _l2_norm(op, ctx: dict):
    return assign(op, _call(_name("_l2norm"), _name(op.inputs[0]), eps=_const(op.eps)))


@forward("Dropout")
def _dropout(op, ctx: dict):
    return assign(op, _call(_attr("F", "dropout"), _name(op.inputs[0]),
                        p=_const(op.p), training=_attr("self", "training")))
