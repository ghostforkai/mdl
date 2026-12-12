"""PyTorch lowering of loss ops."""
from __future__ import annotations


from ._ast import _attr, _call, _const, _name
from .registry import assign, forward


@forward("CrossEntropyLoss")
def _cross_entropy_loss(op, ctx: dict):
    return assign(op, _call(
        _attr("F", "cross_entropy"),
        _name(op.inputs[0]), _name(op.inputs[1]),
        ignore_index=_const(op.ignore_index),
    ))


@forward("MSELoss")
def _mse_loss(op, ctx: dict):
    return assign(op, _call(_attr("F", "mse_loss"), _name(op.inputs[0]), _name(op.inputs[1])))


@forward("BCEWithLogitsLoss")
def _bce_with_logits_loss(op, ctx: dict):
    return assign(op, _call(_attr("F", "binary_cross_entropy_with_logits"),
                        _name(op.inputs[0]), _name(op.inputs[1])))
