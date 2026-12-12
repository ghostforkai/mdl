"""ONNX lowering of core ops: embeddings, projections, norms, elementwise math."""
from __future__ import annotations

import numpy as np

from .context import Ctx
from .registry import lowering


def _rms_normalize(ctx: Ctx, x: str, eps: float, prefix: str) -> str:
    """x / sqrt(mean(x^2, last dim) + eps); returns the output value name."""
    sq, mean_, add_, root, out = (ctx.fresh(f"{prefix}_{s}") for s in ("sq", "mean", "add", "sqrt", "normed"))
    ctx.node("Mul", [x, x], [sq], name=f"{prefix}_sq")
    ctx.node("ReduceMean", [sq, ctx.const_1d(f"{prefix}_axes", [-1], np.int64)], [mean_],
             name=f"{prefix}_mean", keepdims=1)
    ctx.node("Add", [mean_, ctx.const_scalar(f"{prefix}_eps", eps, np.float32)], [add_], name=f"{prefix}_eps")
    ctx.node("Sqrt", [add_], [root], name=f"{prefix}_sqrt")
    ctx.node("Div", [x, root], [out], name=f"{prefix}_div")
    return out


@lowering("Embedding")
def _embedding(op, ctx: Ctx) -> None:
    w = f"{op.name}.weight"
    ctx.const_tensor(w, np.zeros((op.vocab_size, op.embedding_dim), dtype=np.float32))
    ctx.node("Gather", [w, op.inputs[0]], op.outputs, name=op.name, axis=0)
    return


@lowering("Linear")
def _linear(op, ctx: Ctx) -> None:
    ctx.linear(op.inputs[0], op.outputs[0], op.name, op.in_features, op.out_features, op.bias)
    return


@lowering("RMSNorm")
def _rms_norm(op, ctx: Ctx) -> None:
    # x / sqrt(mean(x^2) + eps) * weight, or * (1 + weight) with unit_offset
    unit_offset = getattr(op, "unit_offset", False)
    normed = _rms_normalize(ctx, op.inputs[0], op.eps, op.name)
    w = f"{op.name}.weight"
    ctx.const_tensor(w, (np.zeros if unit_offset else np.ones)((op.normalized_dim,), dtype=np.float32))
    if unit_offset:
        one = ctx.const_scalar(f"{op.name}_one", 1.0, np.float32)
        w_eff = ctx.fresh(f"{op.name}_w1")
        ctx.node("Add", [w, one], [w_eff], name=f"{op.name}_w1")
        w = w_eff
    ctx.node("Mul", [normed, w], op.outputs, name=op.name)
    return


@lowering("Sigmoid")
def _sigmoid(op, ctx: Ctx) -> None:
    ctx.node("Sigmoid", [op.inputs[0]], op.outputs, name=op.name)
    return


@lowering("L2Norm")
def _l2_norm(op, ctx: Ctx) -> None:
    # x / sqrt(sum(x^2) + eps)
    x = op.inputs[0]
    sq, sum_, add_, root = (ctx.fresh(f"{op.name}_{s}") for s in ("sq", "sum", "add", "sqrt"))
    ctx.node("Mul", [x, x], [sq], name=f"{op.name}_sq")
    ctx.node("ReduceSum", [sq, ctx.const_1d(f"{op.name}_axes", [-1], np.int64)], [sum_],
             name=f"{op.name}_sum", keepdims=1)
    ctx.node("Add", [sum_, ctx.const_scalar(f"{op.name}_eps", op.eps, np.float32)], [add_],
             name=f"{op.name}_eps")
    ctx.node("Sqrt", [add_], [root], name=f"{op.name}_sqrt")
    ctx.node("Div", [x, root], op.outputs, name=op.name)
    return


@lowering("LayerNorm")
def _layer_norm(op, ctx: Ctx) -> None:
    x = op.inputs[0]
    w = f"{op.name}.weight"
    ctx.const_tensor(w, np.ones((op.normalized_dim,), dtype=np.float32))
    b = f"{op.name}.bias" if op.bias else ctx.fresh(f"{op.name}_b_zero")
    ctx.const_tensor(b, np.zeros((op.normalized_dim,), dtype=np.float32))
    ctx.node("LayerNormalization", [x, w, b], op.outputs,
             name=op.name, epsilon=op.eps, axis=-1)
    return


@lowering("Add")
def _add(op, ctx: Ctx) -> None:
    ctx.node("Add", op.inputs, op.outputs, name=op.name)
    return


@lowering("Mul")
def _mul(op, ctx: Ctx) -> None:
    ctx.node("Mul", op.inputs, op.outputs, name=op.name)
    return


@lowering("SiLU")
def _silu(op, ctx: Ctx) -> None:
    ctx.node("Sigmoid", [op.inputs[0]], [ctx.fresh(f"{op.name}_sig")], name=f"{op.name}_sig")
    sig = ctx.nodes[-1].output[0]
    ctx.node("Mul", [op.inputs[0], sig], op.outputs, name=op.name)
    return


@lowering("GELU")
def _gelu(op, ctx: Ctx) -> None:
    ctx.node("Gelu", op.inputs, op.outputs, name=op.name, approximate="tanh" if op.approximate else "none")
    return


@lowering("Softmax")
def _softmax(op, ctx: Ctx) -> None:
    ctx.node("Softmax", op.inputs, op.outputs, name=op.name, axis=op.dim)
    return


@lowering("Dropout")
def _dropout(op, ctx: Ctx) -> None:
    ctx.node("Identity", [op.inputs[0]], op.outputs, name=op.name)
    return


@lowering("GLULinear")
def _glu_linear(op, ctx: Ctx) -> None:
    raw = ctx.fresh(f"{op.name}_raw")
    ctx.linear(op.inputs[0], raw, f"{op.name}_proj",
               op.in_features, op.out_features * 2, op.bias, param_name=op.name)
    a_ = ctx.fresh(f"{op.name}_a")
    b_ = ctx.fresh(f"{op.name}_b_")
    split_half = ctx.const_1d(f"{op.name}_split_sz", [op.out_features, op.out_features], np.int64)
    ctx.node("Split", [raw, split_half], [a_, b_], name=f"{op.name}_split", axis=-1)
    if op.activation == "silu":
        sig_ = ctx.fresh(f"{op.name}_sig")
        ctx.node("Sigmoid", [a_], [sig_], name=f"{op.name}_sig")
        act_ = ctx.fresh(f"{op.name}_act")
        ctx.node("Mul", [a_, sig_], [act_], name=f"{op.name}_silu")
    else:
        act_ = ctx.fresh(f"{op.name}_act")
        ctx.node("Gelu", [a_], [act_], name=f"{op.name}_gelu", domain="com.microsoft")
    ctx.node("Mul", [act_, b_], op.outputs, name=op.name)
    return
