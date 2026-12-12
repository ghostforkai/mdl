"""ONNX lowering of Gated DeltaNet: the standard LinearAttention op (opset 27)."""
from __future__ import annotations

import numpy as np

from .context import Ctx
from .registry import lowering
from .core import _rms_normalize


@lowering("CausalConv1d")
def _causal_conv1d(op, ctx: Ctx) -> None:
    # [B, S, C] → [B, C, S] → depthwise Conv, left-padded by k-1 → [B, S, C]
    w = f"{op.name}.weight"
    ctx.const_tensor(w, np.zeros((op.channels, 1, op.kernel_size), dtype=np.float32))
    x_t, conv = ctx.fresh(f"{op.name}_in_t"), ctx.fresh(f"{op.name}_conv")
    ctx.node("Transpose", [op.inputs[0]], [x_t], name=f"{op.name}_in_t", perm=[0, 2, 1])
    ctx.node("Conv", [x_t, w], [conv], name=f"{op.name}_conv",
             group=op.channels, kernel_shape=[op.kernel_size], pads=[op.kernel_size - 1, 0])
    ctx.node("Transpose", [conv], op.outputs, name=op.name, perm=[0, 2, 1])
    return


@lowering("DeltaGates")
def _delta_gates(op, ctx: Ctx) -> None:
    # g = -exp(A_log) * softplus(a + dt_bias); beta = sigmoid(b)
    a, b = op.inputs
    g_out, beta_out = op.outputs
    a_log, dt_bias = f"{op.name}.A_log", f"{op.name}.dt_bias"
    ctx.const_tensor(a_log, np.zeros((op.num_heads,), dtype=np.float32))
    ctx.const_tensor(dt_bias, np.ones((op.num_heads,), dtype=np.float32))
    shifted, soft, rate, neg_rate = (ctx.fresh(f"{op.name}_{s}") for s in ("shift", "softplus", "rate", "neg"))
    ctx.node("Add", [a, dt_bias], [shifted], name=f"{op.name}_shift")
    ctx.node("Softplus", [shifted], [soft], name=f"{op.name}_softplus")
    ctx.node("Exp", [a_log], [rate], name=f"{op.name}_rate")
    ctx.node("Neg", [rate], [neg_rate], name=f"{op.name}_neg")
    ctx.node("Mul", [neg_rate, soft], [g_out], name=f"{op.name}_g")
    ctx.node("Sigmoid", [b], [beta_out], name=f"{op.name}_beta")
    return


@lowering("GatedDeltaRule")
def _gated_delta_rule(op, ctx: Ctx) -> None:
    # ONNX LinearAttention (opset 27), update_rule="gated_delta", on [B, S, H*D] tensors.
    # Opset 27 wants q/k with as many heads as v, so each q/k head is repeated
    # num_v_heads / num_k_heads times (opset 29 adds v_num_heads for this).
    q, k, v, g, beta = op.inputs
    r = op.num_v_heads // op.num_k_heads

    def flat_heads(x: str, tag: str, repeat: int) -> str:
        if repeat > 1:
            # [B, S, Hk, D] → [B, S, Hk, 1, D] → [B, S, Hk, r, D]
            unsq, exp_ = ctx.fresh(f"{op.name}_{tag}_unsq"), ctx.fresh(f"{op.name}_{tag}_rep")
            ctx.node("Unsqueeze", [x, ctx.const_1d(f"{op.name}_ax3", [3], np.int64)], [unsq],
                     name=f"{op.name}_{tag}_unsq")
            ctx.node("Expand", [unsq, ctx.const_1d(f"{op.name}_rep", [1, 1, 1, repeat, 1], np.int64)],
                     [exp_], name=f"{op.name}_{tag}_rep")
            x = exp_
        flat = ctx.fresh(f"{op.name}_{tag}_flat")
        ctx.node("Reshape", [x, ctx.const_1d(f"{op.name}_flat", [0, 0, -1], np.int64)], [flat],
                 name=f"{op.name}_{tag}_flat")
        return flat

    q3, k3, v3 = flat_heads(q, "q", r), flat_heads(k, "k", r), flat_heads(v, "v", 1)
    out3, state = ctx.fresh(f"{op.name}_out"), ctx.fresh(f"{op.name}_state")
    ctx.node("LinearAttention", [q3, k3, v3, "", g, beta], [out3, state], name=op.name,
             update_rule="gated_delta", q_num_heads=op.num_v_heads, kv_num_heads=op.num_v_heads,
             scale=float(op.k_head_dim ** -0.5))
    ctx.node("Reshape", [out3, ctx.const_1d(f"{op.name}_heads", [0, 0, op.num_v_heads, op.v_head_dim], np.int64)],
             op.outputs, name=f"{op.name}_heads")
    return


@lowering("GatedRMSNorm")
def _gated_rms_norm(op, ctx: Ctx) -> None:
    # rmsnorm(x) * weight * silu(z)
    x, z = op.inputs
    w = f"{op.name}.weight"
    ctx.const_tensor(w, np.ones((op.normalized_dim,), dtype=np.float32))
    normed = _rms_normalize(ctx, x, op.eps, op.name)
    scaled, z_sig, z_act = (ctx.fresh(f"{op.name}_{s}") for s in ("scaled", "zsig", "zact"))
    ctx.node("Mul", [normed, w], [scaled], name=f"{op.name}_scaled")
    ctx.node("Sigmoid", [z], [z_sig], name=f"{op.name}_zsig")
    ctx.node("Mul", [z, z_sig], [z_act], name=f"{op.name}_zact")
    ctx.node("Mul", [scaled, z_act], op.outputs, name=op.name)
    return
