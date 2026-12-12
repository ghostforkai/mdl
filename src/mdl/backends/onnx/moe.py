"""ONNX lowering of mixture of experts: onnxruntime's contrib MoE op."""
from __future__ import annotations

import numpy as np
from onnx import TensorProto

from .context import Ctx
from .registry import lowering


@lowering("SparseMoE")
def _sparse_moe(op, ctx: Ctx) -> None:
    # router MatMul + com.microsoft.MoE (softmax → top-k → renormalise → SwiGLU experts).
    # The CPU kernel wants each expert's gate/up rows interleaved (g0, u0, g1, u1, ...);
    # the weight is kept in the transformers [gate | up] layout and reordered in-graph.
    x = op.inputs[0]
    y, logits = op.outputs
    E, I, H = op.num_experts, op.intermediate_size, op.hidden_size
    router, gate_up, down = (f"{op.name}.{p}" for p in ("router_weight", "gate_up_proj", "down_proj"))
    ctx.const_tensor(router, np.zeros((E, H), dtype=np.float32))
    ctx.const_tensor(gate_up, np.zeros((E, 2 * I, H), dtype=np.float32))
    ctx.const_tensor(down, np.zeros((E, H, I), dtype=np.float32))

    router_t = ctx.fresh(f"{op.name}_router_t")
    ctx.node("Transpose", [router], [router_t], name=f"{op.name}_router_t", perm=[1, 0])
    ctx.node("MatMul", [x, router_t], [logits], name=f"{op.name}_router")

    split4, inter4, fc1 = (ctx.fresh(f"{op.name}_{s}") for s in ("gu4", "gu_il", "fc1"))
    ctx.node("Reshape", [gate_up, ctx.const_1d(f"{op.name}_gu4", [E, 2, I, H], np.int64)], [split4],
             name=f"{op.name}_gu4")
    ctx.node("Transpose", [split4], [inter4], name=f"{op.name}_gu_il", perm=[0, 2, 1, 3])
    ctx.node("Reshape", [inter4, ctx.const_1d(f"{op.name}_fc1_shape", [E, 2 * I, H], np.int64)], [fc1],
             name=f"{op.name}_fc1")

    x2d, logits2d, y2d, x_shape = (ctx.fresh(f"{op.name}_{s}") for s in ("x2d", "logits2d", "y2d", "xshape"))
    ctx.node("Reshape", [x, ctx.const_1d(f"{op.name}_x2d", [-1, H], np.int64)], [x2d], name=f"{op.name}_x2d")
    ctx.node("Reshape", [logits, ctx.const_1d(f"{op.name}_l2d", [-1, E], np.int64)], [logits2d],
             name=f"{op.name}_logits2d")
    ctx.node("MoE", [x2d, logits2d, fc1, "", down], [y2d], name=op.name, domain="com.microsoft",
             k=op.top_k, activation_type="swiglu", swiglu_fusion=1, activation_alpha=1.0,
             activation_beta=0.0, normalize_routing_weights=1)
    ctx.node("Shape", [x], [x_shape], name=f"{op.name}_xshape")
    ctx.node("Reshape", [y2d, x_shape], [y], name=f"{op.name}_out")
    return


@lowering("LoadBalancingLoss")
def _load_balancing_loss(op, ctx: Ctx) -> None:
    E = op.num_experts
    layers = op.inputs[:-1] if op.masked else op.inputs
    flat = []
    for i, l in enumerate(layers):
        f = ctx.fresh(f"{op.name}_l{i}")
        ctx.node("Reshape", [l, ctx.const_1d(f"{op.name}_2d", [-1, E], np.int64)], [f], name=f"{op.name}_l{i}")
        flat.append(f)
    cat, probs, top_v, top_i, onehot = (ctx.fresh(f"{op.name}_{s}") for s in ("cat", "probs", "topv", "topi", "onehot"))
    ctx.node("Concat", flat, [cat], name=f"{op.name}_cat", axis=0)
    ctx.node("Softmax", [cat], [probs], name=f"{op.name}_softmax", axis=-1)
    ctx.node("TopK", [probs, ctx.const_1d(f"{op.name}_k", [op.top_k], np.int64)], [top_v, top_i],
             name=f"{op.name}_topk", axis=-1)
    ctx.node("OneHot", [top_i, ctx.const_1d(f"{op.name}_depth", [E], np.int64),
                        ctx.const_1d(f"{op.name}_onoff", [0.0, 1.0], np.float32)], [onehot],
             name=f"{op.name}_onehot", axis=-1)                       # [N, k, E]
    ax0 = ctx.const_1d(f"{op.name}_ax0", [0], np.int64)
    tokens, prob_e = ctx.fresh(f"{op.name}_tokens"), ctx.fresh(f"{op.name}_prob_e")
    if op.masked:
        m_flat, m_f, m_rep, m3, m2, total = (ctx.fresh(f"{op.name}_{s}") for s in ("mflat", "mf", "mrep", "m3", "m2", "total"))
        ctx.node("Reshape", [op.inputs[-1], ctx.const_1d(f"{op.name}_mflat", [-1], np.int64)], [m_flat], name=f"{op.name}_mflat")
        ctx.node("Cast", [m_flat], [m_f], name=f"{op.name}_mf", to=TensorProto.FLOAT)
        ctx.node("Tile", [m_f, ctx.const_1d(f"{op.name}_reps", [len(layers)], np.int64)], [m_rep], name=f"{op.name}_mrep")
        ctx.node("Unsqueeze", [m_rep, ctx.const_1d(f"{op.name}_ax12", [1, 2], np.int64)], [m3], name=f"{op.name}_m3")
        ctx.node("Unsqueeze", [m_rep, ctx.const_1d(f"{op.name}_ax1", [1], np.int64)], [m2], name=f"{op.name}_m2")
        ctx.node("ReduceSum", [m_rep], [total], name=f"{op.name}_total", keepdims=0)
        w_oh, w_p, s_oh, s_p = (ctx.fresh(f"{op.name}_{s}") for s in ("woh", "wp", "soh", "sp"))
        ctx.node("Mul", [onehot, m3], [w_oh], name=f"{op.name}_woh")
        ctx.node("Mul", [probs, m2], [w_p], name=f"{op.name}_wp")
        ctx.node("ReduceSum", [w_oh, ax0], [s_oh], name=f"{op.name}_soh", keepdims=0)
        ctx.node("ReduceSum", [w_p, ax0], [s_p], name=f"{op.name}_sp", keepdims=0)
        ctx.node("Div", [s_oh, total], [tokens], name=f"{op.name}_tokens")
        ctx.node("Div", [s_p, total], [prob_e], name=f"{op.name}_prob_e")
    else:
        ctx.node("ReduceMean", [onehot, ax0], [tokens], name=f"{op.name}_tokens", keepdims=0)   # [k, E]
        ctx.node("ReduceMean", [probs, ax0], [prob_e], name=f"{op.name}_prob_e", keepdims=0)    # [E]
    prod, total_sum = ctx.fresh(f"{op.name}_prod"), ctx.fresh(f"{op.name}_sum")
    ctx.node("Mul", [tokens, prob_e], [prod], name=f"{op.name}_prod")
    ctx.node("ReduceSum", [prod], [total_sum], name=f"{op.name}_sum", keepdims=0)
    ctx.node("Mul", [total_sum, ctx.const_scalar(f"{op.name}_E", float(E), np.float32)], op.outputs, name=op.name)
    return
