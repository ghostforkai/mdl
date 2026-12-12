"""
ONNX backend — emits a self-contained ONNX ModelProto from an mdl IR graph.

Stateless export (no KV cache), opset 27. Attention uses onnxruntime's fused
com.microsoft kernels (GroupQueryAttention, MultiHeadAttention, RotaryEmbedding)
where they apply, and the standard RotaryEmbedding / Attention ops otherwise.
Gated DeltaNet layers use the standard LinearAttention op.

Usage:
    from mdl.backends.onnx import emit
    model_proto = emit(graph, input_shapes)
    onnx.save(model_proto, "model.onnx")
"""
from __future__ import annotations
from typing import Optional
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
from ..ir.graph import Graph
from ..ir.types import TensorType, DType
from ..ir import ops as O

# Opset 27 is the first with LinearAttention (Gated DeltaNet); 23 added the
# standard RotaryEmbedding and Attention ops.
OPSET = 27

# ---------------------------------------------------------------------------
# dtype helpers
# ---------------------------------------------------------------------------

_DTYPE_TO_TP = {
    DType.F32:  TensorProto.FLOAT,
    DType.F16:  TensorProto.FLOAT16,
    DType.BF16: TensorProto.BFLOAT16,
    DType.I32:  TensorProto.INT32,
    DType.I64:  TensorProto.INT64,
    DType.BOOL: TensorProto.BOOL,
}

_NP_DTYPE = {
    DType.F32:  np.float32,
    DType.F16:  np.float16,
    DType.I32:  np.int32,
    DType.I64:  np.int64,
    DType.BOOL: bool,
}


def _tp(dtype: DType) -> int:
    return _DTYPE_TO_TP[dtype]


def _shape(t: TensorType) -> list:
    return list(t.shape)


# ---------------------------------------------------------------------------
# Emitter state
# ---------------------------------------------------------------------------

class _Ctx:
    """Mutable state threaded through the emitter."""

    def __init__(self, shapes: dict[str, TensorType]):
        self.shapes        = shapes          # value name → TensorType
        self.nodes:   list = []
        self.inits:   list = []              # initializers (weight tensors)
        self._counter: dict[str, int] = {}
        # Maps transposed value name → its pre-transpose source name.
        # Used by GQA to recover flat [B, S, n*D] Q/K/V without emitting
        # the transpose nodes that GQA doesn't need.
        self.pre_transpose: dict[str, str] = {}
        # Maps RoPEEmbedding op name → (cos_cache_init, sin_cache_init).
        # cos/sin caches are [max_seq, head_dim/2] float32 initializers.
        self.rope_caches: dict[str, tuple[str, str]] = {}
        # Maps ApplyRoPE output names back to their pre-rope inputs (q, k).
        # GQA reads these to get the pre-rope flat tensors.
        self.pre_rope: dict[str, str] = {}
        # Deduplication registry for rope caches: (theta, head_dim, max_seq) → (cos_name, sin_name)
        self._rope_cache_registry: dict[tuple, tuple[str, str]] = {}
        # Set of ApplyRoPE output value names that feed into a GQAAttention op.
        # When an ApplyRoPE output is in this set it becomes a no-op (RoPE is
        # fused into GroupQueryAttention). Otherwise RotaryEmbedding handles it.
        self.gqa_rope_outputs: set[str] = set()
        # Maps ApplyRoPE output name → (cos_cache, sin_cache, num_heads, head_dim)
        # so FullAttention/SlidingWindowAttention can emit com.microsoft.RotaryEmbedding.
        self.mha_rope_info: dict[str, tuple] = {}
        # GQAAttention ops that the contrib GroupQueryAttention kernel can't take
        # (partial rotary it doesn't support): they lower to the standard
        # RotaryEmbedding + Attention ops instead, on [B, H, S, D] tensors.
        self.std_attention: set[str] = set()
        self.std_rope_outputs: set[str] = set()
        # values produced by CausalMask ops
        self.causal_masks: set[str] = set()
        # cos/sin outputs of per-token RoPE tables (MRoPE, vision RoPE) → their
        # half-width tables [B, S, R/2] and rotated width R, for RotaryEmbedding
        self.rope_tables: dict[str, tuple[str, str, int]] = {}

    def fresh(self, prefix: str) -> str:
        n = self._counter.get(prefix, 0)
        self._counter[prefix] = n + 1
        return f"_{prefix}_{n}"

    def dtype_of(self, name: str) -> DType:
        return self.shapes[name].dtype

    def shape_of(self, name: str) -> list:
        return list(self.shapes[name].shape)

    def tp_of(self, name: str) -> int:
        return _tp(self.dtype_of(name))

    def node(self, op: str, inputs: list[str], outputs: list[str],
             name: str = "", **attrs) -> onnx.NodeProto:
        n = helper.make_node(op, inputs=inputs, outputs=outputs,
                             name=name, **attrs)
        self.nodes.append(n)
        return n

    def const_tensor(self, name: str, arr: np.ndarray) -> str:
        init = numpy_helper.from_array(arr, name=name)
        self.inits.append(init)
        return name

    def const_scalar(self, prefix: str, value, dtype: np.dtype) -> str:
        name = self.fresh(prefix)
        arr  = np.array(value, dtype=dtype)
        return self.const_tensor(name, arr)

    def const_1d(self, prefix: str, values, dtype: np.dtype) -> str:
        name = self.fresh(prefix)
        arr  = np.array(values, dtype=dtype)
        return self.const_tensor(name, arr)

    def linear(self, x: str, out_name: str, op_name: str,
               in_features: int, out_features: int, bias: bool,
               param_name: Optional[str] = None) -> None:
        """Emit a Linear projection using MatMul + optional Add.
        Works for any input rank (2D, 3D, ...).
        Weight initializer is named {param_name or op_name}.weight (matching PyTorch state_dict).
        """
        param_name = param_name or op_name
        w  = f"{param_name}.weight"
        wt = self.fresh(f"{op_name}_wt")
        self.const_tensor(w, np.zeros((out_features, in_features), dtype=np.float32))
        self.node("Transpose", [w], [wt], name=f"{op_name}_wt", perm=[1, 0])
        if bias:
            mm = self.fresh(f"{op_name}_mm")
            b  = f"{param_name}.bias"
            self.const_tensor(b, np.zeros((out_features,), dtype=np.float32))
            self.node("MatMul", [x, wt], [mm], name=f"{op_name}_mm")
            self.node("Add",    [mm, b], [out_name], name=op_name)
        else:
            self.node("MatMul", [x, wt], [out_name], name=op_name)


# ---------------------------------------------------------------------------
# Per-op ONNX lowering
# ---------------------------------------------------------------------------

def _rms_normalize(ctx: _Ctx, x: str, eps: float, prefix: str) -> str:
    """x / sqrt(mean(x^2, last dim) + eps); returns the output value name."""
    sq, mean_, add_, root, out = (ctx.fresh(f"{prefix}_{s}") for s in ("sq", "mean", "add", "sqrt", "normed"))
    ctx.node("Mul", [x, x], [sq], name=f"{prefix}_sq")
    ctx.node("ReduceMean", [sq, ctx.const_1d(f"{prefix}_axes", [-1], np.int64)], [mean_],
             name=f"{prefix}_mean", keepdims=1)
    ctx.node("Add", [mean_, ctx.const_scalar(f"{prefix}_eps", eps, np.float32)], [add_], name=f"{prefix}_eps")
    ctx.node("Sqrt", [add_], [root], name=f"{prefix}_sqrt")
    ctx.node("Div", [x, root], [out], name=f"{prefix}_div")
    return out


def _lower_op(op, ctx: _Ctx) -> None:
    t    = type(op).__name__
    ins  = op.inputs
    outs = op.outputs

    # --- Embedding ---
    if t == "Embedding":
        w = f"{op.name}.weight"
        ctx.const_tensor(w, np.zeros((op.vocab_size, op.embedding_dim), dtype=np.float32))
        ctx.node("Gather", [w, ins[0]], outs, name=op.name, axis=0)
        return

    # --- Linear ---
    if t == "Linear":
        ctx.linear(ins[0], outs[0], op.name, op.in_features, op.out_features, op.bias)
        return

    # --- RMSNorm ---
    if t == "RMSNorm":
        # x / sqrt(mean(x^2) + eps) * weight, or * (1 + weight) with unit_offset
        unit_offset = getattr(op, "unit_offset", False)
        normed = _rms_normalize(ctx, ins[0], op.eps, op.name)
        w = f"{op.name}.weight"
        ctx.const_tensor(w, (np.zeros if unit_offset else np.ones)((op.normalized_dim,), dtype=np.float32))
        if unit_offset:
            one = ctx.const_scalar(f"{op.name}_one", 1.0, np.float32)
            w_eff = ctx.fresh(f"{op.name}_w1")
            ctx.node("Add", [w, one], [w_eff], name=f"{op.name}_w1")
            w = w_eff
        ctx.node("Mul", [normed, w], outs, name=op.name)
        return

    if t == "Sigmoid":
        ctx.node("Sigmoid", [ins[0]], outs, name=op.name)
        return

    if t == "L2Norm":
        # x / sqrt(sum(x^2) + eps)
        x = ins[0]
        sq, sum_, add_, root = (ctx.fresh(f"{op.name}_{s}") for s in ("sq", "sum", "add", "sqrt"))
        ctx.node("Mul", [x, x], [sq], name=f"{op.name}_sq")
        ctx.node("ReduceSum", [sq, ctx.const_1d(f"{op.name}_axes", [-1], np.int64)], [sum_],
                 name=f"{op.name}_sum", keepdims=1)
        ctx.node("Add", [sum_, ctx.const_scalar(f"{op.name}_eps", op.eps, np.float32)], [add_],
                 name=f"{op.name}_eps")
        ctx.node("Sqrt", [add_], [root], name=f"{op.name}_sqrt")
        ctx.node("Div", [x, root], outs, name=op.name)
        return

    if t == "Split":
        sizes = ctx.const_1d(f"{op.name}_sizes", list(op.sizes), np.int64)
        ctx.node("Split", [ins[0], sizes], outs, name=op.name, axis=op.dim)
        return

    # --- Linear attention (Gated DeltaNet) ---
    if t == "CausalConv1d":
        # [B, S, C] → [B, C, S] → depthwise Conv, left-padded by k-1 → [B, S, C]
        w = f"{op.name}.weight"
        ctx.const_tensor(w, np.zeros((op.channels, 1, op.kernel_size), dtype=np.float32))
        x_t, conv = ctx.fresh(f"{op.name}_in_t"), ctx.fresh(f"{op.name}_conv")
        ctx.node("Transpose", [ins[0]], [x_t], name=f"{op.name}_in_t", perm=[0, 2, 1])
        ctx.node("Conv", [x_t, w], [conv], name=f"{op.name}_conv",
                 group=op.channels, kernel_shape=[op.kernel_size], pads=[op.kernel_size - 1, 0])
        ctx.node("Transpose", [conv], outs, name=op.name, perm=[0, 2, 1])
        return

    if t == "DeltaGates":
        # g = -exp(A_log) * softplus(a + dt_bias); beta = sigmoid(b)
        a, b = ins
        g_out, beta_out = outs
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

    if t == "GatedDeltaRule":
        # ONNX LinearAttention (opset 27), update_rule="gated_delta", on [B, S, H*D] tensors.
        # Opset 27 wants q/k with as many heads as v, so each q/k head is repeated
        # num_v_heads / num_k_heads times (opset 29 adds v_num_heads for this).
        q, k, v, g, beta = ins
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
                 outs, name=f"{op.name}_heads")
        return

    # --- Mixture of experts ---
    if t == "SparseMoE":
        # router MatMul + com.microsoft.MoE (softmax → top-k → renormalise → SwiGLU experts).
        # The CPU kernel wants each expert's gate/up rows interleaved (g0, u0, g1, u1, ...);
        # the weight is kept in the transformers [gate | up] layout and reordered in-graph.
        x = ins[0]
        y, logits = outs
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

    if t == "LoadBalancingLoss":
        E = op.num_experts
        layers = ins[:-1] if op.masked else ins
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
            ctx.node("Reshape", [ins[-1], ctx.const_1d(f"{op.name}_mflat", [-1], np.int64)], [m_flat], name=f"{op.name}_mflat")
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
        ctx.node("Mul", [total_sum, ctx.const_scalar(f"{op.name}_E", float(E), np.float32)], outs, name=op.name)
        return

    # --- Vision / multimodal ---
    if t == "PatchEmbed":
        # the Conv3d (stride == kernel) is a MatMul with the kernel flattened
        w, b = f"{op.name}.weight", f"{op.name}.bias"
        ctx.const_tensor(w, np.zeros((op.embed_dim, op.in_channels, op.temporal_patch_size,
                                      op.patch_size, op.patch_size), dtype=np.float32))
        ctx.const_tensor(b, np.zeros((op.embed_dim,), dtype=np.float32))
        w2, wt, mm = (ctx.fresh(f"{op.name}_{s}") for s in ("w2d", "wt", "mm"))
        ctx.node("Reshape", [w, ctx.const_1d(f"{op.name}_w2d", [op.embed_dim, op.patch_dim], np.int64)], [w2],
                 name=f"{op.name}_w2d")
        ctx.node("Transpose", [w2], [wt], name=f"{op.name}_wt", perm=[1, 0])
        ctx.node("MatMul", [ins[0], wt], [mm], name=f"{op.name}_mm")
        ctx.node("Add", [mm, b], outs, name=op.name)
        return

    if t == "WeightedEmbedding":
        idx, wts = ins
        table = f"{op.name}.weight"
        ctx.const_tensor(table, np.zeros((op.num_embeddings, op.embedding_dim), dtype=np.float32))
        rows, w3, prod = (ctx.fresh(f"{op.name}_{s}") for s in ("rows", "w3", "prod"))
        ctx.node("Gather", [table, idx], [rows], name=f"{op.name}_gather", axis=0)          # [K, N, E]
        ctx.node("Unsqueeze", [wts, ctx.const_1d(f"{op.name}_ax", [-1], np.int64)], [w3], name=f"{op.name}_w3")
        ctx.node("Mul", [rows, w3], [prod], name=f"{op.name}_mul")
        ctx.node("ReduceSum", [prod, ctx.const_1d(f"{op.name}_ax0", [0], np.int64)], outs,
                 name=op.name, keepdims=0)
        return

    if t == "SegmentMask":
        rows, cols, eq = (ctx.fresh(f"{op.name}_{s}") for s in ("rows", "cols", "eq"))
        ctx.node("Unsqueeze", [ins[0], ctx.const_1d(f"{op.name}_ax1", [1], np.int64)], [rows], name=f"{op.name}_rows")
        ctx.node("Unsqueeze", [ins[0], ctx.const_1d(f"{op.name}_ax0", [0], np.int64)], [cols], name=f"{op.name}_cols")
        ctx.node("Equal", [rows, cols], [eq], name=f"{op.name}_eq")
        ctx.node("Unsqueeze", [eq, ctx.const_1d(f"{op.name}_ax01", [0, 1], np.int64)], outs, name=op.name)
        return

    if t == "ScatterEmbeddings":
        # positions of the placeholder tokens, row-major (as masked_scatter fills them)
        x, ids, feats = ins
        nz, idx = ctx.fresh(f"{op.name}_nz"), ctx.fresh(f"{op.name}_idx")
        eq = None
        for i, token_id in enumerate(op.token_ids):
            tok = ctx.const_scalar(f"{op.name}_tok", token_id, _NP_DTYPE[ctx.dtype_of(ids)])
            hit = ctx.fresh(f"{op.name}_eq{i}")
            ctx.node("Equal", [ids, tok], [hit], name=f"{op.name}_eq{i}")
            if eq is not None:
                either = ctx.fresh(f"{op.name}_or{i}")
                ctx.node("Or", [eq, hit], [either], name=f"{op.name}_or{i}")
                hit = either
            eq = hit
        ctx.node("NonZero", [eq], [nz], name=f"{op.name}_nz")                             # [2, M]
        ctx.node("Transpose", [nz], [idx], name=f"{op.name}_idx", perm=[1, 0])            # [M, 2]
        ctx.node("ScatterND", [x, idx, feats], outs, name=op.name)
        return

    if t in ("MRoPEEmbedding", "VisionRoPEEmbedding"):
        # angle tables [B, S, R/2], from static per-frequency (axis, inv_freq) choices
        R = op.head_dim
        half = R // 2
        pos_f, ang = ctx.fresh(f"{op.name}_pos"), ctx.fresh(f"{op.name}_ang")
        ctx.node("Cast", [ins[0]], [pos_f], name=f"{op.name}_cast", to=TensorProto.FLOAT)
        if t == "MRoPEEmbedding":
            freq = 1.0 / (op.rope_theta ** (np.arange(half, dtype=np.float32) / half))
            axis = np.zeros(half, dtype=np.int64)
            for a in (1, 2):
                axis[a:3 * op.mrope_section[a]:3] = a
            sel, sel_t = ctx.fresh(f"{op.name}_sel"), ctx.fresh(f"{op.name}_sel_t")
            ctx.node("Gather", [pos_f, ctx.const_1d(f"{op.name}_axis", axis, np.int64)], [sel],
                     name=f"{op.name}_sel", axis=0)                                         # [half, B, S]
            ctx.node("Transpose", [sel], [sel_t], name=f"{op.name}_sel_t", perm=[1, 2, 0])  # [B, S, half]
            ctx.node("Mul", [sel_t, ctx.const_1d(f"{op.name}_freq", freq, np.float32)], [ang], name=f"{op.name}_ang")
        else:
            quarter = R // 4
            freq = 1.0 / (op.rope_theta ** (np.arange(0, half, 2, dtype=np.float32) / half))   # [quarter]
            p3, a3, a2 = (ctx.fresh(f"{op.name}_{s}") for s in ("p3", "a3", "a2"))
            ctx.node("Unsqueeze", [pos_f, ctx.const_1d(f"{op.name}_ax", [-1], np.int64)], [p3], name=f"{op.name}_p3")
            ctx.node("Mul", [p3, ctx.const_1d(f"{op.name}_freq", freq, np.float32)], [a3], name=f"{op.name}_a3")  # [N, 2, q]
            ctx.node("Reshape", [a3, ctx.const_1d(f"{op.name}_flat", [0, 2 * quarter], np.int64)], [a2],
                     name=f"{op.name}_a2")
            ctx.node("Unsqueeze", [a2, ctx.const_1d(f"{op.name}_ax0", [0], np.int64)], [ang], name=f"{op.name}_ang")
        cos_h, sin_h = ctx.fresh(f"{op.name}_cos_half"), ctx.fresh(f"{op.name}_sin_half")
        ctx.node("Cos", [ang], [cos_h], name=f"{op.name}_cos_half")
        ctx.node("Sin", [ang], [sin_h], name=f"{op.name}_sin_half")
        cos_out, sin_out = outs
        ctx.node("Concat", [cos_h, cos_h], [cos_out], name=f"{op.name}_cos", axis=-1)
        ctx.node("Concat", [sin_h, sin_h], [sin_out], name=f"{op.name}_sin", axis=-1)
        ctx.rope_tables[cos_out] = (cos_h, sin_h, R)
        return

    # --- Padding ---
    if t == "PaddingMask":
        # additive float mask [B, 1, 1, S]: 0 for tokens, float32 min for padding
        # (finite, so a query that can see only padding still gets finite scores)
        m_f, inv, add = (ctx.fresh(f"{op.name}_{s}") for s in ("mf", "inv", "add"))
        ctx.node("Cast", [ins[0]], [m_f], name=f"{op.name}_cast", to=TensorProto.FLOAT)
        ctx.node("Sub", [ctx.const_scalar(f"{op.name}_one", 1.0, np.float32), m_f], [inv], name=f"{op.name}_inv")
        ctx.node("Mul", [inv, ctx.const_scalar(f"{op.name}_min", np.finfo(np.float32).min, np.float32)], [add],
                 name=f"{op.name}_scale")
        ctx.node("Unsqueeze", [add, ctx.const_1d(f"{op.name}_axes", [1, 2], np.int64)], outs, name=op.name)
        return

    if t == "MaskPadding":
        m_f, m3 = ctx.fresh(f"{op.name}_mf"), ctx.fresh(f"{op.name}_m3")
        ctx.node("Cast", [ins[1]], [m_f], name=f"{op.name}_cast", to=TensorProto.FLOAT)
        ctx.node("Unsqueeze", [m_f, ctx.const_1d(f"{op.name}_axes", [-1], np.int64)], [m3], name=f"{op.name}_unsq")
        ctx.node("Mul", [ins[0], m3], outs, name=op.name)
        return

    if t == "GatedRMSNorm":
        # rmsnorm(x) * weight * silu(z)
        x, z = ins
        w = f"{op.name}.weight"
        ctx.const_tensor(w, np.ones((op.normalized_dim,), dtype=np.float32))
        normed = _rms_normalize(ctx, x, op.eps, op.name)
        scaled, z_sig, z_act = (ctx.fresh(f"{op.name}_{s}") for s in ("scaled", "zsig", "zact"))
        ctx.node("Mul", [normed, w], [scaled], name=f"{op.name}_scaled")
        ctx.node("Sigmoid", [z], [z_sig], name=f"{op.name}_zsig")
        ctx.node("Mul", [z, z_sig], [z_act], name=f"{op.name}_zact")
        ctx.node("Mul", [scaled, z_act], outs, name=op.name)
        return

    # --- LayerNorm ---
    if t == "LayerNorm":
        x = ins[0]
        w = f"{op.name}.weight"
        ctx.const_tensor(w, np.ones((op.normalized_dim,), dtype=np.float32))
        b = f"{op.name}.bias" if op.bias else ctx.fresh(f"{op.name}_b_zero")
        ctx.const_tensor(b, np.zeros((op.normalized_dim,), dtype=np.float32))
        ctx.node("LayerNormalization", [x, w, b], outs,
                 name=op.name, epsilon=op.eps, axis=-1)
        return

    # --- Add / Mul ---
    if t == "Add":
        ctx.node("Add", ins, outs, name=op.name)
        return

    if t == "Mul":
        ctx.node("Mul", ins, outs, name=op.name)
        return

    # --- Activations ---
    if t == "SiLU":
        ctx.node("Sigmoid", [ins[0]], [ctx.fresh(f"{op.name}_sig")], name=f"{op.name}_sig")
        sig = ctx.nodes[-1].output[0]
        ctx.node("Mul", [ins[0], sig], outs, name=op.name)
        return

    if t == "GELU":
        ctx.node("Gelu", ins, outs, name=op.name, approximate="tanh" if op.approximate else "none")
        return

    if t == "Softmax":
        ctx.node("Softmax", ins, outs, name=op.name, axis=op.dim)
        return

    # --- Dropout (identity at inference) ---
    if t == "Dropout":
        ctx.node("Identity", [ins[0]], outs, name=op.name)
        return

    # --- Shape ops ---
    if t == "Reshape":
        shape_vals = [d if isinstance(d, int) else 0 for d in op.shape]
        shape_t = ctx.const_1d(f"{op.name}_shape", shape_vals, np.int64)
        ctx.node("Reshape", [ins[0], shape_t], outs, name=op.name)
        return

    if t == "Transpose":
        ndim = len(ctx.shapes[ins[0]].shape)
        perm = list(range(ndim))
        perm[op.dim0], perm[op.dim1] = perm[op.dim1], perm[op.dim0]
        ctx.node("Transpose", [ins[0]], outs, name=op.name, perm=perm)
        # Record so GQA can recover the pre-transpose flat tensor
        ctx.pre_transpose[outs[0]] = ins[0]
        return

    if t == "Unbind":
        # Split along dim into N tensors of size 1, then Squeeze
        n      = len(outs)
        splits = ctx.fresh(f"{op.name}_split")
        split_sizes = ctx.const_1d(f"{op.name}_sizes", [1] * n, np.int64)
        raw_outs = [ctx.fresh(f"{op.name}_s{i}") for i in range(n)]
        ctx.node("Split", [ins[0], split_sizes], raw_outs, name=f"{op.name}_split", axis=op.dim)
        for raw, out in zip(raw_outs, outs):
            sq_axes = ctx.const_1d(f"{op.name}_sq_axes", [op.dim], np.int64)
            ctx.node("Squeeze", [raw, sq_axes], [out], name=f"{op.name}_sq_{out}")
        return

    if t == "Chunk":
        n     = op.chunks
        ctx.node("Split", [ins[0]], outs, name=op.name, axis=op.dim, num_outputs=n)
        return

    if t == "CLSPool":
        # x[:, 0, :] — use Gather on axis 1
        idx = ctx.const_scalar(f"{op.name}_idx", 0, np.int64)
        ctx.node("Gather", [ins[0], idx], outs, name=op.name, axis=1)
        return

    if t == "MaskedMean":
        x, mask = ins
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
        ctx.node("Div", [summed, cnt], outs, name=op.name)
        return

    if t == "Gather":
        ctx.node("Gather", ins, outs, name=op.name, axis=op.dim)
        return

    # --- SeparateQKVProject ---
    if t == "SeparateQKVProject":
        q_out, k_out, v_out = outs
        for proj_out, n_heads, proj_suffix in [
            (q_out, op.num_heads,    "q"),
            (k_out, op.num_kv_heads, "k"),
            (v_out, op.num_kv_heads, "v"),
        ]:
            raw = ctx.fresh(f"{op.name}_{proj_suffix}_raw")
            ctx.linear(ins[0], raw, f"{op.name}_{proj_suffix}",
                       op.hidden_size, n_heads * op.head_dim, op.bias)
            # unflatten last dim: [B, S, n_heads*head_dim] → [B, S, n_heads, head_dim]
            new_shape = ctx.const_1d(
                f"{op.name}_{proj_suffix}_shape",
                [0, 0, n_heads, op.head_dim],
                np.int64,
            )
            ctx.node("Reshape", [raw, new_shape], [proj_out],
                     name=f"{op.name}_{proj_suffix}_reshape")
        return

    # --- CausalMask ---
    if t == "CausalMask":
        # Build [1, 1, S, S] upper-triangular mask with -inf above diagonal.
        # S is symbolic so we compute it at runtime using Shape + Slice.
        x      = ins[0]
        s_full = ctx.fresh(f"{op.name}_shape_full")
        s_val  = ctx.fresh(f"{op.name}_S")
        ctx.node("Shape", [x], [s_full], name=f"{op.name}_shape")
        idx1   = ctx.const_1d(f"{op.name}_idx1", [1], np.int64)
        idx2   = ctx.const_1d(f"{op.name}_idx2", [2], np.int64)
        s_sliced = ctx.fresh(f"{op.name}_S_sliced")
        ctx.node("Slice", [s_full, idx1, idx2], [s_sliced], name=f"{op.name}_slice_s")
        ax0_sq = ctx.const_1d(f"{op.name}_sq_ax", [0], np.int64)
        ctx.node("Squeeze", [s_sliced, ax0_sq], [s_val], name=f"{op.name}_squeeze_s")
        # [S, S] range grid
        range_s = ctx.fresh(f"{op.name}_range")
        zero_   = ctx.const_scalar(f"{op.name}_zero", 0, np.int64)
        one_    = ctx.const_scalar(f"{op.name}_one",  1, np.int64)
        ctx.node("Range", [zero_, s_val, one_], [range_s], name=f"{op.name}_range")
        # outer compare: col > row  → True above diagonal
        row_ = ctx.fresh(f"{op.name}_row")
        col_ = ctx.fresh(f"{op.name}_col")
        ax0  = ctx.const_1d(f"{op.name}_ax0", [0], np.int64)
        ax1  = ctx.const_1d(f"{op.name}_ax1", [1], np.int64)
        ctx.node("Unsqueeze", [range_s, ax1], [row_], name=f"{op.name}_row_unsq")   # [S, 1]
        ctx.node("Unsqueeze", [range_s, ax0], [col_], name=f"{op.name}_col_unsq")   # [1, S]
        mask_bool = ctx.fresh(f"{op.name}_bool")
        ctx.node("Greater", [col_, row_], [mask_bool], name=f"{op.name}_gt")         # [S, S]
        # cast bool to float, then -inf where True
        neginf_  = ctx.const_scalar(f"{op.name}_neginf", float("-inf"), np.float32)
        zero_f   = ctx.const_scalar(f"{op.name}_zerof",  0.0,           np.float32)
        mask_f   = ctx.fresh(f"{op.name}_f")
        ctx.node("Where", [mask_bool, neginf_, zero_f], [mask_f], name=f"{op.name}_where")
        # unsqueeze to [1, 1, S, S]
        uq_axes  = ctx.const_1d(f"{op.name}_uq_axes", [0, 1], np.int64)
        ctx.node("Unsqueeze", [mask_f, uq_axes], outs, name=op.name)
        return

    # --- RoPEEmbedding ---
    if t == "RoPEEmbedding":
        # Precompute cos/sin cache as static initializers: [max_seq, head_dim/2].
        # All layers with the same (theta, head_dim, max_seq) share a single cache
        # to avoid duplicating gigabytes of rope data.
        half    = op.head_dim // 2
        max_seq = op.max_seq_len

        cache_key = (op.rope_theta, op.head_dim, max_seq)
        if cache_key not in ctx._rope_cache_registry:
            pos_arr  = np.arange(max_seq, dtype=np.float32)
            freq_arr = 1.0 / (op.rope_theta ** (np.arange(0, half, dtype=np.float32) / half))
            t_arr    = np.outer(pos_arr, freq_arr).astype(np.float32)
            theta_tag = str(int(op.rope_theta)) if op.rope_theta == int(op.rope_theta) else str(op.rope_theta).replace('.','_')
            cos_name = f"rope_cos_cache_{theta_tag}_{half}_{max_seq}"
            sin_name = f"rope_sin_cache_{theta_tag}_{half}_{max_seq}"
            ctx.const_tensor(cos_name, np.cos(t_arr))
            ctx.const_tensor(sin_name, np.sin(t_arr))
            ctx._rope_cache_registry[cache_key] = (cos_name, sin_name)

        cos_name, sin_name = ctx._rope_cache_registry[cache_key]

        # Index by IR output names so ApplyRoPE can look up the cache by input name
        cos_out, sin_out = outs
        ctx.rope_caches[cos_out] = (cos_name, sin_name)
        ctx.rope_caches[sin_out] = (cos_name, sin_name)

        # Identity nodes keep the graph structurally valid
        ctx.node("Identity", [cos_name], [cos_out], name=f"{op.name}_cos_id")
        ctx.node("Identity", [sin_name], [sin_out], name=f"{op.name}_sin_id")
        return

    # --- ApplyRoPE ---
    if t == "ApplyRoPE":
        q, k, cos, sin = ins
        q_out, k_out   = outs

        if cos in ctx.rope_tables:
            # per-token tables (MRoPE, vision RoPE): standard RotaryEmbedding with 3D
            # cos/sin [B, S, R/2] and no position_ids, on [B, H, S, D]
            cos_h, sin_h, rotary_dim = ctx.rope_tables[cos]
            for x, out in ((q, q_out), (k, k_out)):
                ctx.node("RotaryEmbedding", [x, cos_h, sin_h], [out],
                         name=f"{op.name}_{out}", interleaved=0, rotary_embedding_dim=rotary_dim)
        elif q_out in ctx.std_rope_outputs:
            # Standard RotaryEmbedding (opset 23) on [B, H, S, D]; rotates the first
            # 2 * cache_width dims of each head and passes the rest through
            cos_cache, sin_cache = ctx.rope_caches[cos]
            rotary_dim = 2 * int(next(i.dims[1] for i in ctx.inits if i.name == cos_cache))
            for x, out in ((q, q_out), (k, k_out)):
                ctx.node("RotaryEmbedding", [x, cos_cache, sin_cache, "position_ids"], [out],
                         name=f"{op.name}_{out}", interleaved=0, rotary_embedding_dim=rotary_dim)
        elif q_out in ctx.gqa_rope_outputs:
            # GQA path: fused into GroupQueryAttention — be a no-op.
            # Record aliases so GQA can walk back to the flat pre-transpose tensor.
            ctx.node("Identity", [q], [q_out], name=f"{op.name}_q_id")
            ctx.node("Identity", [k], [k_out], name=f"{op.name}_k_id")
            ctx.pre_rope[q_out] = q
            ctx.pre_rope[k_out] = k
            if cos in ctx.rope_caches:
                ctx.rope_caches[q_out] = ctx.rope_caches[cos]
                ctx.rope_caches[k_out] = ctx.rope_caches[cos]
        else:
            # Non-GQA path (FullAttention / SlidingWindowAttention):
            # Use com.microsoft.RotaryEmbedding on flat [B, S, n*D] tensors.
            # Q/K are currently [B, H, S, D] (post-transpose). Undo the transpose
            # to get back to [B, S, n*D], apply RotaryEmbedding, store the result
            # so FullAttention/SlidingWindowAttention can use it directly.
            cos_cache_name, sin_cache_name = ctx.rope_caches.get(cos, (cos, sin))

            # Get the pre-transpose flat tensors via pre_transpose map
            q_pre = ctx.pre_transpose.get(q, q)  # [B, S, n_heads, head_dim]
            k_pre = ctx.pre_transpose.get(k, k)

            # Flatten [B, S, H, D] → [B, S, H*D]
            def _flatten_to_bsd(name, prefix):
                shp = ctx.shapes.get(name)
                if shp and len(shp.shape) == 4:
                    flat = ctx.fresh(f"{prefix}_flat")
                    rshp = ctx.const_1d(f"{prefix}_rshp", [0, 0, -1], np.int64)
                    ctx.node("Reshape", [name, rshp], [flat], name=f"{prefix}_flat")
                    return flat
                return name

            q_flat_in = _flatten_to_bsd(q_pre, f"{op.name}_qpre")
            k_flat_in = _flatten_to_bsd(k_pre, f"{op.name}_kpre")

            # Infer num_heads and head_dim from shapes
            q_shp  = ctx.shapes.get(q_pre) or ctx.shapes.get(q)
            n_heads  = q_shp.shape[-2] if q_shp and len(q_shp.shape) == 4 else 0
            head_dim = q_shp.shape[-1] if q_shp and len(q_shp.shape) == 4 else 0

            # Cast position_ids to int32 (RotaryEmbedding requires int32/int64 — ORT prefers int64)
            pos_i64 = "position_ids"

            ctx.node("RotaryEmbedding",
                     [q_flat_in, pos_i64, cos_cache_name, sin_cache_name],
                     [q_out], name=f"{op.name}_q_rope",
                     domain="com.microsoft",
                     interleaved=0,
                     num_heads=int(n_heads) if isinstance(n_heads, int) else 0)
            ctx.node("RotaryEmbedding",
                     [k_flat_in, pos_i64, cos_cache_name, sin_cache_name],
                     [k_out], name=f"{op.name}_k_rope",
                     domain="com.microsoft",
                     interleaved=0,
                     num_heads=int(n_heads) if isinstance(n_heads, int) else 0)

            # Store info so FullAttention/SlidingWindowAttention can find the flat rotated tensors
            ctx.mha_rope_info[q_out] = (cos_cache_name, sin_cache_name, n_heads, head_dim)
            ctx.mha_rope_info[k_out] = (cos_cache_name, sin_cache_name, n_heads, head_dim)
            # Also record pre_rope so MHA can find the V flat tensor (V has no rope)
            ctx.pre_rope[q_out] = q_pre
            ctx.pre_rope[k_out] = k_pre
        return

    # --- GQAAttention ---
    if t == "GQAAttention" and op.name in ctx.std_attention:
        # Standard Attention (opset 23): 4D [B, H, S, D] inputs, GQA by head count
        q, k, v, mask = ins
        scale = op.scale if op.scale is not None else op.head_dim ** -0.5
        attn, attn_t = ctx.fresh(f"{op.name}_bhsd"), ctx.fresh(f"{op.name}_bshd")
        # the graph's own CausalMask is redundant with is_causal; any other mask
        # (e.g. padding) is added to the scores, with the causal triangle on top
        attn_inputs = [q, k, v] if mask in ctx.causal_masks else [q, k, v, mask]
        ctx.node("Attention", attn_inputs, [attn], name=op.name,
                 is_causal=int(op.is_causal), scale=float(scale))
        ctx.node("Transpose", [attn], [attn_t], name=f"{op.name}_t", perm=[0, 2, 1, 3])
        ctx.node("Reshape", [attn_t, ctx.const_1d(f"{op.name}_flat", [0, 0, -1], np.int64)], outs,
                 name=f"{op.name}_flat")
        return

    if t == "GQAAttention":
        # Use com.microsoft.GroupQueryAttention — a single fused kernel that
        # handles GQA repeat, causal masking, scaling, and (optionally) RoPE.
        #
        # Expected input shapes (flat, not transposed):
        #   Q: [B, S, num_heads * head_dim]
        #   K: [B, S, kv_num_heads * head_dim]
        #   V: [B, S, kv_num_heads * head_dim]
        #
        # The IR graph transposes Q/K/V to [B,H,S,D] before this op and applies
        # RoPE. We recover the original flat tensors via pre_transpose + pre_rope.
        q_ir, k_ir, v_ir, _mask = ins
        scale = op.scale if op.scale is not None else op.head_dim ** -0.5

        def _flat(name: str, prefix: str) -> str:
            """Walk back through ApplyRoPE and Transpose to reach [B,S,n*D].
            SeparateQKVProject emits [B,S,n_heads,head_dim] — we flatten last 2 dims."""
            # Step 1: undo ApplyRoPE alias
            src = ctx.pre_rope.get(name, name)
            # Step 2: undo Transpose alias
            src = ctx.pre_transpose.get(src, src)
            # Step 3: if still 4D [B,S,H,D], flatten to [B,S,H*D]
            shape = ctx.shapes.get(src)
            if shape is not None and len(shape.shape) == 4:
                flat = ctx.fresh(f"{prefix}_flat")
                rshp = ctx.const_1d(f"{prefix}_flat_shp", [0, 0, -1], np.int64)
                ctx.node("Reshape", [src, rshp], [flat], name=f"{prefix}_flat")
                return flat
            return src

        q_flat = _flat(q_ir, f"{op.name}_q")
        k_flat = _flat(k_ir, f"{op.name}_k")
        v_flat = _flat(v_ir, f"{op.name}_v")

        # Look up the precomputed cos/sin cache for this layer's RoPE.
        # ApplyRoPE forwarded the cache entry keyed by its output names (q_ir, k_ir).
        do_rotary = 0
        cos_cache = ""
        sin_cache = ""
        if q_ir in ctx.rope_caches:
            cos_cache, sin_cache = ctx.rope_caches[q_ir]
            do_rotary = 1

        # seqlens_k: [B] int32 — number of tokens per sequence (= S for full prefill).
        # total_seq_len: scalar int32 — same as S (no past KV).
        # Both are required when passing cos/sin caches at inputs 7/8.
        # We derive them at runtime from q_flat shape [B, S, n*D].
        q_shape_full = ctx.fresh(f"{op.name}_qshape")
        ctx.node("Shape", [q_flat], [q_shape_full], name=f"{op.name}_qshape")
        # S = q_shape[1]
        s_sliced = ctx.fresh(f"{op.name}_s_slice")
        idx1 = ctx.const_1d(f"{op.name}_si1", [1], np.int64)
        idx2 = ctx.const_1d(f"{op.name}_si2", [2], np.int64)
        ctx.node("Slice", [q_shape_full, idx1, idx2], [s_sliced], name=f"{op.name}_s_slice")
        # squeeze to scalar int64, cast to int32
        ax0   = ctx.const_1d(f"{op.name}_sq_ax", [0], np.int64)
        s_i64 = ctx.fresh(f"{op.name}_s_i64")
        ctx.node("Squeeze", [s_sliced, ax0], [s_i64], name=f"{op.name}_s_sq")
        # total_seq_len = S (total sequence length including current tokens)
        total_seq = ctx.fresh(f"{op.name}_total_seq")
        ctx.node("Cast", [s_i64], [total_seq], name=f"{op.name}_total_cast",
                 to=TensorProto.INT32)
        # seqlens_k = S - 1 (0-based index of last token, per GQA convention)
        one_i32 = ctx.const_scalar(f"{op.name}_one32", np.int32(1), np.int32)
        total_seq_m1 = ctx.fresh(f"{op.name}_total_m1")
        ctx.node("Sub", [total_seq, one_i32], [total_seq_m1], name=f"{op.name}_total_m1")
        # B = q_shape[0] → use Expand to broadcast S → [B] seqlens_k
        b_sliced = ctx.fresh(f"{op.name}_b_slice")
        idx0 = ctx.const_1d(f"{op.name}_bi0", [0], np.int64)
        idx1b = ctx.const_1d(f"{op.name}_bi1", [1], np.int64)
        ctx.node("Slice", [q_shape_full, idx0, idx1b], [b_sliced], name=f"{op.name}_b_slice")
        b_i64 = ctx.fresh(f"{op.name}_b_i64")
        ctx.node("Squeeze", [b_sliced, ax0], [b_i64], name=f"{op.name}_b_sq")
        b_shape = ctx.fresh(f"{op.name}_b_shape")
        ctx.node("Unsqueeze", [b_i64, ax0], [b_shape], name=f"{op.name}_b_unsq")
        seqlens_k = ctx.fresh(f"{op.name}_seqlens_k")
        ctx.node("Expand", [total_seq_m1, b_shape], [seqlens_k], name=f"{op.name}_seqlens_expand")

        # GQA requires at minimum 3 outputs: attn_out, present_key, present_value.
        present_k = ctx.fresh(f"{op.name}_pk")
        present_v = ctx.fresh(f"{op.name}_pv")
        ctx.node(
            "GroupQueryAttention",
            inputs=[
                q_flat,    # 0: query  [B, S, num_heads * head_dim]
                k_flat,    # 1: key    [B, S, kv_num_heads * head_dim]
                v_flat,    # 2: value  [B, S, kv_num_heads * head_dim]
                "",        # 3: past_key   (stateless — no KV cache)
                "",        # 4: past_value
                seqlens_k, # 5: seqlens_k  [B] int32
                total_seq, # 6: total_seq_len  scalar int32
                cos_cache, # 7: cos_cache  (empty string if no RoPE)
                sin_cache, # 8: sin_cache
            ],
            outputs=[outs[0], present_k, present_v],
            name=op.name,
            domain="com.microsoft",
            num_heads=op.num_heads,
            kv_num_heads=op.num_kv_heads,
            scale=float(scale),
            do_rotary=do_rotary,
            rotary_interleaved=0,
            local_window_size=-1,
        )
        return

    # --- FullAttention / SlidingWindowAttention ---
    if t in ("FullAttention", "SlidingWindowAttention"):
        # Use com.microsoft.MultiHeadAttention.
        # Q/K are outputs of com.microsoft.RotaryEmbedding — already flat [B, S, n*D].
        # V skips RoPE; recover its pre-transpose flat form via pre_transpose map.
        # The attention mask is wired to slot 5 (add_qk) — MHA adds it to raw
        # scores before softmax, so -inf positions are masked out. This is how
        # sliding window constraint is enforced for local layers.
        q, k, v, mask_name = ins
        scale = op.scale if op.scale is not None else op.head_dim ** -0.5

        # Q/K already flat [B, S, n*D] from RotaryEmbedding output
        q_flat = q
        k_flat = k

        # V: [B, S, H, D] pre-transpose → flatten to [B, S, n*D]
        v_pre  = ctx.pre_transpose.get(v, v)
        v_flat = ctx.fresh(f"{op.name}_v_flat")
        v_rshp = ctx.const_1d(f"{op.name}_v_rshp", [0, 0, -1], np.int64)
        ctx.node("Reshape", [v_pre, v_rshp], [v_flat], name=f"{op.name}_v_flat")

        present_k = ctx.fresh(f"{op.name}_pk")
        present_v = ctx.fresh(f"{op.name}_pv")
        ctx.node(
            "MultiHeadAttention",
            inputs=[
                q_flat,    # 0: query    [B, S, n*D]
                k_flat,    # 1: key      [B, S, n*D]
                v_flat,    # 2: value    [B, S, n*D]
                "",        # 3: bias
                "",        # 4: key_padding_mask
                mask_name, # 5: add_qk  added to scores — enforces sliding window
                "",        # 6: past_key
                "",        # 7: past_value
            ],
            outputs=[outs[0], present_k, present_v],
            name=op.name,
            domain="com.microsoft",
            num_heads=op.num_heads,
            scale=float(scale),
        )
        return

    # --- QKVProject ---
    if t == "QKVProject":
        raw = ctx.fresh(f"{op.name}_raw")
        ctx.linear(ins[0], raw, op.name,
                   op.hidden_size, 3 * op.num_heads * op.head_dim, op.bias)
        # reshape to [B, S, 3, H, D] then split
        q_out, k_out, v_out = outs
        shape_t = ctx.const_1d(f"{op.name}_shape", [0, 0, 3, op.num_heads, op.head_dim], np.int64)
        viewed  = ctx.fresh(f"{op.name}_v")
        ctx.node("Reshape", [raw, shape_t], [viewed], name=f"{op.name}_view")
        one_    = ctx.const_1d(f"{op.name}_ones", [1, 1, 1], np.int64)
        q_r     = ctx.fresh(f"{op.name}_qr")
        k_r     = ctx.fresh(f"{op.name}_kr")
        v_r     = ctx.fresh(f"{op.name}_vr")
        ctx.node("Split", [viewed, one_], [q_r, k_r, v_r], name=f"{op.name}_split", axis=2)
        ax_t    = ctx.const_1d(f"{op.name}_sq_ax", [2], np.int64)
        ctx.node("Squeeze", [q_r, ax_t], [q_out], name=f"{op.name}_sq_q")
        ctx.node("Squeeze", [k_r, ax_t], [k_out], name=f"{op.name}_sq_k")
        ctx.node("Squeeze", [v_r, ax_t], [v_out], name=f"{op.name}_sq_v")
        return

    # --- GLULinear ---
    if t == "GLULinear":
        raw = ctx.fresh(f"{op.name}_raw")
        ctx.linear(ins[0], raw, f"{op.name}_proj",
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
        ctx.node("Mul", [act_, b_], outs, name=op.name)
        return

    # --- Loss ops (inference export — identity passthrough) ---
    if t in ("CrossEntropyLoss", "MSELoss", "BCEWithLogitsLoss"):
        # Not meaningful for inference export; pass logits through
        ctx.node("Identity", [ins[0]], outs, name=op.name)
        return

    # --- Control flow: not supported in stateless export ---
    if t in ("If", "ForLoop", "WhileLoop"):
        raise NotImplementedError(
            f"Control flow op '{t}' is not supported in the stateless ONNX export. "
            "Use the PyTorch backend for models with dynamic control flow."
        )

    raise NotImplementedError(f"No ONNX lowering for op type '{t}'")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# protobuf refuses to serialise a message of 2 GiB or more
_PROTOBUF_LIMIT = 2**31 - 1


def initializer_bytes(proto: onnx.ModelProto) -> int:
    """Total size of the model's initializers held inside the proto."""
    return sum(len(t.raw_data) for t in proto.graph.initializer)


def save(proto: onnx.ModelProto, path, *, external_data: Optional[bool] = None) -> list[str]:
    """Save a model; returns the paths written.

    Weights go to a single sidecar file `<name>.data` next to the model when
    external_data is True, or by default when they would push the model past
    protobuf's 2 GiB limit. Such a model must then be loaded by path, e.g.
    `onnxruntime.InferenceSession(str(path))` or `onnx.checker.check_model(str(path))`,
    with the data file beside it.

    Saving with external data moves the tensors out of `proto`: emit again
    rather than reuse it.
    """
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if external_data is None:
        external_data = initializer_bytes(proto) > _PROTOBUF_LIMIT - 64 * 2**20
    if not external_data:
        onnx.save_model(proto, str(path))
        return [str(path)]
    data = path.with_name(path.name + ".data")
    if data.exists():
        data.unlink()   # onnx appends to an existing data file
    onnx.save_model(proto, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=data.name, size_threshold=1024)
    return [str(path), str(data)]


def load_weights(proto: onnx.ModelProto, weights: dict, *, strict: bool = True) -> int:
    """Copy parameters into the model's initializers, in place. Returns how many were set.

    ONNX initializers are named exactly like the parameters of the PyTorch
    module the same graph compiles to (`{op_name}.weight`, …), so a PyTorch
    `state_dict()` from `mdl.runtime.compile(graph)` can be passed directly.
    Values may be torch tensors or numpy arrays.

    With strict=True, every weight given must match an initializer of the same shape.
    """
    by_name = {init.name: init for init in proto.graph.initializer}
    problems, loaded = [], 0
    for name, value in weights.items():
        arr = value.detach().float().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
        init = by_name.get(name)
        if init is None:
            problems.append(f"no initializer named '{name}'")
            continue
        expected = tuple(init.dims)
        if arr.shape != expected:
            problems.append(f"'{name}': shape {arr.shape} != initializer shape {expected}")
            continue
        init.CopyFrom(numpy_helper.from_array(arr.astype(np.float32), name=name))
        loaded += 1
    if strict and problems:
        raise ValueError("load_weights:\n  " + "\n  ".join(problems))
    return loaded


def emit(
    graph: Graph,
    input_shapes: dict[str, TensorType],
    *,
    opset: int = OPSET,
) -> onnx.ModelProto:
    """
    Lower an mdl IR graph to an ONNX ModelProto.

    Args:
        graph:        the IR graph to export
        input_shapes: concrete or symbolic TensorTypes for each graph input,
                      e.g. {"input_ids": TensorType((1, 16), DType.I64), ...}
        opset:        ONNX opset version (default OPSET)

    Returns:
        onnx.ModelProto — save with onnx.save(proto, path)
    """
    from ..ir.shape import infer_shapes
    shapes = infer_shapes(graph, input_shapes)

    ctx = _Ctx(shapes)

    # Pre-scan: find ApplyRoPE outputs that feed directly into GQAAttention.
    # Those get the fused do_rotary=1 treatment; all others emit primitive nodes.
    producers = {out: op for op in graph.ops for out in op.outputs}
    ctx.causal_masks = {out for op in graph.ops if type(op).__name__ == "CausalMask" for out in op.outputs}
    for op in graph.ops:
        if type(op).__name__ != "GQAAttention":
            continue
        rope = producers.get(op.inputs[0])
        table_rope = (type(rope).__name__ == "ApplyRoPE" and type(producers.get(rope.inputs[2])).__name__
                      in ("MRoPEEmbedding", "VisionRoPEEmbedding"))
        if op.inputs[3] not in ctx.causal_masks or table_rope:
            # contrib GroupQueryAttention takes no arbitrary mask, nor per-token rotary
            # tables: standard Attention does
            ctx.std_attention.add(op.name)
            if type(rope).__name__ == "ApplyRoPE":
                ctx.std_rope_outputs.update(rope.outputs)
            continue
        if type(rope).__name__ == "ApplyRoPE":
            rope_dim = producers[rope.inputs[2]].head_dim   # the RoPEEmbedding's rotated width
            # contrib GroupQueryAttention rotates all of each head, or a prefix whose
            # half-width is a multiple of 8
            if rope_dim != op.head_dim and (rope_dim > op.head_dim or (rope_dim // 2) % 8):
                ctx.std_attention.add(op.name)
                ctx.std_rope_outputs.update(rope.outputs)
                continue
        # GQA inputs are [q, k, v, mask] — q and k come from ApplyRoPE outputs
        for inp in op.inputs[:2]:
            ctx.gqa_rope_outputs.add(inp)

    # Lower every op
    for op in graph.ops:
        _lower_op(op, ctx)

    # Dead node elimination: remove any node whose outputs are never consumed.
    # This cleans up Identity stubs from RoPEEmbedding and unused Transpose nodes
    # that exist only so pre_transpose lookups work but are never referenced in
    # the actual ONNX data flow.
    def _eliminate_dead_nodes(nodes: list, graph_output_names: set) -> list:
        # Build set of all consumed input names
        consumed: set[str] = set(graph_output_names)
        for n in nodes:
            for inp in n.input:
                if inp:
                    consumed.add(inp)
        # Keep nodes that produce at least one consumed output
        live = [n for n in nodes if any(o in consumed for o in n.output if o)]
        # Repeat until stable (handles chains of dead nodes)
        if len(live) < len(nodes):
            return _eliminate_dead_nodes(live, graph_output_names)
        return live

    graph_output_names = set(graph.outputs)
    ctx.nodes = _eliminate_dead_nodes(ctx.nodes, graph_output_names)

    def _onnx_dim(d) -> str | int:
        # Keep symbolic dims as strings (dynamic), concrete ints stay concrete
        return d if isinstance(d, int) else str(d)

    # Build graph inputs
    graph_inputs = []
    for name in graph.inputs:
        t  = shapes[name]
        vi = helper.make_tensor_value_info(name, _tp(t.dtype),
                                           [_onnx_dim(d) for d in t.shape])
        graph_inputs.append(vi)

    # Build graph outputs
    graph_outputs = []
    for name in graph.outputs:
        t  = shapes[name]
        vi = helper.make_tensor_value_info(name, _tp(t.dtype),
                                           [_onnx_dim(d) for d in t.shape])
        graph_outputs.append(vi)

    onnx_graph = helper.make_graph(
        ctx.nodes,
        graph.name,
        graph_inputs,
        graph_outputs,
        initializer=ctx.inits,
    )

    model = helper.make_model(
        onnx_graph,
        opset_imports=[
            helper.make_opsetid("", opset),
            helper.make_opsetid("com.microsoft", 1),
        ],
    )
    return model
