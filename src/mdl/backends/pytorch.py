"""
PyTorch backend — emits a self-contained .py file containing an nn.Module.

Usage:
    from mdl.backends.pytorch import emit
    source = emit(graph, class_name="MyModel")
    open("my_model.py", "w").write(source)
"""
from __future__ import annotations
import ast
import textwrap
from typing import Optional
from ..ir.graph import Graph
from ..ir import ops as O


# ---------------------------------------------------------------------------
# Helpers — thin wrappers around ast node construction
# ---------------------------------------------------------------------------

def _name(id: str) -> ast.Name:
    return ast.Name(id=id, ctx=ast.Load())


def _attr(obj: str, attr: str) -> ast.Attribute:
    return ast.Attribute(value=_name(obj), attr=attr, ctx=ast.Load())


def _call(func: ast.expr, *args: ast.expr, **kwargs: ast.expr) -> ast.Call:
    return ast.Call(
        func=func,
        args=list(args),
        keywords=[ast.keyword(arg=k, value=v) for k, v in kwargs.items()],
    )


def _assign(targets: list[str], value: ast.expr) -> ast.Assign:
    if len(targets) == 1:
        tgt = ast.Name(id=targets[0], ctx=ast.Store())
    else:
        tgt = ast.Tuple(
            elts=[ast.Name(id=t, ctx=ast.Store()) for t in targets],
            ctx=ast.Store(),
        )
    return ast.Assign(targets=[tgt], value=value, lineno=0, col_offset=0)


def _attr_expr(value: ast.expr, attr: str) -> ast.Attribute:
    return ast.Attribute(value=value, attr=attr, ctx=ast.Load())


def _self_attr(attr: str) -> ast.Attribute:
    return ast.Attribute(value=_name("self"), attr=attr, ctx=ast.Load())


def _self_assign(attr: str, value: ast.expr) -> ast.Assign:
    tgt = ast.Attribute(value=_name("self"), attr=attr, ctx=ast.Store())
    return ast.Assign(targets=[tgt], value=value, lineno=0, col_offset=0)


def _const(v) -> ast.Constant:
    return ast.Constant(value=v)


def _bool(v: bool) -> ast.Constant:
    return ast.Constant(value=v)


# ---------------------------------------------------------------------------
# Module registry — ops that need an nn.Module in __init__
# ---------------------------------------------------------------------------

# ops that own parameters and need self.X = nn.Something(...)
_PARAMETERIZED = {
    "Embedding", "Linear", "LayerNorm", "RMSNorm",
    "QKVProject", "GLULinear", "SeparateQKVProject",
    "CausalConv1d", "DeltaGates", "GatedRMSNorm", "SparseMoE",
    "PatchEmbed", "WeightedEmbedding",
}


def _init_stmt(op) -> Optional[ast.Assign]:
    """Return the __init__ assignment for a parameterized op, or None."""
    t = type(op).__name__
    nn = lambda cls, *args, **kw: _call(_attr("nn", cls), *args, **kw)

    if t == "Embedding":
        return _self_assign(op.name, nn("Embedding",
            _const(op.vocab_size), _const(op.embedding_dim),
            **({} if op.padding_idx is None else {"padding_idx": _const(op.padding_idx)}),
        ))

    if t == "Linear":
        return _self_assign(op.name, nn("Linear",
            _const(op.in_features), _const(op.out_features),
            bias=_bool(op.bias),
        ))

    if t == "LayerNorm":
        return _self_assign(op.name, nn("LayerNorm",
            _const(op.normalized_dim),
            eps=_const(op.eps),
            elementwise_affine=_bool(True),
            bias=_bool(op.bias),
        ))

    if t == "RMSNorm":
        if getattr(op, "unit_offset", False):
            return _self_assign(op.name, _call(
                _name("_RMSNormUnitOffset"), _const(op.normalized_dim), eps=_const(op.eps)))
        return _self_assign(op.name, _call(
            _attr("nn", "RMSNorm"),
            _const(op.normalized_dim),
            eps=_const(op.eps),
        ))

    if t == "CausalConv1d":
        # depthwise; left padding of kernel_size - 1, the extra right outputs are dropped in forward
        return _self_assign(op.name, nn("Conv1d",
            _const(op.channels), _const(op.channels), _const(op.kernel_size),
            groups=_const(op.channels), padding=_const(op.kernel_size - 1), bias=_bool(False),
        ))

    if t == "DeltaGates":
        return _self_assign(op.name, _call(_name("_DeltaGates"), _const(op.num_heads)))

    if t == "SparseMoE":
        return _self_assign(op.name, _call(
            _name("_SparseMoE"), _const(op.hidden_size), _const(op.intermediate_size),
            _const(op.num_experts), _const(op.top_k), init_std=_const(op.init_std)))

    if t == "GatedRMSNorm":
        return _self_assign(op.name, _call(
            _name("_GatedRMSNorm"), _const(op.normalized_dim), eps=_const(op.eps)))

    if t == "PatchEmbed":
        return _self_assign(op.name, _call(
            _name("_PatchEmbed"), _const(op.in_channels), _const(op.temporal_patch_size),
            _const(op.patch_size), _const(op.embed_dim), init_std=_const(op.init_std)))

    if t == "WeightedEmbedding":
        return _self_assign(op.name, _call(
            _name("_WeightedEmbedding"), _const(op.num_embeddings), _const(op.embedding_dim),
            init_std=_const(op.init_std)))

    if t == "QKVProject":
        # fused qkv: Linear(hidden, 3*num_heads*head_dim)
        return _self_assign(op.name, nn("Linear",
            _const(op.hidden_size),
            _const(3 * op.num_heads * op.head_dim),
            bias=_bool(op.bias),
        ))

    if t == "GLULinear":
        # up-proj: Linear(in, out*2) — chunk+act handled in forward
        return _self_assign(op.name, nn("Linear",
            _const(op.in_features),
            _const(op.out_features * 2),
            bias=_bool(op.bias),
        ))

    if t == "SeparateQKVProject":
        # emitted as three separate modules: name_q, name_k, name_v
        # return None here — handled specially in emit() below
        return None

    return None


# ---------------------------------------------------------------------------
# Forward body — one ast statement per op
# ---------------------------------------------------------------------------

def _forward_stmts(graph: Graph, ctx: dict) -> list[ast.stmt]:
    stmts = []
    for op in graph.ops:
        stmts.extend(_op_stmts(op, ctx))
    return stmts


def _causal_mask_values(graph: Graph) -> set[str]:
    """Names of values produced by CausalMask ops, including inside control-flow subgraphs."""
    found: set[str] = set()
    for op in graph.ops:
        if type(op).__name__ == "CausalMask":
            found.update(op.outputs)
        for attr in ("true_branch", "false_branch", "body", "cond_graph"):
            sub = getattr(op, attr, None)
            if isinstance(sub, Graph):
                found |= _causal_mask_values(sub)
    return found


def _sdpa_call(q: str, k: str, v: str, mask: str, *, dropout: float,
               scale: float, is_causal: bool, ctx: dict) -> ast.Call:
    """F.scaled_dot_product_attention(...) for an attention op.

    SDPA refuses attn_mask together with is_causal=True on some kernels (e.g. as
    soon as dropout is on), so only one of them is ever passed:
      - causal, and the mask is the graph's own CausalMask → is_causal=True alone
        (the mask is redundant, and this lets SDPA use its fused causal kernels)
      - causal, with any other mask → the causal triangle is merged into the mask
      - not causal → the mask as given
    Dropout is applied only in training mode, like nn.Dropout.
    """
    kw: dict = {}
    if is_causal and mask in ctx["causal_masks"]:
        kw["is_causal"] = _bool(True)
    elif is_causal:
        kw["attn_mask"] = _call(_name("_with_causal"), _name(mask), _name(q), _name(k))
    else:
        kw["attn_mask"] = _name(mask)
    if dropout > 0.0:
        kw["dropout_p"] = ast.IfExp(test=_attr("self", "training"),
                                    body=_const(dropout), orelse=_const(0.0))
    kw["scale"] = _const(scale)
    return _call(_attr("F", "scaled_dot_product_attention"),
                 _name(q), _name(k), _name(v), **kw)


def _op_stmts(op, ctx: dict) -> list[ast.stmt]:
    t = type(op).__name__
    outs = op.outputs
    ins  = op.inputs

    def assign(expr: ast.expr) -> list[ast.stmt]:
        return [_assign(outs, expr)]

    # --- parameterized: call self.name(input) ---
    if t in ("Embedding", "Linear", "LayerNorm", "RMSNorm"):
        return assign(_call(_self_attr(op.name), _name(ins[0])))

    if t == "QKVProject":
        # raw: [B, S, 3*H*D]
        # → view [B, S, 3, H, D]
        # → unbind dim 2 → q, k, v each [B, S, H, D]
        raw     = f"_{op.name}_raw"
        viewed  = f"_{op.name}_v"
        q, k, v = outs
        return [
            _assign([raw],    _call(_self_attr(op.name), _name(ins[0]))),
            _assign([viewed], _call(
                _attr(raw, "view"),
                ast.Starred(value=ast.Subscript(
                    value=_attr(raw, "shape"),
                    slice=ast.Slice(upper=_const(-1)),
                    ctx=ast.Load(),
                ), ctx=ast.Load()),
                _const(3), _const(op.num_heads), _const(op.head_dim),
            )),
            _assign([q, k, v], _call(_attr(viewed, "unbind"), dim=_const(2))),
        ]

    if t == "GLULinear":
        raw  = f"_{op.name}_raw"
        gate = f"_{op.name}_gate"
        inp  = f"_{op.name}_inp"
        act  = "F.gelu" if op.activation == "gelu" else "F.silu"
        return [
            _assign([raw],  _call(_self_attr(op.name), _name(ins[0]))),
            _assign([inp, gate], _call(_attr(raw, "chunk"), _const(2), dim=_const(-1))),
            _assign(outs, ast.BinOp(
                left=_call(_name(act.replace(".", "_")), _name(inp)),
                op=ast.Mult(),
                right=_name(gate),
            )),
        ]

    # --- Add / Mul ---
    if t == "Add":
        return assign(ast.BinOp(left=_name(ins[0]), op=ast.Add(), right=_name(ins[1])))

    if t == "Mul":
        return assign(ast.BinOp(left=_name(ins[0]), op=ast.Mult(), right=_name(ins[1])))

    # --- Activations ---
    if t == "GELU":
        fn = "F.gelu"
        kw = {"approximate": _const("tanh")} if op.approximate else {}
        return assign(_call(_name("F_gelu"), _name(ins[0]), **kw))

    if t == "SiLU":
        return assign(_call(_name("F_silu"), _name(ins[0])))

    if t == "Softmax":
        return assign(_call(_name("F_softmax"), _name(ins[0]), dim=_const(op.dim)))

    if t == "Sigmoid":
        return assign(_call(_attr("torch", "sigmoid"), _name(ins[0])))

    if t == "L2Norm":
        return assign(_call(_name("_l2norm"), _name(ins[0]), eps=_const(op.eps)))

    if t == "Split":
        return assign(_call(_attr("torch", "split"), _name(ins[0]),
                            ast.List(elts=[_const(n) for n in op.sizes], ctx=ast.Load()),
                            dim=_const(op.dim)))

    # --- Linear attention ---
    if t == "CausalConv1d":
        # [B, S, C] → conv over S → keep the first S outputs (causal) → [B, S, C]
        conv = f"_{op.name}_out"
        return [
            _assign([conv], _call(_self_attr(op.name), _call(_attr(ins[0], "transpose"), _const(1), _const(2)))),
            _assign(outs, _call(
                _attr_expr(ast.Subscript(
                    value=_name(conv),
                    slice=ast.Tuple(elts=[ast.Constant(value=Ellipsis),
                                          ast.Slice(upper=_call(_attr(ins[0], "size"), _const(1)))],
                                    ctx=ast.Load()),
                    ctx=ast.Load()), "transpose"),
                _const(1), _const(2))),
        ]

    if t == "DeltaGates":
        return assign(_call(_self_attr(op.name), _name(ins[0]), _name(ins[1])))

    if t == "GatedDeltaRule":
        return assign(_call(_name("_gated_delta_rule"), *[_name(x) for x in ins],
                            repeats=_const(op.num_v_heads // op.num_k_heads)))

    if t == "GatedRMSNorm":
        return assign(_call(_self_attr(op.name), _name(ins[0]), _name(ins[1])))

    # --- Mixture of experts / padding ---
    if t == "SparseMoE":
        return assign(_call(_self_attr(op.name), _name(ins[0])))

    if t == "LoadBalancingLoss":
        logits = ins[:-1] if op.masked else ins
        kw = dict(num_experts=_const(op.num_experts), top_k=_const(op.top_k))
        if op.masked:
            kw["attention_mask"] = _name(ins[-1])
        return assign(_call(_name("_load_balancing_loss"),
                            ast.List(elts=[_name(x) for x in logits], ctx=ast.Load()), **kw))

    if t == "PaddingMask":
        return assign(_call(_name("_padding_mask"), _name(ins[0])))

    # --- Vision / multimodal ---
    if t == "PatchEmbed":
        return assign(_call(_self_attr(op.name), _name(ins[0])))

    if t == "WeightedEmbedding":
        return assign(_call(_self_attr(op.name), _name(ins[0]), _name(ins[1])))

    if t == "SegmentMask":
        return assign(_call(_name("_segment_mask"), _name(ins[0])))

    if t == "ScatterEmbeddings":
        return assign(_call(_name("_scatter_embeddings"), *[_name(x) for x in ins],
                            ast.Tuple(elts=[_const(i) for i in op.token_ids], ctx=ast.Load())))

    if t == "MRoPEEmbedding":
        return assign(_call(_name("_mrope_embed"), _name(ins[0]), _const(op.head_dim),
                            _const(op.rope_theta),
                            ast.Tuple(elts=[_const(n) for n in op.mrope_section], ctx=ast.Load())))

    if t == "VisionRoPEEmbedding":
        return assign(_call(_name("_vision_rope_embed"), _name(ins[0]), _const(op.head_dim),
                            _const(op.rope_theta)))

    if t == "MaskPadding":
        return assign(_call(_name("_mask_padding"), _name(ins[0]), _name(ins[1])))

    # --- Dropout ---
    if t == "Dropout":
        return assign(_call(_attr("F", "dropout"), _name(ins[0]),
                            p=_const(op.p), training=_attr("self", "training")))

    # --- Shape ops ---
    if t == "Reshape":
        # A symbolic dim keeps the input's size at the same position (ONNX Reshape's 0).
        dims = [_const(d) if isinstance(d, int) else _call(_attr(ins[0], "size"), _const(i))
                for i, d in enumerate(op.shape)]
        return assign(_call(_attr(ins[0], "reshape"), *dims))

    if t == "Transpose":
        return assign(_call(_attr(ins[0], "transpose"), _const(op.dim0), _const(op.dim1)))

    if t == "Chunk":
        return assign(_call(_attr(ins[0], "chunk"), _const(op.chunks), dim=_const(op.dim)))

    if t == "Unbind":
        return assign(_call(_attr(ins[0], "unbind"), dim=_const(op.dim)))

    if t == "Gather":
        return assign(_call(_name("torch_gather"), _name(ins[0]), _const(op.dim), _name(ins[1])))

    if t == "CLSPool":
        return assign(ast.Subscript(
            value=_name(ins[0]),
            slice=ast.Tuple(elts=[
                ast.Slice(), _const(0)
            ], ctx=ast.Load()),
            ctx=ast.Load(),
        ))

    if t == "MaskedMean":
        x, mask = ins[0], ins[1]
        weighted = f"_{op.name}_w"
        return [
            _assign([weighted], ast.BinOp(
                left=_name(x),
                op=ast.Mult(),
                right=_call(ast.Attribute(value=_name(mask), attr="unsqueeze", ctx=ast.Load()), _const(-1)),
            )),
            _assign(outs, ast.BinOp(
                left=_call(ast.Attribute(value=_name(weighted), attr="sum", ctx=ast.Load()), dim=_const(op.seq_dim)),
                op=ast.Div(),
                right=_call(ast.Attribute(value=_name(mask), attr="sum", ctx=ast.Load()), dim=_const(op.seq_dim), keepdim=_const(True)),
            )),
        ]

    # --- SeparateQKVProject ---
    if t == "SeparateQKVProject":
        q_raw = f"_{op.name}_q_raw"
        k_raw = f"_{op.name}_k_raw"
        v_raw = f"_{op.name}_v_raw"
        q_out, k_out, v_out = outs
        # reshape using -1 for batch*seq: [B*S, H, D] then unflatten
        # simpler: use reshape(-1, S, H, D) — but we don't know S statically.
        # cleanest: project → view with known last two dims, keep batch+seq as-is
        # emit: q = self.name_q(x).unflatten(-1, (num_heads, head_dim))
        return [
            _assign([q_raw], _call(_self_attr(f"{op.name}_q"), _name(ins[0]))),
            _assign([k_raw], _call(_self_attr(f"{op.name}_k"), _name(ins[0]))),
            _assign([v_raw], _call(_self_attr(f"{op.name}_v"), _name(ins[0]))),
            _assign([q_out], _call(_attr(q_raw, "unflatten"), _const(-1),
                ast.Tuple(elts=[_const(op.num_heads), _const(op.head_dim)], ctx=ast.Load()))),
            _assign([k_out], _call(_attr(k_raw, "unflatten"), _const(-1),
                ast.Tuple(elts=[_const(op.num_kv_heads), _const(op.head_dim)], ctx=ast.Load()))),
            _assign([v_out], _call(_attr(v_raw, "unflatten"), _const(-1),
                ast.Tuple(elts=[_const(op.num_kv_heads), _const(op.head_dim)], ctx=ast.Load()))),
        ]

    # --- GQAAttention ---
    if t == "GQAAttention":
        q, k, v, mask = ins
        scale = op.scale if op.scale is not None else op.head_dim ** -0.5
        n_rep = op.num_heads // op.num_kv_heads
        k_rep = f"_{op.name}_k_rep"
        v_rep = f"_{op.name}_v_rep"
        raw        = f"_{op.name}_raw"
        transposed = f"_{op.name}_t"
        contiguous = f"_{op.name}_c"
        stmts = []
        if n_rep > 1:
            # repeat_interleave K and V along heads dim
            stmts += [
                _assign([k_rep], _call(
                    _attr(k, "repeat_interleave"),
                    _const(n_rep), dim=_const(1),
                )),
                _assign([v_rep], _call(
                    _attr(v, "repeat_interleave"),
                    _const(n_rep), dim=_const(1),
                )),
            ]
            k_in, v_in = k_rep, v_rep
        else:
            k_in, v_in = k, v
        stmts += [
            _assign([raw], _sdpa_call(q, k_in, v_in, mask, dropout=op.dropout, scale=scale,
                                      is_causal=op.is_causal, ctx=ctx)),
            _assign([transposed], _call(_attr(raw, "transpose"), _const(1), _const(2))),
            _assign([contiguous], _call(_attr(transposed, "contiguous"))),
            _assign(outs, _call(_attr(contiguous, "flatten"), _const(2))),
        ]
        return stmts

    # --- CausalMask ---
    if t == "CausalMask":
        x   = ins[0]
        seq = f"_{op.name}_seq"
        inf = f"_{op.name}_full"
        return [
            # seq = x.size(1)
            _assign([seq], _call(
                ast.Attribute(value=_name(x), attr="size", ctx=ast.Load()),
                _const(1),
            )),
            _assign([inf], _call(
                _attr("torch", "full"),
                ast.Tuple(elts=[_const(1), _const(1), _name(seq), _name(seq)], ctx=ast.Load()),
                _const(float("-inf")),
                device=ast.Attribute(value=_name(x), attr="device", ctx=ast.Load()),
                dtype=ast.Attribute(value=_name(x), attr="dtype", ctx=ast.Load()),
            )),
            _assign(outs, _call(_attr("torch", "triu"), _name(inf), diagonal=_const(1))),
        ]

    # --- Attention ops ---
    if t == "RoPEEmbedding":
        # emit: cos, sin = _rope_embed(position_ids, head_dim, theta)
        return assign(_call(
            _name("_rope_embed"),
            _name(ins[1]),   # position_ids
            _const(op.head_dim),
            _const(op.rope_theta),
        ))

    if t == "ApplyRoPE":
        q, k, cos, sin = ins
        return assign(_call(_name("_apply_rope"), _name(q), _name(k), _name(cos), _name(sin)))

    if t in ("FullAttention", "SlidingWindowAttention"):
        q, k, v, mask = ins
        scale = op.scale if op.scale is not None else op.head_dim ** -0.5
        # sdpa output: [B, H, S, D]
        raw        = f"_{op.name}_raw"
        transposed = f"_{op.name}_t"
        contiguous = f"_{op.name}_c"
        return [
            _assign([raw], _sdpa_call(q, k, v, mask, dropout=op.dropout, scale=scale,
                                      is_causal=getattr(op, "is_causal", False), ctx=ctx)),
            # [B, H, S, D] → [B, S, H, D]
            _assign([transposed], _call(_attr(raw, "transpose"), _const(1), _const(2))),
            # contiguous before flatten
            _assign([contiguous], _call(_attr(transposed, "contiguous"))),
            # [B, S, H, D] → [B, S, H*D]
            _assign(outs, _call(_attr(contiguous, "flatten"), _const(2))),
        ]

    # --- Loss ops ---
    if t == "CrossEntropyLoss":
        return assign(_call(
            _attr("F", "cross_entropy"),
            _name(ins[0]), _name(ins[1]),
            ignore_index=_const(op.ignore_index),
        ))

    if t == "MSELoss":
        return assign(_call(_attr("F", "mse_loss"), _name(ins[0]), _name(ins[1])))

    if t == "BCEWithLogitsLoss":
        return assign(_call(_attr("F", "binary_cross_entropy_with_logits"),
                            _name(ins[0]), _name(ins[1])))

    # --- Control flow ---
    if t == "If":
        true_stmts  = _forward_stmts(op.true_branch, ctx)
        false_stmts = _forward_stmts(op.false_branch, ctx)
        # remap branch output names to parent output names
        for branch_stmts, branch in [(true_stmts, op.true_branch), (false_stmts, op.false_branch)]:
            if branch.outputs:
                last = branch_stmts[-1]
                if isinstance(last, ast.Assign):
                    last.targets = [ast.Tuple(
                        elts=[ast.Name(id=o, ctx=ast.Store()) for o in outs],
                        ctx=ast.Store(),
                    ) if len(outs) > 1 else ast.Name(id=outs[0], ctx=ast.Store())]
        return [ast.If(
            test=_name(ins[0]),
            body=true_stmts or [ast.Pass()],
            orelse=false_stmts or [ast.Pass()],
        )]

    if t == "ForLoop":
        start, stop, step = ins[0], ins[1], ins[2]
        iter_var = op.body.inputs[0] if op.body.inputs else "_i"
        body_stmts = _forward_stmts(op.body, ctx)
        # remap loop-carried outputs back to their input names for next iteration
        for i, (lc_in, lc_out) in enumerate(zip(op.loop_carried, op.outputs[:len(op.loop_carried)])):
            body_stmts.append(_assign([lc_in], _name(lc_out)))
        return [ast.For(
            target=ast.Name(id=iter_var, ctx=ast.Store()),
            iter=_call(_name("range"),
                       _name(start), _name(stop), _name(step)),
            body=body_stmts or [ast.Pass()],
            orelse=[],
        )]

    if t == "WhileLoop":
        body_stmts = _forward_stmts(op.body, ctx)
        cond_stmts = _forward_stmts(op.cond_graph, ctx)
        cond_out = op.cond_graph.outputs[0] if op.cond_graph.outputs else ins[0]
        # update loop-carried vars after body
        for lc_in, lc_out in zip(op.loop_carried, op.outputs):
            body_stmts.append(_assign([lc_in], _name(lc_out)))
        # re-evaluate condition at end of body
        body_stmts.extend(cond_stmts)
        return [ast.While(
            test=_name(ins[0]),
            body=body_stmts or [ast.Pass()],
            orelse=[],
        )]

    raise NotImplementedError(f"No PyTorch emitter for op type '{t}'")


# ---------------------------------------------------------------------------
# Rope / attention helpers emitted at module level
# ---------------------------------------------------------------------------

_ROPE_HELPER = textwrap.dedent("""
    def _rope_embed(position_ids, head_dim, theta=10000.0):
        # position_ids: [B, S]
        half = head_dim // 2
        freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32,
                                              device=position_ids.device) / half))
        # [B, S, half]
        t = position_ids.float().unsqueeze(-1) * freq.unsqueeze(0).unsqueeze(0)
        cos = t.cos()
        sin = t.sin()
        # repeat each freq for both halves of head_dim: [B, S, head_dim]
        cos = torch.cat([cos, cos], dim=-1)
        sin = torch.cat([sin, sin], dim=-1)
        return cos, sin

    def _apply_rope(q, k, cos, sin):
        # q, k: [B, H, S, D]   cos, sin: [B, S, R] with R <= D (partial rotary: the
        # first R dims of each head are rotated, the rest pass through)
        def rotate_half(x):
            h = x.shape[-1] // 2
            return torch.cat([-x[..., h:], x[..., :h]], dim=-1)
        def rotate(x):
            r = cos.shape[-1]
            x_rot, x_pass = x[..., :r].float(), x[..., r:]
            # rotate in fp32 for accuracy, then return in the input dtype (bf16/fp16 training)
            out = (x_rot * cos) + (rotate_half(x_rot) * sin)
            return torch.cat([out.to(x.dtype), x_pass], dim=-1)
        # broadcast over heads: [B, 1, S, R]
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        return rotate(q), rotate(k)

    def _with_causal(mask, q, k):
        # merge a causal triangle into an arbitrary (bool or additive) attention mask
        causal = torch.ones(q.size(-2), k.size(-2), dtype=torch.bool, device=q.device).tril()
        if mask.dtype == torch.bool:
            mask = mask & causal
            # a query that may see no key at all (e.g. left padding) would give NaN;
            # let it see itself; it is padding, so nothing else reads its output
            return mask | (~mask.any(-1, keepdim=True) & torch.eye(*causal.shape, dtype=torch.bool, device=q.device))
        return mask.masked_fill(~causal, float("-inf"))
""").strip()


_LINEAR_ATTENTION_HELPER = textwrap.dedent("""
    def _l2norm(x, eps=1e-6):
        return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)

    class _RMSNormUnitOffset(nn.Module):
        # RMSNorm scaled by (1 + weight), computed in float32 (Qwen3-Next / Qwen3.5)
        def __init__(self, dim, eps=1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.zeros(dim))

        def forward(self, x):
            h = x.float()
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
            return (h * (1.0 + self.weight.float())).type_as(x)

    class _GatedRMSNorm(nn.Module):
        # RMSNorm(x) * weight * silu(z)
        def __init__(self, dim, eps=1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x, z):
            dtype = x.dtype
            h = x.float()
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
            h = self.weight * h.to(dtype)
            return (h * F.silu(z.float())).to(dtype)

    class _DeltaGates(nn.Module):
        # g = -exp(A_log) * softplus(a + dt_bias) (log-space decay), beta = sigmoid(b)
        def __init__(self, num_heads):
            super().__init__()
            self.A_log = nn.Parameter(torch.empty(num_heads).uniform_(0, 16).log())
            self.dt_bias = nn.Parameter(torch.ones(num_heads))

        def forward(self, a, b):
            g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
            return g, b.sigmoid()

    def _gated_delta_rule(q, k, v, g, beta, repeats=1, chunk_size=64):
        # Chunked gated delta rule, adapted from Hugging Face transformers'
        # torch_chunk_gated_delta_rule (Apache-2.0).
        # q, k: [B, S, Hk, Dk] (L2-normalised); v: [B, S, Hv, Dv]; g, beta: [B, S, Hv]
        dtype = q.dtype
        if repeats > 1:
            q = q.repeat_interleave(repeats, dim=2)
            k = k.repeat_interleave(repeats, dim=2)
        q, k, v, beta, g = [x.transpose(1, 2).contiguous().float() for x in (q, k, v, beta, g)]
        batch, heads, seq, dk = k.shape
        dv = v.shape[-1]
        pad = (chunk_size - seq % chunk_size) % chunk_size
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        beta, g = F.pad(beta, (0, pad)), F.pad(g, (0, pad))
        total = seq + pad
        q = q * dk ** -0.5
        v_beta = v * beta.unsqueeze(-1)
        k_beta = k * beta.unsqueeze(-1)
        q, k, v, k_beta, v_beta = (x.reshape(batch, heads, -1, chunk_size, x.shape[-1])
                                   for x in (q, k, v, k_beta, v_beta))
        g = g.reshape(batch, heads, -1, chunk_size).cumsum(dim=-1)
        upper = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=0)
        decay = (g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float().tril()
        attn = -((k_beta @ k.transpose(-1, -2)) * decay).masked_fill(upper, 0)
        for i in range(1, chunk_size):
            row = attn[..., i, :i].clone()
            sub = attn[..., :i, :i].clone()
            attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
        attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
        v = attn @ v_beta
        k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
        state = torch.zeros(batch, heads, dk, dv, dtype=v.dtype, device=v.device)
        out = torch.zeros_like(v)
        for i in range(total // chunk_size):
            q_i, k_i, v_i = q[:, :, i], k[:, :, i], v[:, :, i]
            a_i = q_i @ k_i.transpose(-1, -2) * decay[:, :, i]   # decay is lower-triangular
            v_new = v_i - k_cumdecay[:, :, i] @ state
            out[:, :, i] = (q_i * g[:, :, i, :, None].exp()) @ state + a_i @ v_new
            state = (state * g[:, :, i, -1, None, None].exp()
                     + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new)
        out = out.reshape(batch, heads, -1, dv)[:, :, :seq]
        return out.transpose(1, 2).contiguous().to(dtype)
""").strip()

_LINEAR_ATTENTION_OPS = {"L2Norm", "CausalConv1d", "DeltaGates", "GatedDeltaRule", "GatedRMSNorm"}

_MOE_HELPER = textwrap.dedent("""
    class _SparseMoE(nn.Module):
        # Top-k routed SwiGLU experts; the expert loop follows Hugging Face
        # transformers' Qwen3-MoE experts (Apache-2.0)
        def __init__(self, hidden, inter, num_experts, top_k, init_std=0.02):
            super().__init__()
            self.top_k = top_k
            self.router_weight = nn.Parameter(torch.empty(num_experts, hidden).normal_(0, init_std))
            self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * inter, hidden).normal_(0, init_std))
            self.down_proj = nn.Parameter(torch.empty(num_experts, hidden, inter).normal_(0, init_std))

        def forward(self, x):
            shape = x.shape
            x = x.reshape(-1, shape[-1])
            logits = F.linear(x, self.router_weight)
            probs = logits.softmax(-1, dtype=torch.float)
            weights, experts = probs.topk(self.top_k, dim=-1)
            weights = (weights / weights.sum(-1, keepdim=True)).to(logits.dtype)
            out = torch.zeros_like(x)
            for e in torch.unique(experts).tolist():
                token, slot = torch.where(experts == e)
                gate, up = F.linear(x[token], self.gate_up_proj[e]).chunk(2, dim=-1)
                h = F.linear(F.silu(gate) * up, self.down_proj[e]) * weights[token, slot, None]
                out.index_add_(0, token, h.to(out.dtype))
            return out.reshape(shape), logits.reshape(*shape[:-1], -1)

    def _load_balancing_loss(router_logits, num_experts, top_k, attention_mask=None):
        # Switch Transformer auxiliary loss, as in Hugging Face transformers'
        # load_balancing_loss_func: over all layers' tokens, E * sum_e(f_e * P_e)
        logits = torch.cat([x.reshape(-1, num_experts) for x in router_logits], dim=0)
        probs = logits.float().softmax(-1)
        _, selected = probs.topk(top_k, dim=-1)
        expert_mask = F.one_hot(selected, num_experts).float()        # [tokens, k, E]
        if attention_mask is None:
            tokens_per_expert = expert_mask.mean(0)
            prob_per_expert = probs.mean(0)
        else:
            m = attention_mask.reshape(-1).float().repeat(len(router_logits))
            tokens_per_expert = (expert_mask * m[:, None, None]).sum(0) / m.sum()
            prob_per_expert = (probs * m[:, None]).sum(0) / m.sum()
        return (tokens_per_expert * prob_per_expert.unsqueeze(0)).sum() * num_experts
""").strip()

_PADDING_HELPER = textwrap.dedent("""
    def _padding_mask(attention_mask):
        # [B, S] (1 = token) → boolean [B, 1, 1, S], True where a key may be attended
        return attention_mask.bool()[:, None, None, :]

    def _mask_padding(x, attention_mask):
        return (x * attention_mask[:, :, None]).to(x.dtype)
""").strip()


_VISION_HELPER = textwrap.dedent("""
    class _PatchEmbed(nn.Module):
        # Conv3d with stride == kernel over flattened patches [N, C * T * P * P]
        def __init__(self, in_channels, temporal_patch_size, patch_size, embed_dim, init_std=0.02):
            super().__init__()
            self.kernel = (in_channels, temporal_patch_size, patch_size, patch_size)
            self.weight = nn.Parameter(torch.empty(embed_dim, *self.kernel).normal_(0, init_std))
            self.bias = nn.Parameter(torch.zeros(embed_dim))

        def forward(self, x):
            x = x.to(self.weight.dtype).view(-1, *self.kernel)
            return F.conv3d(x, self.weight, self.bias, stride=self.kernel[1:]).view(x.size(0), -1)

    class _WeightedEmbedding(nn.Module):
        # sum_k weights[k, n] * weight[indices[k, n]]
        def __init__(self, num_embeddings, embedding_dim, init_std=0.02):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim).normal_(0, init_std))

        def forward(self, indices, weights):
            return (F.embedding(indices, self.weight) * weights[..., None].to(self.weight.dtype)).sum(0)

    def _segment_mask(segment_ids):
        # [N] → bool [1, 1, N, N]: attend only within the same segment
        return (segment_ids[:, None] == segment_ids[None, :])[None, None]

    def _scatter_embeddings(x, input_ids, features, token_ids):
        mask = torch.isin(input_ids, torch.tensor(token_ids, device=input_ids.device))[..., None].expand_as(x)
        return x.masked_scatter(mask, features.to(x.dtype))

    def _mrope_embed(position_ids, head_dim, theta, mrope_section):
        # position_ids [3, B, S] → cos, sin [B, S, head_dim]; frequencies interleaved
        # across the (t, h, w) axes: THWTHW...TT
        half = head_dim // 2
        freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32,
                                              device=position_ids.device) / half))
        axis = torch.zeros(half, dtype=torch.long, device=position_ids.device)
        for a in (1, 2):
            axis[a:3 * mrope_section[a]:3] = a
        pos = position_ids.float()[axis, :, :].permute(1, 2, 0)      # [B, S, half]
        t = pos * freq
        t = torch.cat([t, t], dim=-1)
        return t.cos(), t.sin()

    def _vision_rope_embed(position_ids, head_dim, theta):
        # position_ids [N, 2] (row, col) → cos, sin [1, N, head_dim]
        quarter = head_dim // 4
        freq = 1.0 / (theta ** (torch.arange(0, 2 * quarter, 2, dtype=torch.float32,
                                              device=position_ids.device) / (2 * quarter)))
        t = (position_ids.float()[..., None] * freq).flatten(1)       # [N, head_dim / 2]
        t = torch.cat([t, t], dim=-1)[None]
        return t.cos(), t.sin()
""").strip()

_VISION_OPS = {"PatchEmbed", "WeightedEmbedding", "SegmentMask", "ScatterEmbeddings",
               "MRoPEEmbedding", "VisionRoPEEmbedding"}


def _op_types(graph: Graph) -> set[str]:
    found = set()
    for op in graph.ops:
        found.add(type(op).__name__)
        if type(op).__name__ == "RMSNorm" and getattr(op, "unit_offset", False):
            found.add("RMSNormUnitOffset")
        for attr in ("true_branch", "false_branch", "body", "cond_graph"):
            sub = getattr(op, attr, None)
            if isinstance(sub, Graph):
                found |= _op_types(sub)
    return found


# ---------------------------------------------------------------------------
# Top-level emit
# ---------------------------------------------------------------------------

def emit(graph: Graph, *, class_name: Optional[str] = None) -> str:
    """
    Emit a self-contained Python source file containing an nn.Module.

    Args:
        graph:      the IR graph to compile
        class_name: name for the generated class (defaults to graph.name)

    Returns:
        Python source as a string
    """
    class_name = class_name or graph.name.replace("-", "_").replace(" ", "_")

    # --- __init__ body ---
    init_body: list[ast.stmt] = [
        ast.Expr(value=_call(_attr("super()", "__init__"))),
    ]
    def _collect_init_stmts(ops):
        stmts = []
        for op in ops:
            if isinstance(op, O.SeparateQKVProject):
                nn = lambda cls, *a, **kw: _call(_attr("nn", cls), *a, **kw)
                stmts.append(_self_assign(f"{op.name}_q", nn("Linear",
                    _const(op.hidden_size), _const(op.num_heads * op.head_dim), bias=_bool(op.bias))))
                stmts.append(_self_assign(f"{op.name}_k", nn("Linear",
                    _const(op.hidden_size), _const(op.num_kv_heads * op.head_dim), bias=_bool(op.bias))))
                stmts.append(_self_assign(f"{op.name}_v", nn("Linear",
                    _const(op.hidden_size), _const(op.num_kv_heads * op.head_dim), bias=_bool(op.bias))))
            else:
                s = _init_stmt(op)
                if s:
                    stmts.append(s)
            # recurse into subgraph ops for control flow
            if isinstance(op, O.If):
                stmts.extend(_collect_init_stmts([*op.true_branch.ops, *op.false_branch.ops]))
            if isinstance(op, (O.ForLoop, O.WhileLoop)):
                stmts.extend(_collect_init_stmts(op.body.ops))
        return stmts

    init_body.extend(_collect_init_stmts(graph.ops))

    # --- forward body ---
    fwd_args = [ast.arg(arg="self")] + [
        ast.arg(arg=inp) for inp in graph.inputs
    ]
    # local aliases for F functions used in forward
    fwd_body: list[ast.stmt] = [
        _assign(["F_gelu"],    _attr("F", "gelu")),
        _assign(["F_silu"],    _attr("F", "silu")),
        _assign(["F_softmax"], _attr("F", "softmax")),
        _assign(["torch_gather"], _attr("torch", "gather")),
    ]
    fwd_body.extend(_forward_stmts(graph, {"causal_masks": _causal_mask_values(graph)}))
    # return statement
    if graph.outputs:
        if len(graph.outputs) == 1:
            ret_val: ast.expr = _name(graph.outputs[0])
        else:
            ret_val = ast.Tuple(
                elts=[_name(o) for o in graph.outputs], ctx=ast.Load()
            )
        fwd_body.append(ast.Return(value=ret_val))

    # --- class definition ---
    cls = ast.ClassDef(
        name=class_name,
        bases=[_attr("nn", "Module")],
        keywords=[],
        body=[
            ast.FunctionDef(
                name="__init__",
                args=ast.arguments(
                    posonlyargs=[], args=[ast.arg(arg="self")],
                    vararg=None, kwonlyargs=[], kw_defaults=[],
                    kwarg=None, defaults=[],
                ),
                body=init_body,
                decorator_list=[],
                returns=None,
            ),
            ast.FunctionDef(
                name="forward",
                args=ast.arguments(
                    posonlyargs=[], args=fwd_args,
                    vararg=None, kwonlyargs=[], kw_defaults=[],
                    kwarg=None, defaults=[],
                ),
                body=fwd_body,
                decorator_list=[],
                returns=None,
            ),
        ],
        decorator_list=[],
    )

    module = ast.Module(
        body=[cls],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)

    imports = textwrap.dedent("""\
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    """)

    helpers = [_ROPE_HELPER]
    types = _op_types(graph)
    if types & (_LINEAR_ATTENTION_OPS | {"RMSNormUnitOffset"}):
        helpers.append(_LINEAR_ATTENTION_HELPER)
    if types & {"SparseMoE", "LoadBalancingLoss"}:
        helpers.append(_MOE_HELPER)
    if types & {"PaddingMask", "MaskPadding"}:
        helpers.append(_PADDING_HELPER)
    if types & _VISION_OPS:
        helpers.append(_VISION_HELPER)
    return imports + "\n\n" + "\n\n\n".join(helpers) + "\n\n\n" + ast.unparse(module) + "\n"
