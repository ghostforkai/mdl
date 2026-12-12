"""PyTorch lowering of attention: RoPE, Q/K/V projections, scaled_dot_product_attention, masks."""
from __future__ import annotations

import ast
import textwrap

from ._ast import _assign, _attr, _bool, _call, _const, _name, _self_assign, _self_attr
from .registry import assign, forward, helper, module_init, _nn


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

helper(_ROPE_HELPER)   # always emitted


@module_init("QKVProject")
def _qkv_project_init(op):
    # fused qkv: Linear(hidden, 3*num_heads*head_dim)
    return _self_assign(op.name, _nn("Linear",
        _const(op.hidden_size),
        _const(3 * op.num_heads * op.head_dim),
        bias=_bool(op.bias),
    ))


@module_init("SeparateQKVProject")
def _separate_qkv_project_init(op):
    # three modules: name_q, name_k, name_v
    return [
        _self_assign(f"{op.name}_q", _nn("Linear",
            _const(op.hidden_size), _const(op.num_heads * op.head_dim), bias=_bool(op.bias))),
        _self_assign(f"{op.name}_k", _nn("Linear",
            _const(op.hidden_size), _const(op.num_kv_heads * op.head_dim), bias=_bool(op.bias))),
        _self_assign(f"{op.name}_v", _nn("Linear",
            _const(op.hidden_size), _const(op.num_kv_heads * op.head_dim), bias=_bool(op.bias))),
    ]


@forward("QKVProject")
def _qkv_project(op, ctx: dict):
    # raw: [B, S, 3*H*D]
    # → view [B, S, 3, H, D]
    # → unbind dim 2 → q, k, v each [B, S, H, D]
    raw     = f"_{op.name}_raw"
    viewed  = f"_{op.name}_v"
    q, k, v = op.outputs
    return [
        _assign([raw],    _call(_self_attr(op.name), _name(op.inputs[0]))),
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


@forward("MRoPEEmbedding")
def _mrope_embedding(op, ctx: dict):
    return assign(op, _call(_name("_mrope_embed"), _name(op.inputs[0]), _const(op.head_dim),
                        _const(op.rope_theta),
                        ast.Tuple(elts=[_const(n) for n in op.mrope_section], ctx=ast.Load())))


@forward("VisionRoPEEmbedding")
def _vision_rope_embedding(op, ctx: dict):
    return assign(op, _call(_name("_vision_rope_embed"), _name(op.inputs[0]), _const(op.head_dim),
                        _const(op.rope_theta)))


@forward("SeparateQKVProject")
def _separate_qkv_project(op, ctx: dict):
    q_raw = f"_{op.name}_q_raw"
    k_raw = f"_{op.name}_k_raw"
    v_raw = f"_{op.name}_v_raw"
    q_out, k_out, v_out = op.outputs
    # reshape using -1 for batch*seq: [B*S, H, D] then unflatten
    # simpler: use reshape(-1, S, H, D) — but we don't know S statically.
    # cleanest: project → view with known last two dims, keep batch+seq as-is
    # emit: q = self.name_q(x).unflatten(-1, (num_heads, head_dim))
    return [
        _assign([q_raw], _call(_self_attr(f"{op.name}_q"), _name(op.inputs[0]))),
        _assign([k_raw], _call(_self_attr(f"{op.name}_k"), _name(op.inputs[0]))),
        _assign([v_raw], _call(_self_attr(f"{op.name}_v"), _name(op.inputs[0]))),
        _assign([q_out], _call(_attr(q_raw, "unflatten"), _const(-1),
            ast.Tuple(elts=[_const(op.num_heads), _const(op.head_dim)], ctx=ast.Load()))),
        _assign([k_out], _call(_attr(k_raw, "unflatten"), _const(-1),
            ast.Tuple(elts=[_const(op.num_kv_heads), _const(op.head_dim)], ctx=ast.Load()))),
        _assign([v_out], _call(_attr(v_raw, "unflatten"), _const(-1),
            ast.Tuple(elts=[_const(op.num_kv_heads), _const(op.head_dim)], ctx=ast.Load()))),
    ]


@forward("GQAAttention")
def _gqa_attention(op, ctx: dict):
    q, k, v, mask = op.inputs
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
        _assign(op.outputs, _call(_attr(contiguous, "flatten"), _const(2))),
    ]
    return stmts


@forward("CausalMask")
def _causal_mask(op, ctx: dict):
    x   = op.inputs[0]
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
        _assign(op.outputs, _call(_attr("torch", "triu"), _name(inf), diagonal=_const(1))),
    ]


@forward("RoPEEmbedding")
def _rope_embedding(op, ctx: dict):
    # emit: cos, sin = _rope_embed(position_ids, head_dim, theta)
    return assign(op, _call(
        _name("_rope_embed"),
        _name(op.inputs[1]),   # position_ids
        _const(op.head_dim),
        _const(op.rope_theta),
    ))


@forward("ApplyRoPE")
def _apply_rope(op, ctx: dict):
    q, k, cos, sin = op.inputs
    return assign(op, _call(_name("_apply_rope"), _name(q), _name(k), _name(cos), _name(sin)))


@forward("FullAttention", "SlidingWindowAttention")
def _full_or_sliding_attention(op, ctx: dict):
    q, k, v, mask = op.inputs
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
        _assign(op.outputs, _call(_attr(contiguous, "flatten"), _const(2))),
    ]
