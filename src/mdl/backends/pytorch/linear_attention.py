"""PyTorch lowering of Gated DeltaNet linear attention."""
from __future__ import annotations

import ast
import textwrap

from ._ast import _assign, _attr, _attr_expr, _bool, _call, _const, _name, _self_assign, _self_attr
from .registry import assign, forward, helper, module_init, _nn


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

# _RMSNormUnitOffset lives here too: RMSNorm(unit_offset=True) asks for it as "RMSNormUnitOffset"
helper(_LINEAR_ATTENTION_HELPER, "L2Norm", "CausalConv1d", "DeltaGates", "GatedDeltaRule", "GatedRMSNorm",
       "RMSNormUnitOffset")


@module_init("CausalConv1d")
def _causal_conv1d_init(op):
    # depthwise; left padding of kernel_size - 1, the extra right outputs are dropped in forward
    return _self_assign(op.name, _nn("Conv1d",
        _const(op.channels), _const(op.channels), _const(op.kernel_size),
        groups=_const(op.channels), padding=_const(op.kernel_size - 1), bias=_bool(False),
    ))


@module_init("DeltaGates")
def _delta_gates_init(op):
    return _self_assign(op.name, _call(_name("_DeltaGates"), _const(op.num_heads)))


@module_init("GatedRMSNorm")
def _gated_rms_norm_init(op):
    return _self_assign(op.name, _call(
        _name("_GatedRMSNorm"), _const(op.normalized_dim), eps=_const(op.eps)))


@forward("CausalConv1d")
def _causal_conv1d(op, ctx: dict):
    # [B, S, C] → conv over S → keep the first S outputs (causal) → [B, S, C]
    conv = f"_{op.name}_out"
    return [
        _assign([conv], _call(_self_attr(op.name), _call(_attr(op.inputs[0], "transpose"), _const(1), _const(2)))),
        _assign(op.outputs, _call(
            _attr_expr(ast.Subscript(
                value=_name(conv),
                slice=ast.Tuple(elts=[ast.Constant(value=Ellipsis),
                                      ast.Slice(upper=_call(_attr(op.inputs[0], "size"), _const(1)))],
                                ctx=ast.Load()),
                ctx=ast.Load()), "transpose"),
            _const(1), _const(2))),
    ]


@forward("DeltaGates")
def _delta_gates(op, ctx: dict):
    return assign(op, _call(_self_attr(op.name), _name(op.inputs[0]), _name(op.inputs[1])))


@forward("GatedDeltaRule")
def _gated_delta_rule(op, ctx: dict):
    return assign(op, _call(_name("_gated_delta_rule"), *[_name(x) for x in op.inputs],
                        repeats=_const(op.num_v_heads // op.num_k_heads)))


@forward("GatedRMSNorm")
def _gated_rms_norm(op, ctx: dict):
    return assign(op, _call(_self_attr(op.name), _name(op.inputs[0]), _name(op.inputs[1])))
