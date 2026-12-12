"""PyTorch lowering of mixture-of-experts ops."""
from __future__ import annotations

import ast
import textwrap

from ._ast import _call, _const, _name, _self_assign, _self_attr
from .registry import assign, forward, helper, module_init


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

helper(_MOE_HELPER, "SparseMoE", "LoadBalancingLoss")


@module_init("SparseMoE")
def _sparse_moe_init(op):
    return _self_assign(op.name, _call(
        _name("_SparseMoE"), _const(op.hidden_size), _const(op.intermediate_size),
        _const(op.num_experts), _const(op.top_k), init_std=_const(op.init_std)))


@forward("SparseMoE")
def _sparse_moe(op, ctx: dict):
    return assign(op, _call(_self_attr(op.name), _name(op.inputs[0])))


@forward("LoadBalancingLoss")
def _load_balancing_loss(op, ctx: dict):
    logits = op.inputs[:-1] if op.masked else op.inputs
    kw = dict(num_experts=_const(op.num_experts), top_k=_const(op.top_k))
    if op.masked:
        kw["attention_mask"] = _name(op.inputs[-1])
    return assign(op, _call(_name("_load_balancing_loss"),
                        ast.List(elts=[_name(x) for x in logits], ctx=ast.Load()), **kw))
