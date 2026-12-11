"""
Qwen3.5 text models as mdl graphs: dense, and mixture-of-experts (Qwen3.5-MoE).

Layers alternate between Gated DeltaNet linear attention and gated full attention
(three linear layers, then one full layer, by default). Every layer is pre-norm with
a residual connection and a SwiGLU MLP.

    full attention    q_proj → (query, gate) per head; q/k RMSNorm; partial RoPE;
                      causal GQA; output * sigmoid(gate); o_proj
    linear attention  in_proj_qkv → causal depthwise conv → SiLU → split q/k/v;
                      L2-normalised q/k; per-head decay and beta; gated delta rule;
                      RMSNorm gated by silu(z); out_proj

MoE models replace every MLP with top-k routed SwiGLU experts plus a shared expert
gated by sigmoid(shared_expert_gate(x)). With `output_router_logits` the graph also
returns the load-balancing auxiliary loss for training (see `causal_lm_loss`).

With `attention_mask=True` the graph takes a third input, attention_mask [B, S]
(1 = token, 0 = padding), and handles padding as transformers does: attention
ignores padding keys, linear-attention layers zero padding tokens, and the auxiliary
loss leaves padding out. Logits at padding positions are meaningless.

Norms scale by (1 + weight). For text-only input Qwen3.5's 3D "interleaved MRoPE"
reduces to ordinary RoPE (all three position streams are equal), which is what this
graph uses, on the first `partial_rotary_factor` of each head.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..ir.graph import Graph, GraphBuilder


@dataclass
class Qwen35Config:
    vocab_size: int = 248320
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 32
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    partial_rotary_factor: float = 0.25
    max_position_embeddings: int = 32768
    attention_bias: bool = False
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    layer_types: Optional[list[str]] = None   # "linear_attention" | "full_attention" per layer
    full_attention_interval: int = 4
    tie_word_embeddings: bool = False
    # mixture of experts (num_experts = 0: dense MLP)
    num_experts: int = 0
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    output_router_logits: bool = False      # also output the load-balancing loss
    router_aux_loss_coef: float = 0.001
    initializer_range: float = 0.02

    def __post_init__(self):
        if self.layer_types is None:
            self.layer_types = [
                "full_attention" if (i + 1) % self.full_attention_interval == 0 else "linear_attention"
                for i in range(self.num_hidden_layers)
            ]
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(f"{len(self.layer_types)} layer_types for {self.num_hidden_layers} layers")

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)


def _full_attention(b: GraphBuilder, x: str, pfx: str, cfg: Qwen35Config, mask: str) -> str:
    H, KV, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim

    # q_proj produces [query | gate] interleaved per head: view as [B, S, H, 2D] and split
    qg = b.linear(x, in_features=cfg.hidden_size, out_features=H * D * 2,
                  bias=cfg.attention_bias, name=f"{pfx}_q_proj")
    qg = b.reshape(qg, shape=("B", "S", H, 2 * D), name=f"{pfx}_q_heads")
    q, gate = b.chunk(qg, chunks=2, dim=-1, name=f"{pfx}_q_gate")
    gate = b.reshape(gate, shape=("B", "S", H * D), name=f"{pfx}_gate_flat")

    k = b.linear(x, in_features=cfg.hidden_size, out_features=KV * D,
                 bias=cfg.attention_bias, name=f"{pfx}_k_proj")
    k = b.reshape(k, shape=("B", "S", KV, D), name=f"{pfx}_k_heads")
    v = b.linear(x, in_features=cfg.hidden_size, out_features=KV * D,
                 bias=cfg.attention_bias, name=f"{pfx}_v_proj")
    v = b.reshape(v, shape=("B", "S", KV, D), name=f"{pfx}_v_heads")

    q = b.rms_norm(q, normalized_dim=D, eps=cfg.rms_norm_eps, unit_offset=True, name=f"{pfx}_q_norm")
    k = b.rms_norm(k, normalized_dim=D, eps=cfg.rms_norm_eps, unit_offset=True, name=f"{pfx}_k_norm")

    q = b.transpose(q, dim0=1, dim1=2, name=f"{pfx}_q_t")
    k = b.transpose(k, dim0=1, dim1=2, name=f"{pfx}_k_t")
    v = b.transpose(v, dim0=1, dim1=2, name=f"{pfx}_v_t")

    cos, sin = b.rope_embedding(x, "position_ids", head_dim=cfg.rotary_dim,
                                max_seq_len=cfg.max_position_embeddings,
                                rope_theta=cfg.rope_theta, name=f"{pfx}_rope")
    q, k = b.apply_rope(q, k, cos, sin, name=f"{pfx}_apply_rope")

    attn = b.gqa_attention(q, k, v, mask, num_heads=H, num_kv_heads=KV, head_dim=D,
                           is_causal=True, name=f"{pfx}_attn")
    attn = b.mul(attn, b.sigmoid(gate, name=f"{pfx}_attn_gate"), name=f"{pfx}_gated")
    return b.linear(attn, in_features=H * D, out_features=cfg.hidden_size,
                    bias=cfg.attention_bias, name=f"{pfx}_o_proj")


def _linear_attention(b: GraphBuilder, x: str, pfx: str, cfg: Qwen35Config,
                      attention_mask: Optional[str]) -> str:
    if attention_mask is not None:
        x = b.mask_padding(x, attention_mask, name=f"{pfx}_unpad")
    HK, HV = cfg.linear_num_key_heads, cfg.linear_num_value_heads
    DK, DV = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    key_dim, value_dim = HK * DK, HV * DV
    conv_dim = 2 * key_dim + value_dim

    mixed = b.linear(x, in_features=cfg.hidden_size, out_features=conv_dim, bias=False,
                     name=f"{pfx}_in_proj_qkv")
    mixed = b.causal_conv1d(mixed, channels=conv_dim, kernel_size=cfg.linear_conv_kernel_dim,
                            name=f"{pfx}_conv")
    mixed = b.silu(mixed, name=f"{pfx}_conv_act")
    q, k, v = b.split(mixed, sizes=(key_dim, key_dim, value_dim), dim=-1, name=f"{pfx}_qkv")
    q = b.reshape(q, shape=("B", "S", HK, DK), name=f"{pfx}_q_heads")
    k = b.reshape(k, shape=("B", "S", HK, DK), name=f"{pfx}_k_heads")
    v = b.reshape(v, shape=("B", "S", HV, DV), name=f"{pfx}_v_heads")
    q = b.l2_norm(q, name=f"{pfx}_q_l2")
    k = b.l2_norm(k, name=f"{pfx}_k_l2")

    z = b.linear(x, in_features=cfg.hidden_size, out_features=value_dim, bias=False,
                 name=f"{pfx}_in_proj_z")
    z = b.reshape(z, shape=("B", "S", HV, DV), name=f"{pfx}_z_heads")
    a = b.linear(x, in_features=cfg.hidden_size, out_features=HV, bias=False, name=f"{pfx}_in_proj_a")
    beta_in = b.linear(x, in_features=cfg.hidden_size, out_features=HV, bias=False, name=f"{pfx}_in_proj_b")
    g, beta = b.delta_gates(a, beta_in, num_heads=HV, name=f"{pfx}_gates")

    o = b.gated_delta_rule(q, k, v, g, beta, num_k_heads=HK, num_v_heads=HV,
                           k_head_dim=DK, v_head_dim=DV, name=f"{pfx}_delta")
    o = b.gated_rms_norm(o, z, normalized_dim=DV, eps=cfg.rms_norm_eps, name=f"{pfx}_norm")
    o = b.reshape(o, shape=("B", "S", value_dim), name=f"{pfx}_out_flat")
    return b.linear(o, in_features=value_dim, out_features=cfg.hidden_size, bias=False,
                    name=f"{pfx}_out_proj")


def _swiglu(b: GraphBuilder, x: str, pfx: str, hidden: int, inter: int) -> str:
    gate = b.linear(x, in_features=hidden, out_features=inter, bias=False, name=f"{pfx}_gate_proj")
    gate = b.silu(gate, name=f"{pfx}_gate_act")
    up = b.linear(x, in_features=hidden, out_features=inter, bias=False, name=f"{pfx}_up_proj")
    return b.linear(b.mul(gate, up, name=f"{pfx}_swiglu"), in_features=inter,
                    out_features=hidden, bias=False, name=f"{pfx}_down_proj")


def _moe(b: GraphBuilder, x: str, pfx: str, cfg: Qwen35Config) -> tuple[str, str]:
    """Routed experts + sigmoid-gated shared expert. Returns (output, router_logits)."""
    routed, router_logits = b.sparse_moe(
        x, hidden_size=cfg.hidden_size, intermediate_size=cfg.moe_intermediate_size,
        num_experts=cfg.num_experts, top_k=cfg.num_experts_per_tok,
        init_std=cfg.initializer_range, name=f"{pfx}_moe")
    shared = _swiglu(b, x, f"{pfx}_shared", cfg.hidden_size, cfg.shared_expert_intermediate_size)
    shared_gate = b.linear(x, in_features=cfg.hidden_size, out_features=1, bias=False,
                           name=f"{pfx}_shared_expert_gate")
    shared_gate = b.sigmoid(shared_gate, name=f"{pfx}_shared_expert_gate_act")
    shared = b.mul(shared, shared_gate, name=f"{pfx}_shared_gated")
    return b.add(routed, shared, name=f"{pfx}_mlp"), router_logits


def _decoder_layer(b: GraphBuilder, hidden: str, i: int, cfg: Qwen35Config, mask: str,
                   attention_mask: Optional[str]) -> tuple[str, Optional[str]]:
    """Returns (hidden, router_logits or None)."""
    pfx = f"layer{i}"
    normed = b.rms_norm(hidden, normalized_dim=cfg.hidden_size, eps=cfg.rms_norm_eps,
                        unit_offset=True, name=f"{pfx}_input_norm")
    if cfg.layer_types[i] == "full_attention":
        mixed = _full_attention(b, normed, pfx, cfg, mask)
    else:
        mixed = _linear_attention(b, normed, pfx, cfg, attention_mask)
    hidden = b.add(hidden, mixed, name=f"{pfx}_res1")

    normed = b.rms_norm(hidden, normalized_dim=cfg.hidden_size, eps=cfg.rms_norm_eps,
                        unit_offset=True, name=f"{pfx}_post_norm")
    router_logits = None
    if cfg.num_experts:
        mlp, router_logits = _moe(b, normed, pfx, cfg)
    else:
        mlp = _swiglu(b, normed, pfx, cfg.hidden_size, cfg.intermediate_size)
    return b.add(hidden, mlp, name=f"{pfx}_res2"), router_logits


def build_qwen3_5_for_causal_lm(cfg: Optional[Qwen35Config] = None, *,
                                attention_mask: bool = False) -> Graph:
    """Inputs: input_ids, position_ids [, attention_mask]. Outputs: logits
    [, aux_loss when cfg.num_experts and cfg.output_router_logits]."""
    cfg = cfg or Qwen35Config()
    b = GraphBuilder("Qwen3.5-MoE-CausalLM" if cfg.num_experts else "Qwen3.5-CausalLM")
    input_ids = b.input("input_ids")
    b.input("position_ids")
    pad = b.input("attention_mask") if attention_mask else None

    x = b.embedding(input_ids, vocab_size=cfg.vocab_size, embedding_dim=cfg.hidden_size,
                    name="tok_embed")
    mask = b.padding_mask(pad, name="padding_mask") if pad else b.causal_mask(x, name="causal_mask")
    router_logits = []
    for i in range(cfg.num_hidden_layers):
        x, layer_logits = _decoder_layer(b, x, i, cfg, mask, pad)
        if layer_logits is not None:
            router_logits.append(layer_logits)
    x = b.rms_norm(x, normalized_dim=cfg.hidden_size, eps=cfg.rms_norm_eps,
                   unit_offset=True, name="final_norm")
    logits = b.linear(x, in_features=cfg.hidden_size, out_features=cfg.vocab_size,
                      bias=False, name="lm_head")
    b.output(logits)
    if router_logits and cfg.output_router_logits:
        b.output(b.load_balancing_loss(router_logits, num_experts=cfg.num_experts,
                                       top_k=cfg.num_experts_per_tok, attention_mask=pad,
                                       name="aux_loss"))
    return b.build()


def causal_lm_loss(logits, labels, aux_loss=None, *, attention_mask=None,
                   router_aux_loss_coef: float = 0.001, ignore_index: int = -100):
    """Training loss: next-token cross-entropy (labels are shifted here) plus
    router_aux_loss_coef * aux_loss, as transformers computes it.

    Labels equal to ignore_index are skipped. With attention_mask, predictions made
    from padding positions are skipped too: with left padding the last pad position
    would otherwise predict the first real token from a meaningless logit.
    """
    import torch.nn.functional as F
    targets = labels[:, 1:]
    if attention_mask is not None:
        targets = targets.masked_fill(attention_mask[:, :-1] == 0, ignore_index)
    loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                           targets.reshape(-1), ignore_index=ignore_index)
    if aux_loss is not None:
        loss = loss + router_aux_loss_coef * aux_loss
    return loss


# ---------------------------------------------------------------------------
# Hugging Face interop
# ---------------------------------------------------------------------------

def cfg_from_hf(hf_cfg) -> Qwen35Config:
    """Qwen35Config from a transformers Qwen3_5TextConfig / Qwen3_5MoeTextConfig (or a
    multimodal config's text_config)."""
    hf_cfg = getattr(hf_cfg, "text_config", hf_cfg)
    rope = getattr(hf_cfg, "rope_parameters", None) or {}
    return Qwen35Config(
        vocab_size=hf_cfg.vocab_size,
        hidden_size=hf_cfg.hidden_size,
        intermediate_size=getattr(hf_cfg, "intermediate_size", 0),   # MoE configs have none
        num_hidden_layers=hf_cfg.num_hidden_layers,
        num_attention_heads=hf_cfg.num_attention_heads,
        num_key_value_heads=hf_cfg.num_key_value_heads,
        head_dim=hf_cfg.head_dim,
        rms_norm_eps=hf_cfg.rms_norm_eps,
        rope_theta=rope.get("rope_theta", 10_000.0),
        partial_rotary_factor=rope.get("partial_rotary_factor", 0.25),
        max_position_embeddings=hf_cfg.max_position_embeddings,
        attention_bias=getattr(hf_cfg, "attention_bias", False),
        linear_num_key_heads=hf_cfg.linear_num_key_heads,
        linear_num_value_heads=hf_cfg.linear_num_value_heads,
        linear_key_head_dim=hf_cfg.linear_key_head_dim,
        linear_value_head_dim=hf_cfg.linear_value_head_dim,
        linear_conv_kernel_dim=hf_cfg.linear_conv_kernel_dim,
        layer_types=list(hf_cfg.layer_types),
        tie_word_embeddings=getattr(hf_cfg, "tie_word_embeddings", False),
        num_experts=getattr(hf_cfg, "num_experts", 0) or 0,
        num_experts_per_tok=getattr(hf_cfg, "num_experts_per_tok", 8),
        moe_intermediate_size=getattr(hf_cfg, "moe_intermediate_size", 512),
        shared_expert_intermediate_size=getattr(hf_cfg, "shared_expert_intermediate_size", 512),
        output_router_logits=getattr(hf_cfg, "output_router_logits", False),
        router_aux_loss_coef=getattr(hf_cfg, "router_aux_loss_coef", 0.001),
        initializer_range=getattr(hf_cfg, "initializer_range", 0.02),
    )


def weight_mapping(cfg: Qwen35Config, prefix: str = "model.") -> dict[str, str]:
    """Our parameter names → Hugging Face Qwen3_5ForCausalLM / Qwen3_5MoeForCausalLM keys."""
    m = {
        "tok_embed.weight": f"{prefix}embed_tokens.weight",
        "final_norm.weight": f"{prefix}norm.weight",
        "lm_head.weight": f"{prefix}embed_tokens.weight" if cfg.tie_word_embeddings else "lm_head.weight",
    }
    for i, kind in enumerate(cfg.layer_types):
        p, h = f"layer{i}", f"{prefix}layers.{i}"
        m.update({
            f"{p}_input_norm.weight": f"{h}.input_layernorm.weight",
            f"{p}_post_norm.weight":  f"{h}.post_attention_layernorm.weight",
        })
        if cfg.num_experts:
            m.update({
                f"{p}_moe.router_weight":        f"{h}.mlp.gate.weight",
                f"{p}_moe.gate_up_proj":         f"{h}.mlp.experts.gate_up_proj",
                f"{p}_moe.down_proj":            f"{h}.mlp.experts.down_proj",
                f"{p}_shared_gate_proj.weight":  f"{h}.mlp.shared_expert.gate_proj.weight",
                f"{p}_shared_up_proj.weight":    f"{h}.mlp.shared_expert.up_proj.weight",
                f"{p}_shared_down_proj.weight":  f"{h}.mlp.shared_expert.down_proj.weight",
                f"{p}_shared_expert_gate.weight": f"{h}.mlp.shared_expert_gate.weight",
            })
        else:
            m.update({
                f"{p}_gate_proj.weight": f"{h}.mlp.gate_proj.weight",
                f"{p}_up_proj.weight":   f"{h}.mlp.up_proj.weight",
                f"{p}_down_proj.weight": f"{h}.mlp.down_proj.weight",
            })
        if kind == "full_attention":
            for ours, theirs in (("q_proj", "q_proj"), ("k_proj", "k_proj"), ("v_proj", "v_proj"),
                                 ("o_proj", "o_proj"), ("q_norm", "q_norm"), ("k_norm", "k_norm")):
                m[f"{p}_{ours}.weight"] = f"{h}.self_attn.{theirs}.weight"
                if cfg.attention_bias and ours.endswith("proj"):
                    m[f"{p}_{ours}.bias"] = f"{h}.self_attn.{theirs}.bias"
        else:
            la = f"{h}.linear_attn"
            m.update({
                f"{p}_in_proj_qkv.weight": f"{la}.in_proj_qkv.weight",
                f"{p}_in_proj_z.weight":   f"{la}.in_proj_z.weight",
                f"{p}_in_proj_a.weight":   f"{la}.in_proj_a.weight",
                f"{p}_in_proj_b.weight":   f"{la}.in_proj_b.weight",
                f"{p}_conv.weight":        f"{la}.conv1d.weight",
                f"{p}_gates.A_log":        f"{la}.A_log",
                f"{p}_gates.dt_bias":      f"{la}.dt_bias",
                f"{p}_norm.weight":        f"{la}.norm.weight",
                f"{p}_out_proj.weight":    f"{la}.out_proj.weight",
            })
    return m
