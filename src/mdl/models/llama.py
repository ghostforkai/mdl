from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List
from ..ir.graph import Graph, GraphBuilder


@dataclass
class LlamaConfig:
    vocab_size: int = 32000
    hidden_size: int = 4096
    intermediate_size: int = 11008
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 8       # GQA: fewer KV heads than Q heads
    hidden_act: str = "silu"
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5
    attention_bias: bool = False
    attention_dropout: float = 0.0
    mlp_bias: bool = False
    rope_theta: float = 500000.0
    pad_token_id: Optional[int] = None
    tie_word_embeddings: bool = False
    # NoPE: list of 1/0 per layer — 1 means use RoPE, 0 means skip it (SmolLM3-style)
    # None means all layers use RoPE (standard LLaMA)
    no_rope_layers: Optional[List[int]] = None

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


def _decoder_layer(b: GraphBuilder, hidden: str, layer_idx: int,
                   cfg: LlamaConfig, causal_mask: str) -> str:
    pfx = f"layer{layer_idx}"

    # Per-layer RoPE flag: True unless no_rope_layers marks this index as 0
    use_rope = True
    if cfg.no_rope_layers is not None and layer_idx < len(cfg.no_rope_layers):
        use_rope = bool(cfg.no_rope_layers[layer_idx])

    # Pre-attention RMSNorm
    normed = b.rms_norm(hidden, normalized_dim=cfg.hidden_size,
                        eps=cfg.rms_norm_eps, name=f"{pfx}_input_norm")

    # Separate Q / KV projections (GQA)
    q, k, v = b.separate_qkv_project(
        normed,
        hidden_size=cfg.hidden_size,
        num_heads=cfg.num_attention_heads,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        bias=cfg.attention_bias,
        name=f"{pfx}_qkv",
    )

    # Transpose to [B, H, S, D]
    q = b.transpose(q, dim0=1, dim1=2, name=f"{pfx}_q_t")
    k = b.transpose(k, dim0=1, dim1=2, name=f"{pfx}_k_t")
    v = b.transpose(v, dim0=1, dim1=2, name=f"{pfx}_v_t")

    # RoPE (skipped for NoPE layers)
    if use_rope:
        cos, sin = b.rope_embedding(
            normed, "position_ids",
            head_dim=cfg.head_dim,
            max_seq_len=cfg.max_position_embeddings,
            rope_theta=cfg.rope_theta,
            name=f"{pfx}_rope",
        )
        q, k = b.apply_rope(q, k, cos, sin, name=f"{pfx}_apply_rope")

    # GQA attention (causal)
    attn_out = b.gqa_attention(
        q, k, v, causal_mask,
        num_heads=cfg.num_attention_heads,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        dropout=cfg.attention_dropout,
        is_causal=True,
        name=f"{pfx}_attn",
    )

    # Output projection
    attn_out = b.linear(
        attn_out,
        in_features=cfg.hidden_size,
        out_features=cfg.hidden_size,
        bias=cfg.attention_bias,
        name=f"{pfx}_o_proj",
    )

    # Residual 1
    hidden = b.add(hidden, attn_out, name=f"{pfx}_res1")

    # Pre-MLP RMSNorm
    normed = b.rms_norm(hidden, normalized_dim=cfg.hidden_size,
                        eps=cfg.rms_norm_eps, name=f"{pfx}_post_norm")

    # LLaMA MLP: SwiGLU — gate_proj and up_proj are separate, not fused
    # gate: hidden → intermediate via silu
    # up:   hidden → intermediate (linear)
    # down: gate * up → hidden
    gate = b.linear(normed, in_features=cfg.hidden_size,
                    out_features=cfg.intermediate_size,
                    bias=cfg.mlp_bias, name=f"{pfx}_gate_proj")
    gate = b.silu(gate, name=f"{pfx}_gate_act")
    up   = b.linear(normed, in_features=cfg.hidden_size,
                    out_features=cfg.intermediate_size,
                    bias=cfg.mlp_bias, name=f"{pfx}_up_proj")
    mlp  = b.mul(gate, up, name=f"{pfx}_swiglu")
    mlp  = b.linear(mlp, in_features=cfg.intermediate_size,
                    out_features=cfg.hidden_size,
                    bias=cfg.mlp_bias, name=f"{pfx}_down_proj")

    # Residual 2
    hidden = b.add(hidden, mlp, name=f"{pfx}_res2")
    return hidden


def build_llama(cfg: Optional[LlamaConfig] = None) -> Graph:
    if cfg is None:
        cfg = LlamaConfig()

    b = GraphBuilder("LLaMA")

    input_ids    = b.input("input_ids")
    position_ids = b.input("position_ids")

    # Token embeddings
    x = b.embedding(input_ids, vocab_size=cfg.vocab_size,
                    embedding_dim=cfg.hidden_size,
                    padding_idx=cfg.pad_token_id,
                    name="tok_embed")

    # Causal mask generated from embeddings
    mask = b.causal_mask(x, name="causal_mask")

    # Decoder layers
    for i in range(cfg.num_hidden_layers):
        x = _decoder_layer(b, x, i, cfg, "causal_mask")

    # Final RMSNorm
    x = b.rms_norm(x, normalized_dim=cfg.hidden_size,
                   eps=cfg.rms_norm_eps, name="final_norm")

    b.output(x)
    return b.build()


def build_llama_for_causal_lm(cfg: Optional[LlamaConfig] = None) -> Graph:
    if cfg is None:
        cfg = LlamaConfig()

    b = GraphBuilder("LLaMA-CausalLM")

    input_ids    = b.input("input_ids")
    position_ids = b.input("position_ids")

    x = b.embedding(input_ids, vocab_size=cfg.vocab_size,
                    embedding_dim=cfg.hidden_size,
                    padding_idx=cfg.pad_token_id,
                    name="tok_embed")

    mask = b.causal_mask(x, name="causal_mask")

    for i in range(cfg.num_hidden_layers):
        x = _decoder_layer(b, x, i, cfg, "causal_mask")

    x = b.rms_norm(x, normalized_dim=cfg.hidden_size,
                   eps=cfg.rms_norm_eps, name="final_norm")

    # LM head: hidden → vocab logits (no bias, often tied with embed)
    logits = b.linear(x, in_features=cfg.hidden_size,
                      out_features=cfg.vocab_size,
                      bias=False, name="lm_head")

    b.output(logits)
    return b.build()
