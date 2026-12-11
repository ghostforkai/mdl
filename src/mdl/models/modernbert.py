from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, Optional
from ..ir.graph import Graph, GraphBuilder


@dataclass
class ModernBertConfig:
    vocab_size: int = 50368
    hidden_size: int = 768
    intermediate_size: int = 1152
    num_hidden_layers: int = 22
    num_attention_heads: int = 12
    hidden_activation: str = "gelu"
    max_position_embeddings: int = 8192
    norm_eps: float = 1e-5
    norm_bias: bool = False
    pad_token_id: Optional[int] = 50283
    attention_bias: bool = False
    attention_dropout: float = 0.0
    local_attention: int = 128          # total window size; half = sliding_window
    embedding_dropout: float = 0.0
    mlp_bias: bool = False
    mlp_dropout: float = 0.0
    decoder_bias: bool = True
    classifier_pooling: Literal["cls", "mean"] = "cls"
    classifier_dropout: float = 0.0
    classifier_bias: bool = False
    classifier_activation: str = "gelu"
    global_rope_theta: float = 160_000.0
    local_rope_theta: float = 10_000.0
    # per-layer attention type: "full_attention" or "sliding_attention"
    layer_types: Optional[list[str]] = None
    global_attn_every_n_layers: int = 3

    def __post_init__(self):
        if self.layer_types is None:
            self.layer_types = [
                "sliding_attention" if bool(i % self.global_attn_every_n_layers) else "full_attention"
                for i in range(self.num_hidden_layers)
            ]

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def sliding_window(self) -> int:
        return self.local_attention // 2


def _encoder_layer(b: GraphBuilder, hidden: str, layer_idx: int, cfg: ModernBertConfig,
                   pos_ids: str) -> str:
    layer_type = cfg.layer_types[layer_idx]
    rope_theta = cfg.global_rope_theta if layer_type == "full_attention" else cfg.local_rope_theta
    pfx = f"layer{layer_idx}"

    # Pre-attention norm (Identity on layer 0)
    if layer_idx == 0:
        normed = hidden
    else:
        normed = b.layer_norm(hidden, normalized_dim=cfg.hidden_size, eps=cfg.norm_eps,
                              bias=cfg.norm_bias, name=f"{pfx}_attn_norm")

    # QKV projection → [B, S, H, D] then transpose to [B, H, S, D]
    q, k, v = b.qkv_project(normed, hidden_size=cfg.hidden_size, num_heads=cfg.num_attention_heads,
                             head_dim=cfg.head_dim, bias=cfg.attention_bias, name=f"{pfx}_qkv")
    q = b.transpose(q, dim0=1, dim1=2, name=f"{pfx}_q_t")
    k = b.transpose(k, dim0=1, dim1=2, name=f"{pfx}_k_t")
    v = b.transpose(v, dim0=1, dim1=2, name=f"{pfx}_v_t")

    # RoPE
    cos, sin = b.rope_embedding(normed, pos_ids, head_dim=cfg.head_dim,
                                max_seq_len=cfg.max_position_embeddings,
                                rope_theta=rope_theta, rope_type="default",
                                layer_type=layer_type, name=f"{pfx}_rope")
    q, k = b.apply_rope(q, k, cos, sin, name=f"{pfx}_apply_rope")

    # Attention
    attn_mask = f"{layer_type}_mask"
    if layer_type == "full_attention":
        attn_out = b.full_attention(q, k, v, attn_mask,
                                    num_heads=cfg.num_attention_heads, head_dim=cfg.head_dim,
                                    dropout=cfg.attention_dropout, name=f"{pfx}_attn")
    else:
        attn_out = b.sliding_window_attention(q, k, v, attn_mask,
                                              num_heads=cfg.num_attention_heads, head_dim=cfg.head_dim,
                                              window_size=cfg.sliding_window,
                                              dropout=cfg.attention_dropout, name=f"{pfx}_attn")

    # Output projection + dropout — attn_out is [B, S, hidden] after attention reshape
    attn_out = b.linear(attn_out, in_features=cfg.hidden_size, out_features=cfg.hidden_size,
                        bias=cfg.attention_bias, name=f"{pfx}_attn_out")
    if cfg.attention_dropout > 0.0:
        attn_out = b.dropout(attn_out, p=cfg.attention_dropout, name=f"{pfx}_attn_drop")

    # Residual: add to original hidden (pre-norm), not normed
    hidden = b.add(hidden, attn_out, name=f"{pfx}_res1")

    # Pre-MLP norm
    normed = b.layer_norm(hidden, normalized_dim=cfg.hidden_size, eps=cfg.norm_eps,
                          bias=cfg.norm_bias, name=f"{pfx}_mlp_norm")

    # MLP: GLU up-proj → activation*gate → down-proj
    mlp_up = b.glu_linear(normed, in_features=cfg.hidden_size,
                           out_features=cfg.intermediate_size,
                           bias=cfg.mlp_bias, activation=cfg.hidden_activation,
                           name=f"{pfx}_mlp_up")
    if cfg.mlp_dropout > 0.0:
        mlp_up = b.dropout(mlp_up, p=cfg.mlp_dropout, name=f"{pfx}_mlp_drop")
    mlp_out = b.linear(mlp_up, in_features=cfg.intermediate_size, out_features=cfg.hidden_size,
                       bias=cfg.mlp_bias, name=f"{pfx}_mlp_down")

    # Residual
    hidden = b.add(hidden, mlp_out, name=f"{pfx}_res2")
    return hidden


def build_modernbert_base(cfg: Optional[ModernBertConfig] = None) -> Graph:
    if cfg is None:
        cfg = ModernBertConfig()

    b = GraphBuilder("ModernBERT")

    # Graph inputs
    input_ids    = b.input("input_ids")
    pos_ids      = b.input("position_ids")
    b.input("full_attention_mask")
    b.input("sliding_attention_mask")

    # Embeddings
    x = b.embedding(input_ids, vocab_size=cfg.vocab_size, embedding_dim=cfg.hidden_size,
                    padding_idx=cfg.pad_token_id, name="tok_embed")
    x = b.layer_norm(x, normalized_dim=cfg.hidden_size, eps=cfg.norm_eps,
                     bias=cfg.norm_bias, name="embed_norm")
    if cfg.embedding_dropout > 0.0:
        x = b.dropout(x, p=cfg.embedding_dropout, name="embed_drop")

    # Encoder layers
    for i in range(cfg.num_hidden_layers):
        x = _encoder_layer(b, x, i, cfg, pos_ids)

    # Final norm
    x = b.layer_norm(x, normalized_dim=cfg.hidden_size, eps=cfg.norm_eps,
                     bias=cfg.norm_bias, name="final_norm")

    b.output(x)
    return b.build()


def build_modernbert_for_masked_lm(cfg: Optional[ModernBertConfig] = None) -> Graph:
    if cfg is None:
        cfg = ModernBertConfig()

    b = GraphBuilder("ModernBERT-MLM")

    input_ids = b.input("input_ids")
    pos_ids   = b.input("position_ids")
    b.input("full_attention_mask")
    b.input("sliding_attention_mask")

    # Encoder backbone (inline — reuse same builder)
    x = b.embedding(input_ids, vocab_size=cfg.vocab_size, embedding_dim=cfg.hidden_size,
                    padding_idx=cfg.pad_token_id, name="tok_embed")
    x = b.layer_norm(x, normalized_dim=cfg.hidden_size, eps=cfg.norm_eps,
                     bias=cfg.norm_bias, name="embed_norm")

    for i in range(cfg.num_hidden_layers):
        x = _encoder_layer(b, x, i, cfg, pos_ids)

    x = b.layer_norm(x, normalized_dim=cfg.hidden_size, eps=cfg.norm_eps,
                     bias=cfg.norm_bias, name="final_norm")

    # Prediction head: dense → act → norm
    x = b.linear(x, in_features=cfg.hidden_size, out_features=cfg.hidden_size,
                 bias=cfg.classifier_bias, name="pred_dense")
    if cfg.classifier_activation == "gelu":
        x = b.gelu(x, name="pred_act")
    else:
        x = b.silu(x, name="pred_act")
    x = b.layer_norm(x, normalized_dim=cfg.hidden_size, eps=cfg.norm_eps,
                     bias=cfg.norm_bias, name="pred_norm")

    # Decoder (lm_head): hidden → vocab logits
    logits = b.linear(x, in_features=cfg.hidden_size, out_features=cfg.vocab_size,
                      bias=cfg.decoder_bias, name="lm_head")

    b.output(logits)
    return b.build()
