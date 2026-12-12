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
reduces to ordinary RoPE (all three position streams are equal), which is what the
causal-LM graph uses, on the first `partial_rotary_factor` of each head.

Images and video: `build_qwen3_5_for_conditional_generation` adds the vision encoder
(a ViT with 2D RoPE and a bilinearly interpolated learned position table, attending
within each image or video frame; a 2x2 patch merger projects to the text width) and
places its features at the image and video placeholder tokens. Text positions are
then 3D (temporal, height, width) with interleaved MRoPE. Positions and interpolation
tables depend only on the grids and token ids; `prepare_inputs` computes them, as the
transformers processor and model do, and the graph takes them as inputs. Images and
videos share one encoder pass, in the order they appear in the text.
"""
from __future__ import annotations

from dataclasses import dataclass, field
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
    # 3D positions (images): rotary frequencies per (temporal, height, width) axis
    mrope_section: tuple[int, int, int] = (11, 11, 10)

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


@dataclass
class Qwen35VisionConfig:
    depth: int = 27
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_heads: int = 16
    in_channels: int = 3
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    num_position_embeddings: int = 2304
    out_hidden_size: int = 3584
    hidden_act: str = "gelu_pytorch_tanh"
    initializer_range: float = 0.02
    rope_theta: float = 10_000.0

    def __post_init__(self):
        if self.hidden_act not in ("gelu_pytorch_tanh", "gelu"):
            raise ValueError(f"unsupported vision hidden_act '{self.hidden_act}'")
        if int(self.num_position_embeddings ** 0.5) ** 2 != self.num_position_embeddings:
            raise ValueError("num_position_embeddings must be a square")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def patch_dim(self) -> int:
        return self.in_channels * self.temporal_patch_size * self.patch_size ** 2


@dataclass
class Qwen35VLConfig:
    """Qwen3.5 (or Qwen3.5-MoE, by text.num_experts) with the vision encoder."""
    text: Qwen35Config = field(default_factory=Qwen35Config)
    vision: Qwen35VisionConfig = field(default_factory=Qwen35VisionConfig)
    image_token_id: int = 248056
    video_token_id: int = 248057

    def __post_init__(self):
        if self.vision.out_hidden_size != self.text.hidden_size:
            raise ValueError(f"vision out_hidden_size {self.vision.out_hidden_size} != "
                             f"text hidden_size {self.text.hidden_size}")


def _full_attention(b: GraphBuilder, x: str, pfx: str, cfg: Qwen35Config, mask: str,
                    rope: Optional[tuple[str, str]] = None) -> str:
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

    if rope is None:
        rope = b.rope_embedding(x, "position_ids", head_dim=cfg.rotary_dim,
                                max_seq_len=cfg.max_position_embeddings,
                                rope_theta=cfg.rope_theta, name=f"{pfx}_rope")
    q, k = b.apply_rope(q, k, *rope, name=f"{pfx}_apply_rope")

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
                   attention_mask: Optional[str],
                   rope: Optional[tuple[str, str]] = None) -> tuple[str, Optional[str]]:
    """Returns (hidden, router_logits or None)."""
    pfx = f"layer{i}"
    normed = b.rms_norm(hidden, normalized_dim=cfg.hidden_size, eps=cfg.rms_norm_eps,
                        unit_offset=True, name=f"{pfx}_input_norm")
    if cfg.layer_types[i] == "full_attention":
        mixed = _full_attention(b, normed, pfx, cfg, mask, rope)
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
    _text_model(b, x, cfg, pad)
    return b.build()


def _text_model(b: GraphBuilder, x: str, cfg: Qwen35Config, pad: Optional[str],
                rope: Optional[tuple[str, str]] = None) -> None:
    """Decoder layers, final norm and LM head on embeddings x; adds the graph outputs."""
    mask = b.padding_mask(pad, name="padding_mask") if pad else b.causal_mask(x, name="causal_mask")
    router_logits = []
    for i in range(cfg.num_hidden_layers):
        x, layer_logits = _decoder_layer(b, x, i, cfg, mask, pad, rope)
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


# ---------------------------------------------------------------------------
# Vision
# ---------------------------------------------------------------------------

VISION_INPUTS = ("pixel_values", "vision_position_ids", "vision_pos_embed_indices",
                 "vision_pos_embed_weights", "vision_segment_ids")


def _vision_encoder(b: GraphBuilder, vcfg: Qwen35VisionConfig) -> str:
    """Vision encoder on the VISION_INPUTS graph inputs (already declared).
    Returns the merged image features [N / merge**2, out_hidden_size]."""
    C, H, D = vcfg.hidden_size, vcfg.num_heads, vcfg.head_dim
    std = vcfg.initializer_range
    pixels, pos_ids, pe_idx, pe_w, segments = VISION_INPUTS

    x = b.patch_embed(pixels, in_channels=vcfg.in_channels, temporal_patch_size=vcfg.temporal_patch_size,
                      patch_size=vcfg.patch_size, embed_dim=C, init_std=std, name="visual_patch_embed")
    pos = b.weighted_embedding(pe_idx, pe_w, num_embeddings=vcfg.num_position_embeddings,
                               embedding_dim=C, init_std=std, name="visual_pos_embed")
    x = b.add(x, pos, name="visual_embed")
    x = b.reshape(x, shape=(1, -1, C), name="visual_tokens")        # one sequence of all patches
    cos, sin = b.vision_rope_embedding(pos_ids, head_dim=D, rope_theta=vcfg.rope_theta, name="visual_rope")
    mask = b.segment_mask(segments, name="visual_attn_mask")       # attend within each image / frame

    for i in range(vcfg.depth):
        p = f"visual_block{i}"
        h = b.layer_norm(x, normalized_dim=C, eps=1e-6, name=f"{p}_norm1")
        qkv = b.linear(h, in_features=C, out_features=3 * C, bias=True, name=f"{p}_qkv")
        qkv = b.reshape(qkv, shape=(1, "N", 3, H, D), name=f"{p}_qkv_heads")
        q, k, v = b.unbind(qkv, dim=2, count=3, name=f"{p}_qkv_split")
        q = b.transpose(q, dim0=1, dim1=2, name=f"{p}_q_t")
        k = b.transpose(k, dim0=1, dim1=2, name=f"{p}_k_t")
        v = b.transpose(v, dim0=1, dim1=2, name=f"{p}_v_t")
        q, k = b.apply_rope(q, k, cos, sin, name=f"{p}_apply_rope")
        attn = b.gqa_attention(q, k, v, mask, num_heads=H, num_kv_heads=H, head_dim=D,
                               is_causal=False, name=f"{p}_attn")
        attn = b.linear(attn, in_features=C, out_features=C, bias=True, name=f"{p}_proj")
        x = b.add(x, attn, name=f"{p}_res1")
        h = b.layer_norm(x, normalized_dim=C, eps=1e-6, name=f"{p}_norm2")
        h = b.linear(h, in_features=C, out_features=vcfg.intermediate_size, bias=True, name=f"{p}_fc1")
        h = b.gelu(h, approximate=vcfg.hidden_act == "gelu_pytorch_tanh", name=f"{p}_act")
        h = b.linear(h, in_features=vcfg.intermediate_size, out_features=C, bias=True, name=f"{p}_fc2")
        x = b.add(x, h, name=f"{p}_res2")

    # patch merger: each run of merge**2 consecutive patches (one 2x2 block) → one token
    M = C * vcfg.spatial_merge_size ** 2
    x = b.layer_norm(x, normalized_dim=C, eps=1e-6, name="visual_merger_norm")
    x = b.reshape(x, shape=(-1, M), name="visual_merger_group")
    x = b.linear(x, in_features=M, out_features=M, bias=True, name="visual_merger_fc1")
    x = b.gelu(x, name="visual_merger_act")
    return b.linear(x, in_features=M, out_features=vcfg.out_hidden_size, bias=True,
                    name="visual_merger_fc2")


def build_qwen3_5_vision(vcfg: Optional[Qwen35VisionConfig] = None) -> Graph:
    """The vision encoder alone. Inputs: VISION_INPUTS (see `vision_inputs`).
    Output: image features [patches / spatial_merge_size**2, out_hidden_size]."""
    vcfg = vcfg or Qwen35VisionConfig()
    b = GraphBuilder("Qwen3.5-Vision")
    for name in VISION_INPUTS:
        b.input(name)
    b.output(_vision_encoder(b, vcfg))
    return b.build()


def build_qwen3_5_for_conditional_generation(cfg: Optional[Qwen35VLConfig] = None, *,
                                             attention_mask: bool = False) -> Graph:
    """Qwen3.5 (or Qwen3.5-MoE) with images and video.

    Inputs: input_ids [B, S], position_ids [3, B, S], then VISION_INPUTS
    [, attention_mask [B, S]]; `prepare_inputs` builds them all. The encoder output
    fills the image and video placeholder tokens in order. Outputs: logits [, aux_loss].
    """
    cfg = cfg or Qwen35VLConfig()
    tcfg = cfg.text
    b = GraphBuilder("Qwen3.5-MoE-VL" if tcfg.num_experts else "Qwen3.5-VL")
    input_ids = b.input("input_ids")
    position_ids = b.input("position_ids")
    for name in VISION_INPUTS:
        b.input(name)
    pad = b.input("attention_mask") if attention_mask else None

    vision_features = _vision_encoder(b, cfg.vision)
    x = b.embedding(input_ids, vocab_size=tcfg.vocab_size, embedding_dim=tcfg.hidden_size,
                    name="tok_embed")
    x = b.scatter_embeddings(x, input_ids, vision_features,
                             token_ids=(cfg.image_token_id, cfg.video_token_id), name="embed_with_vision")
    rope = b.mrope_embedding(position_ids, head_dim=tcfg.rotary_dim, rope_theta=tcfg.rope_theta,
                             mrope_section=tcfg.mrope_section, name="mrope")
    _text_model(b, x, tcfg, pad, rope)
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
# Image inputs
# Positions and interpolation tables depend only on the image grids and token ids.
# Adapted from Hugging Face transformers' vision_utils and Qwen3.5 get_rope_index
# (Apache-2.0).
# ---------------------------------------------------------------------------

def vision_inputs(image_grid_thw, vcfg: Qwen35VisionConfig) -> dict:
    """Vision encoder inputs other than pixel_values, from image_grid_thw [num_images, 3]
    (temporal, height, width in patches, as the transformers processor returns it).

    Returns torch tensors: vision_position_ids [N, 2] (row, col), vision_pos_embed_indices
    and vision_pos_embed_weights [4, N] (bilinear corners into the position table),
    vision_segment_ids [N] (one segment per image frame). Patches are in the
    processor's order: each spatial_merge_size x spatial_merge_size block contiguous.
    """
    import torch
    side, m = int(vcfg.num_position_embeddings ** 0.5), vcfg.spatial_merge_size
    positions, segments = [], []
    idx_parts, w_parts = [[] for _ in range(4)], [[] for _ in range(4)]
    segment = 0
    for t, h, w in (tuple(int(v) for v in g) for g in image_grid_thw.tolist()):
        def blocks(grid):    # [h, w] → patch order, merge blocks contiguous
            return grid.reshape(h // m, m, w // m, m).transpose(1, 2).flatten()
        rows = blocks(torch.arange(h)[:, None].expand(h, w))
        cols = blocks(torch.arange(w)[None, :].expand(h, w))
        positions.append(torch.stack([rows, cols], dim=-1).repeat(t, 1))

        h_grid, w_grid = torch.linspace(0, side - 1, h), torch.linspace(0, side - 1, w)
        h_floor, w_floor = h_grid.int(), w_grid.int()
        h_ceil, w_ceil = (h_floor + 1).clamp(max=side - 1), (w_floor + 1).clamp(max=side - 1)
        h_frac, w_frac = h_grid - h_floor, w_grid - w_floor
        corners = [
            (h_floor[:, None] * side + w_floor[None, :], (1 - h_frac)[:, None] * (1 - w_frac)[None, :]),
            (h_floor[:, None] * side + w_ceil[None, :], (1 - h_frac)[:, None] * w_frac[None, :]),
            (h_ceil[:, None] * side + w_floor[None, :], h_frac[:, None] * (1 - w_frac)[None, :]),
            (h_ceil[:, None] * side + w_ceil[None, :], h_frac[:, None] * w_frac[None, :]),
        ]
        for i, (idx, wt) in enumerate(corners):
            idx_parts[i].append(blocks(idx).repeat(t))
            w_parts[i].append(blocks(wt).repeat(t))

        for _ in range(t):
            segments.append(torch.full((h * w,), segment, dtype=torch.long))
            segment += 1
    return {
        "vision_position_ids": torch.cat(positions).long(),
        "vision_pos_embed_indices": torch.stack([torch.cat(p) for p in idx_parts]).long(),
        "vision_pos_embed_weights": torch.stack([torch.cat(p) for p in w_parts]).float(),
        "vision_segment_ids": torch.cat(segments),
    }


def _runs(input_ids_row, cfg: Qwen35VLConfig) -> list[tuple[str, int]]:
    """Consecutive runs of one kind ("text", "image" or "video") as (kind, length)."""
    kinds = ["image" if t == cfg.image_token_id else "video" if t == cfg.video_token_id else "text"
             for t in input_ids_row.tolist()]
    runs, i = [], 0
    while i < len(kinds):
        j = i
        while j < len(kinds) and kinds[j] == kinds[i]:
            j += 1
        runs.append((kinds[i], j - i))
        i = j
    return runs


def _rows(input_ids, attention_mask):
    """(row index, kept-position mask, kept input ids) for each batch row."""
    import torch
    for b in range(input_ids.shape[0]):
        keep = (attention_mask[b].bool() if attention_mask is not None
                else torch.ones(input_ids.shape[1], dtype=torch.bool))
        yield b, keep, input_ids[b][keep]


def _video_frames(video_grid_thw) -> list[tuple[int, int, int]]:
    """Video grids split per frame (temporal patch): each frame's tokens form their own
    run in the text, after its timestamp."""
    if video_grid_thw is None:
        return []
    return [(1, int(h), int(w)) for t, h, w in video_grid_thw.tolist() for _ in range(int(t))]


def mrope_position_ids(input_ids, image_grid_thw, cfg: Qwen35VLConfig, attention_mask=None,
                       video_grid_thw=None):
    """3D text positions [3, B, S] (temporal, height, width).

    Text tokens advance all three together. A run of image placeholder tokens takes the
    next image's grid, a run of video placeholder tokens the next video frame's:
    temporal / row / column positions offset by the current position, after which the
    position advances by max(rows, cols). Padding positions get 0.
    """
    import torch
    merge = cfg.vision.spatial_merge_size
    B, S = input_ids.shape
    out = torch.zeros(3, B, S, dtype=torch.long)
    grids = {"image": iter(image_grid_thw.tolist() if image_grid_thw is not None else []),
             "video": iter(_video_frames(video_grid_thw))}
    for b, keep, ids in _rows(input_ids, attention_mask):
        parts, cur = [], 0
        for kind, n in _runs(ids, cfg):
            if kind == "text":
                parts.append(torch.arange(n).expand(3, -1) + cur)
                cur += n
                continue
            try:
                t, h, w = (int(v) for v in next(grids[kind]))
            except StopIteration:
                raise ValueError(f"more runs of {kind} tokens than {kind}s (or frames) in the grids") from None
            gh, gw = h // merge, w // merge
            if n != t * gh * gw:
                raise ValueError(f"{kind} with grid {(t, h, w)} needs {t * gh * gw} tokens, got {n}")
            parts.append(torch.stack([
                torch.arange(t).repeat_interleave(gh * gw),
                torch.arange(gh).repeat_interleave(gw).repeat(t),
                torch.arange(gw).repeat(gh * t),
            ]) + cur)
            cur += max(h, w) // merge
        if parts:
            out[:, b, keep] = torch.cat(parts, dim=1)
    return out


def _vision_order(input_ids, cfg: Qwen35VLConfig, attention_mask, image_grid_thw, video_grid_thw):
    """Images and videos in the order their tokens appear (row-major), as
    [("image" | "video", index)]: the order their features fill the placeholders."""
    order, counts = [], {"image": 0, "video": 0}
    frames_left = 0
    for _, _, ids in _rows(input_ids, attention_mask):
        for kind, _ in _runs(ids, cfg):
            if kind == "image":
                order.append(("image", counts["image"]))
                counts["image"] += 1
            elif kind == "video":
                if frames_left == 0:                       # first frame of the next video
                    if video_grid_thw is None or counts["video"] >= len(video_grid_thw):
                        raise ValueError("more video frames in the text than in video_grid_thw")
                    frames_left = int(video_grid_thw[counts["video"]][0])
                    order.append(("video", counts["video"]))
                    counts["video"] += 1
                frames_left -= 1
    for kind, grid in (("image", image_grid_thw), ("video", video_grid_thw)):
        expected = 0 if grid is None else len(grid)
        if counts[kind] != expected:
            raise ValueError(f"{counts[kind]} {kind}s in the text, {expected} in {kind}_grid_thw")
    if frames_left:
        raise ValueError("the last video has fewer frames in the text than in video_grid_thw")
    return order


def prepare_inputs(cfg: Qwen35VLConfig, input_ids, pixel_values=None, image_grid_thw=None,
                   attention_mask=None, *, pixel_values_videos=None, video_grid_thw=None) -> dict:
    """All inputs of `build_qwen3_5_for_conditional_generation`, in order, from the
    transformers processor's outputs (input_ids, pixel_values / image_grid_thw and
    pixel_values_videos / video_grid_thw; pass attention_mask when the graph was built
    with attention_mask=True). Needs at least one image or video."""
    import torch
    order = _vision_order(input_ids, cfg, attention_mask, image_grid_thw, video_grid_thw)
    if not order:
        raise ValueError("no images or videos: use build_qwen3_5_for_causal_lm for text-only input")
    pixels, grids = {"image": pixel_values, "video": pixel_values_videos}, \
        {"image": image_grid_thw, "video": video_grid_thw}
    # patch rows of each image / video in its own pixel tensor
    spans = {}
    for kind, grid in grids.items():
        if grid is not None:
            sizes = grid.prod(-1).tolist()
            starts = [0] + list(torch.tensor(sizes).cumsum(0).tolist())
            if pixels[kind] is None or pixels[kind].shape[0] != starts[-1]:
                raise ValueError(f"{kind} pixel values don't match {kind}_grid_thw ({starts[-1]} patches)")
            spans[kind] = list(zip(starts[:-1], starts[1:]))
    all_pixels = torch.cat([pixels[k][slice(*spans[k][i])] for k, i in order])
    all_grids = torch.stack([grids[k][i] for k, i in order])
    inputs = {
        "input_ids": input_ids,
        "position_ids": mrope_position_ids(input_ids, image_grid_thw, cfg, attention_mask, video_grid_thw),
        "pixel_values": all_pixels,
        **vision_inputs(all_grids, cfg.vision),
    }
    if attention_mask is not None:
        inputs["attention_mask"] = attention_mask
    return inputs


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
        mrope_section=tuple(rope.get("mrope_section", (11, 11, 10))),
    )


def vision_cfg_from_hf(hf_cfg) -> Qwen35VisionConfig:
    """Qwen35VisionConfig from a transformers Qwen3_5VisionConfig (or the full config)."""
    v = getattr(hf_cfg, "vision_config", hf_cfg)
    if getattr(v, "deepstack_visual_indexes", None):
        raise ValueError("deepstack vision features are not part of Qwen3.5")
    for name in ("patch_size", "temporal_patch_size"):
        if not isinstance(getattr(v, name), int):
            raise ValueError(f"non-square {name} {getattr(v, name)}")
    return Qwen35VisionConfig(
        depth=v.depth, hidden_size=v.hidden_size, intermediate_size=v.intermediate_size,
        num_heads=v.num_heads, in_channels=v.in_channels, patch_size=v.patch_size,
        temporal_patch_size=v.temporal_patch_size, spatial_merge_size=v.spatial_merge_size,
        num_position_embeddings=v.num_position_embeddings, out_hidden_size=v.out_hidden_size,
        hidden_act=v.hidden_act, initializer_range=v.initializer_range,
    )


def vl_cfg_from_hf(hf_cfg) -> Qwen35VLConfig:
    """Qwen35VLConfig from a transformers Qwen3_5Config / Qwen3_5MoeConfig."""
    return Qwen35VLConfig(text=cfg_from_hf(hf_cfg.text_config), vision=vision_cfg_from_hf(hf_cfg),
                          image_token_id=hf_cfg.image_token_id, video_token_id=hf_cfg.video_token_id)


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


def vision_weight_mapping(vcfg: Qwen35VisionConfig, prefix: str = "model.visual.") -> dict[str, str]:
    """Our vision encoder parameter names → Hugging Face keys."""
    m = {
        "visual_patch_embed.weight": f"{prefix}patch_embed.proj.weight",
        "visual_patch_embed.bias": f"{prefix}patch_embed.proj.bias",
        "visual_pos_embed.weight": f"{prefix}pos_embed.weight",
    }
    for i in range(vcfg.depth):
        p, h = f"visual_block{i}", f"{prefix}blocks.{i}"
        for ours, theirs in (("norm1", "norm1"), ("qkv", "attn.qkv"), ("proj", "attn.proj"),
                             ("norm2", "norm2"), ("fc1", "mlp.linear_fc1"), ("fc2", "mlp.linear_fc2")):
            m[f"{p}_{ours}.weight"] = f"{h}.{theirs}.weight"
            m[f"{p}_{ours}.bias"] = f"{h}.{theirs}.bias"
    for ours, theirs in (("norm", "norm"), ("fc1", "linear_fc1"), ("fc2", "linear_fc2")):
        m[f"visual_merger_{ours}.weight"] = f"{prefix}merger.{theirs}.weight"
        m[f"visual_merger_{ours}.bias"] = f"{prefix}merger.{theirs}.bias"
    return m


def vl_weight_mapping(cfg: Qwen35VLConfig, prefix: str = "model.") -> dict[str, str]:
    """Our parameter names → Hugging Face Qwen3_5ForConditionalGeneration /
    Qwen3_5MoeForConditionalGeneration keys (the released checkpoints' layout)."""
    m = weight_mapping(cfg.text, prefix=f"{prefix}language_model.")
    if not cfg.text.tie_word_embeddings:
        m["lm_head.weight"] = "lm_head.weight"
    m.update(vision_weight_mapping(cfg.vision, prefix=f"{prefix}visual."))
    return m
